import os
import gc
import sys
# 让输出在任何控制台都不崩（cmd.exe 是 GBK，遇到 ✓ ✅ 这类字符会抛
# UnicodeEncodeError 直接中断程序）。errors="replace" 表示编码不了的字符显示成 ?。
import sys as _sys
try:
    _sys.stdout.reconfigure(errors="replace")
    _sys.stderr.reconfigure(errors="replace")
except Exception:
    pass
import time
import argparse
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
import matplotlib.pyplot as plt

# ==================== 命令行参数 ====================
_ap = argparse.ArgumentParser()
_ap.add_argument("--size", type=int, default=64, help="输入分辨率（默认 64）")
_ap.add_argument("--epochs", type=int, default=25, help="训练轮数（默认 25）")
_ap.add_argument("--train-dir", default=r"D:\Pythoncode\butterfly\train",
                 help="训练集目录")
_ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)),
                 help="输出目录（默认是本脚本所在目录）")
_ap.add_argument("--cuda", action="store_true",
                 help="用 GPU 跑卷积栈（等同 --gpu conv）")
_ap.add_argument("--cuda-full", action="store_true",
                 help="全部放 GPU：增强+卷积+全连接+Adam（等同 --gpu full）")
_ap.add_argument("--gpu", default="none", choices=["none", "conv", "full"],
                 help="GPU 模式，默认 none")
_ap.add_argument("--profile", action="store_true", help="统计各阶段耗时")
_ap.add_argument("--use-aug", action="store_true",
                 help="启用随机裁剪/亮度/对比度增强（默认关闭：实验证明有害）")
_ap.add_argument("--patience", type=int, default=6,
                 help="早停耐心值，设成 999 等于不早停")
_ap.add_argument("--lr", type=float, default=0.001, help="学习率")
_ap.add_argument("--conv4", action="store_true",
                 help="在 conv3 后再加一层 conv4（128->128），做容量对照实验")
_args, _ = _ap.parse_known_args()

IMG_SIZE = _args.size
EPOCHS_CFG = _args.epochs
TRAIN_DIR = _args.train_dir
OUT_DIR = _args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_OUT = os.path.join(OUT_DIR, "butterfly_model_s%d.npz" % IMG_SIZE)
CURVE_OUT = os.path.join(OUT_DIR, "curves_s%d.png" % IMG_SIZE)

# ==================== GPU 模式 ====================
# --gpu none : 纯 numpy（默认，评委电脑上也能跑）
# --gpu conv : 只把卷积栈放 GPU，全连接留在 numpy
# --gpu full : 增强 + 卷积 + 全连接 + Adam 全部放 GPU（最快）
# 三种模式的数值结果一致（对拍见 test_cuda.py），可以互相验证。
_check_gpu = getattr(_args, "gpu", "none")
_use_gpu_flag = _args.cuda or _args.cuda_full
if _use_gpu_flag and _args.gpu == "none":
    _check_gpu = "full" if _args.cuda_full else "conv"

GPU_MODE = "none"
if _check_gpu != "none":
    try:
        import cuda_accel as ca
        ca.init()
        GPU_MODE = _check_gpu
        print("GPU 加速已启用（模式: %s）" % GPU_MODE)
    except Exception as _e:
        print("GPU 不可用，回退到 CPU：%s" % _e)
        GPU_MODE = "none"
USE_CUDA = (GPU_MODE != "none")     # 兼容旧代码里的判断

# ==================== 功能开关 ====================
USE_CONV4 = _args.conv4            # 4 层卷积开关（默认 3 层，--conv4 启用第 4 层）
USE_AUG = _args.use_aug            # 默认关闭；--use-aug 才启用（实验证明裁剪+模糊有害）

# --conv4 目前只在 --gpu full 下实现（GPU 训练器里带第 4 层）；
# 纯 numpy / conv 模式的前向还是 3 层，混用会算错，所以直接拦住。
if USE_CONV4 and GPU_MODE != "full":
    raise SystemExit("--conv4 需要配合 --gpu full 使用（CPU 路径暂未实现第 4 层）")

# ==================== 分阶段计时（--profile）====================
PROFILE = _args.profile
_PROF = {}


def _tick(name, t0):
    if PROFILE:
        _PROF[name] = _PROF.get(name, 0.0) + (time.perf_counter() - t0)

# ==================== 固定随机种子（保证每次跑结果可比） ====================
#np.random.seed(42)


# ==================== 卷积 / 池化 ====================
def conv_forward(x, w, b, stride=1, pad=0):
    N, H, W, C = x.shape
    KH, KW, Cw, F = w.shape
    if pad > 0:
        xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    else:
        xp = x
    OH = ((H + 2 * pad - KH) // stride) + 1
    OW = ((W + 2 * pad - KW) // stride) + 1
    win = sliding_window_view(xp, (KH, KW), axis=(1, 2))      # (N, Hp-KH+1, Wp-KW+1, C, KH, KW)
    win = win[:, ::stride, ::stride, :, :, :][:, :OH, :OW]    # 按步长采样，再裁到 OH×OW
    cols = np.ascontiguousarray(win.transpose(0, 1, 2, 4, 5, 3))
    cols = cols.reshape(N * OH * OW, KH * KW * C)
    wmat = w.reshape(KH * KW * C, F)
    out = cols @ wmat + b
    out = out.reshape(N, OH, OW, F)
    cache = (xp.shape, cols, w, b, stride, pad, x.shape)
    return out, cache


def maxpool_forward(x, size=2, stride=2):
    N, H, W, C = x.shape
    OH = (H - size) // stride + 1
    OW = (W - size) // stride + 1
    if size == stride and H % size == 0 and W % size == 0:
        # 窗口不重叠：直接 reshape 成 (N, OH, size, OW, size, C)，在 size 那两维取最大
        # 原来两层循环要跑 OH*OW 次（pool1 是 1024 次），向量化后快约 2 倍
        xr = x.reshape(N, OH, size, OW, size, C)
        out = xr.max(axis=(2, 4))
        mask = (xr == out[:, :, None, :, None, :]).reshape(N, H, W, C)
    else:
        out = np.zeros((N, OH, OW, C), dtype=np.float32)
        mask = np.zeros_like(x, dtype=bool)
        for i in range(OH):
            for j in range(OW):
                hs = i * stride
                ws = j * stride
                window = x[:, hs:hs+size, ws:ws+size, :]
                m = window.max(axis=(1, 2))
                out[:, i, j, :] = m
                mask[:, hs:hs+size, ws:ws+size, :] = (window == m[:, None, None, :])
    cache = (mask, size, stride, x.shape)
    return out, cache


def conv_backward(dout, cache):
    xp_shape, cols, w, b, stride, pad, x_shape = cache
    N, OH, OW, F = dout.shape
    KH, KW, C, _ = w.shape
    dout_mat = dout.reshape(N * OH * OW, F)
    wmat = w.reshape(KH * KW * C, F)
    dw = cols.T @ dout_mat
    dw = dw.reshape(KH, KW, C, F)
    db = dout_mat.sum(axis=0)
    dcols = dout_mat @ wmat.T
    dcols = dcols.reshape(N, OH, OW, KH, KW, C)
    dxp = np.zeros(xp_shape, dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            dxp[:, i*stride:i*stride+KH, j*stride:j*stride+KW, :] += dcols[:, i, j]#
    if pad > 0:
        dx = dxp[:, pad:pad+x_shape[1], pad:pad+x_shape[2], :]
    else:
        dx = dxp
    return dx, dw, db


def maxpool_backward(dout, cache):
    mask, size, stride, x_shape = cache
    N, OH, OW, C = dout.shape
    H, W = x_shape[1], x_shape[2]
    if size == stride and H % size == 0 and W % size == 0:
        # 窗口不重叠：mask 和 dout 都 reshape 后直接广播相乘，一步完成
        # 原来两层循环要跑 OH*OW 次，向量化后快 1.5~2 倍
        dx = (mask.reshape(N, OH, size, OW, size, C)
              * dout[:, :, None, :, None, :]).reshape(N, H, W, C)
        return dx.astype(np.float32)
    dx = np.zeros(x_shape, dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            hs = i * stride
            ws = j * stride
            dx[:, hs:hs+size, ws:ws+size, :] += (
                mask[:, hs:hs+size, ws:ws+size, :]
                * dout[:, i, j][:, None, None, :]
            )
    return dx


def he_init_conv(shape):
    KH, KW, C, F = shape
    fan_in = KH * KW * C
    return (np.random.randn(*shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)


def he_init(shape):
    return (np.random.randn(*shape) * np.sqrt(2.0 / shape[0])).astype(np.float32)


# ==================== 激活 / softmax / 损失 ====================
def relu(Z):            return np.maximum(0, Z)
def relu_derivative(Z): return (Z > 0).astype(np.float32)


def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    expZ = np.exp(Z)
    return expZ / np.sum(expZ, axis=1, keepdims=True)


# ==================== 在线数据增强（只在训练时用）====================
AUG_BRIGHT   = 0.20
AUG_CONTRAST = 0.20
AUG_CROP     = 0.125    # 随机裁剪：每边裁掉 12.5%（8 个像素），再双线性放大回 64×64


def augment_batch(xb):
    """对一批图片做随机增强。xb: (B,64,64,3) float32，值域 [0,1]"""
    B, H, W, C = xb.shape
    out = xb.copy()

    # ① 亮度抖动：整张图变亮或变暗。野外蝴蝶照片光照差异很大，这是最主要的干扰源
    k = np.random.uniform(1 - AUG_BRIGHT, 1 + AUG_BRIGHT, (B, 1, 1, 1)).astype(np.float32)
    out *= k

    # ② 对比度抖动：以每张图自己的均值为中心，把明暗差距拉大或压小
    c  = np.random.uniform(1 - AUG_CONTRAST, 1 + AUG_CONTRAST, (B, 1, 1, 1)).astype(np.float32)
    mu = out.mean(axis=(1, 2, 3), keepdims=True)
    out = (out - mu) * c + mu

    # ③ 随机裁剪：每张图随机裁一块 56×56，再用双线性插值放大回 64×64
    #    作用相当于「拍摄距离和取景位置随机变化」
    #    ⚠️ 插值的索引和权重对所有图都一样，先算好放循环外面，别在循环里重复算
    s  = int(H * (1 - AUG_CROP))
    ys = np.clip((np.arange(H) + 0.5) * s / H - 0.5, 0, s - 1)
    xs = np.clip((np.arange(W) + 0.5) * s / W - 0.5, 0, s - 1)
    y0 = np.floor(ys).astype(np.int32); y1 = np.minimum(y0 + 1, s - 1)
    x0 = np.floor(xs).astype(np.int32); x1 = np.minimum(x0 + 1, s - 1)
    wy = (ys - y0)[:, None, None].astype(np.float32)      # (H,1,1)
    wx = (xs - x0)[None, :, None].astype(np.float32)      # (1,W,1)

    for i in range(B):
        h0 = np.random.randint(0, H - s + 1)
        w0 = np.random.randint(0, W - s + 1)
        crop = out[i, h0:h0 + s, w0:w0 + s, :]           # (s,s,C)
        top = crop[y0][:, x0] * (1 - wx) + crop[y0][:, x1] * wx
        bot = crop[y1][:, x0] * (1 - wx) + crop[y1][:, x1] * wx
        out[i] = top * (1 - wy) + bot * wy

    np.clip(out, 0.0, 1.0, out=out)     # 亮度/对比度可能把值推出 [0,1]，裁回来
    return out


def forward_pass(X, params):
    cache = {'A0': X}
    Z1 = X @ params['W1'] + params['b1']
    A1 = relu(Z1)
    cache['Z1'], cache['A1'] = Z1, A1
    Z2 = A1 @ params['W2'] + params['b2']
    A2 = softmax(Z2)
    cache['Z2'], cache['A2'] = Z2, A2
    return A2, cache


def backward_pass(X, y_onehot, params, cache):
    m = X.shape[0]
    grads = {}
    dZ2 = (cache['A2'] - y_onehot) / m
    grads['W2'] = cache['A1'].T @ dZ2
    grads['b2'] = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ params['W2'].T
    dZ1 = dA1 * relu_derivative(cache['Z1'])
    grads['W1'] = cache['A0'].T @ dZ1
    grads['b1'] = np.sum(dZ1, axis=0, keepdims=True)
    dA0 = dZ1 @ params['W1'].T
    return grads, dA0


def one_hot(y, num_classes=10): return np.eye(num_classes)[y]


def cross_entropy_error(y, t):
    delta = 1e-7
    return -np.sum(t * np.log(y + delta)) / y.shape[0]


def adam(name, g):
    o = opt[name]
    o['m'] = 0.9   * o['m'] + 0.1   * g
    o['v'] = 0.999 * o['v'] + 0.001 * g * g
    mh = o['m'] / (1 - 0.9**step)
    vh = o['v'] / (1 - 0.999**step)
    return lr * mh / (np.sqrt(vh) + 1e-8)

# ==================== 验证 ====================
def evaluate(bs=128):
    total_loss, ok = 0.0, 0
    for s in range(0, len(X_val), bs):
        x  = X_val[s:s+bs]
        y_ = y_val[s:s+bs]

        if GPU_MODE == "full":
            prob, _ = trainer.forward(x, augment=False)             # 验证不做增强
            y_oh = one_hot(y_, len(classes))
            total_loss += cross_entropy_error(prob, y_oh) * len(y_)
            ok += (prob.argmax(axis=1) == y_).sum()
            continue

        if GPU_MODE == "conv":
            d_gap, _ = conv_stack_gpu(x)                # 验证不需要反向，缓存会浪费但正确
            gap = ca.to_host(d_gap, (len(x), FC_IN))
        else:
            o1, _ = conv_forward(x, conv1_w, conv1_b, 1, 1)
            p1, _ = maxpool_forward(relu(o1), 2, 2)                 # ← relu
            o2, _ = conv_forward(p1, conv2_w, conv2_b, 1, 1)
            p2, _ = maxpool_forward(relu(o2), 2, 2)                 # ← relu
            o3, _ = conv_forward(p2, conv3_w, conv3_b, 1, 1)
            p3, _ = maxpool_forward(relu(o3), 2, 2)                 # ← relu

            gap, _ = global_avg_pool_forward(p3)                    # ← GAP

        prob, _ = forward_pass(gap, params)

        total_loss += cross_entropy_error(prob, one_hot(y_, len(classes))) * len(y_)
        ok += (prob.argmax(axis=1) == y_).sum()

    return ok / len(X_val), total_loss / len(X_val)


# ==================== 全局平均池化 ====================
def global_avg_pool_forward(x):
    """x: (B,H,W,C) -> (B,C)  每个通道取平均"""
    return x.mean(axis=(1, 2)), x.shape


def global_avg_pool_backward(dout, x_shape):
    """dout: (B,C) -> (B,H,W,C)  把梯度平均摊回每个位置"""
    N, H, W, C = x_shape
    scale = 1.0 / (H * W)                      # 1/64
    return np.broadcast_to(dout[:, None, None, :] * scale,
                           x_shape).astype(np.float32)


# ==================== 预测函数 ====================
def predict(img):
    """img 是用户上传的 PIL 图片"""
    if img is None:
        return {}

    # ① 预处理 —— 必须和训练时一模一样
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = x[None, ...]                              # (1, S, S, 3)

    # ② 前向（conv → relu → pool，然后 GAP）
    o1, _ = conv_forward(x, conv1_w, conv1_b, 1, 1)
    p1, _ = maxpool_forward(relu(o1), 2, 2)                     # ← relu
    o2, _ = conv_forward(p1, conv2_w, conv2_b, 1, 1)
    p2, _ = maxpool_forward(relu(o2), 2, 2)                     # ← relu
    o3, _ = conv_forward(p2, conv3_w, conv3_b, 1, 1)
    p3, _ = maxpool_forward(relu(o3), 2, 2)                     # ← relu

    gap, _ = global_avg_pool_forward(p3)                        # ← GAP (1,128)
    prob, _ = forward_pass(gap, params)                         # (1, 100)

    # ③ 取前 3 名
    prob = prob[0]
    top3 = np.argsort(prob)[::-1][:3]
    return {classes[i]: float(prob[i]) for i in top3}


# ==================== 读图 =====================================================================================================================================================
root = TRAIN_DIR

classes = sorted(d for d in os.listdir(root)
                 if os.path.isdir(os.path.join(root, d)))     # ← 过滤目录
X, y = [], []

for idx, name in enumerate(classes):
    folder = os.path.join(root, name)
    for fn in os.listdir(folder):
        img = Image.open(os.path.join(folder, fn)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        X.append(np.asarray(img, dtype=np.float32) / 255.0)
        y.append(idx)                  # 这个类别对应的编号

X = np.array(X)
y = np.array(y)
print("全部数据:", X.shape)

# ==================== 划分 ====================
rng = np.random.RandomState(42)
idx = rng.permutation(len(X))
n_val = int(len(X) * 0.2)
X_val,   y_val   = X[idx[:n_val]],  y[idx[:n_val]]      # 验证集
X_train, y_train = X[idx[n_val:]],  y[idx[n_val:]]      # 训练集

del X, y                                                # ← 释放原数据
gc.collect()

# ==================== 数据增强：水平翻转（只对训练集） ====================
X_train = np.concatenate([X_train, X_train[:, :, ::-1, :]], axis=0)
y_train = np.concatenate([y_train, y_train], axis=0)

print("训练集:", X_train.shape[0], "  验证集:", X_val.shape[0])

# ==================== 初始化 ====================
conv1_w = he_init_conv((3, 3, 3, 32));    conv1_b = np.zeros(32,  dtype=np.float32)
conv2_w = he_init_conv((3, 3, 32, 64));   conv2_b = np.zeros(64,  dtype=np.float32)
conv3_w = he_init_conv((3, 3, 64, 128));  conv3_b = np.zeros(128, dtype=np.float32)
if USE_CONV4:
    conv4_w = he_init_conv((3, 3, 128, 128)); conv4_b = np.zeros(128, dtype=np.float32)
else:
    conv4_w, conv4_b = None, None

# 全局平均池化后，每个通道压成 1 个数 → 输入维度 = 通道数 128
FC_IN = 128                                        # ← 8192 → 128
layer_sizes = [FC_IN, 128, len(classes)]           # [128, 128, 100]
params = {}
for i in range(len(layer_sizes) - 1):
    params[f'W{i+1}'] = he_init((layer_sizes[i], layer_sizes[i+1]))
    params[f'b{i+1}'] = np.zeros((1, layer_sizes[i+1]), dtype=np.float32)

print("conv1_w std:", conv1_w.std())        # 期望 ≈ 0.27
print("conv2_w std:", conv2_w.std())        # 期望 ≈ 0.083
print("conv3_w std:", conv3_w.std())        # 期望 ≈ 0.059
print("W1      std:", params['W1'].std())   # 期望 ≈ 0.125
print("FC_IN       :", FC_IN)               # 期望 128

total_params = (conv1_w.size + conv1_b.size + conv2_w.size + conv2_b.size +
                conv3_w.size + conv3_b.size +
                sum(p.size for p in params.values()))
if USE_CONV4:
    total_params += conv4_w.size + conv4_b.size
print(f"总参数量    : {total_params:,}")     # 期望 ≈ 122,660

# ==================== Adam 状态 ====================
opt = {}
for name_, arr in [('conv1_w', conv1_w), ('conv1_b', conv1_b),
                   ('conv2_w', conv2_w), ('conv2_b', conv2_b),
                   ('conv3_w', conv3_w), ('conv3_b', conv3_b),
                   ('W1', params['W1']), ('b1', params['b1']),
                   ('W2', params['W2']), ('b2', params['b2'])]:
    opt[name_] = {'m': np.zeros_like(arr), 'v': np.zeros_like(arr)}
if USE_CONV4:
    for name_, arr in [('conv4_w', conv4_w), ('conv4_b', conv4_b)]:
        opt[name_] = {'m': np.zeros_like(arr), 'v': np.zeros_like(arr)}

step = 0

# ==================== GPU 卷积栈（放在权重之后，方便直接引用全局变量）====================
# ⚠️ 一个容易搞错的等价性：numpy 版是
#       o3 = conv(...)            # 未激活
#       r3 = relu(o3)             # 激活后
#       do3 = dr3 * (o3 > 0)      # 用「未激活」判导
#    GPU 版为了省显存，把 relu 就地做（o3 变成 relu(o3)），然后用 o3 > 0 判导。
#    两者等价，因为 relu(z) > 0  <=>  z > 0（z=0 时两边都判 0）。
def conv_stack_gpu(xb):
    """GPU 前向：conv→relu→pool 三层 + GAP。返回 (gap 显存句柄, state)"""
    d_xb = ca.to_dev(xb)
    d_w1, d_b1 = ca.to_dev(conv1_w), ca.to_dev(conv1_b)
    d_w2, d_b2 = ca.to_dev(conv2_w), ca.to_dev(conv2_b)
    d_w3, d_b3 = ca.to_dev(conv3_w), ca.to_dev(conv3_b)

    o1, c1 = ca.conv_forward(d_xb, d_w1, d_b1, 1, 1)
    ca.relu_(o1)
    p1, k1 = ca.maxpool_forward(o1, 2, 2)

    o2, c2 = ca.conv_forward(p1, d_w2, d_b2, 1, 1)
    ca.relu_(o2)
    p2, k2 = ca.maxpool_forward(o2, 2, 2)

    o3, c3 = ca.conv_forward(p2, d_w3, d_b3, 1, 1)
    ca.relu_(o3)
    p3, k3 = ca.maxpool_forward(o3, 2, 2)

    gap, gs = ca.gap_forward(p3)
    return gap, (o1, c1, k1, o2, c2, k2, o3, c3, k3, gs)


def conv_stack_gpu_backward(d_gap_np, state):
    """GPU 反向：GAP⁻¹ → pool⁻¹ → relu' → conv⁻¹。返回 6 个 numpy 梯度"""
    o1, c1, k1, o2, c2, k2, o3, c3, k3, gs = state
    d_dgap = ca.to_dev(d_gap_np)

    dp3 = ca.gap_backward(d_dgap, gs)
    dr3 = ca.maxpool_backward(dp3, k3)
    ca.relu_backward_(dr3, o3)
    dp2, d_w3, d_b3 = ca.conv_backward(dr3, c3)

    dr2 = ca.maxpool_backward(dp2, k2)
    ca.relu_backward_(dr2, o2)
    dp1, d_w2, d_b2 = ca.conv_backward(dr2, c2)

    dr1 = ca.maxpool_backward(dp1, k1)
    ca.relu_backward_(dr1, o1)
    _, d_w1, d_b1 = ca.conv_backward(dr1, c1)
    ca.sync()

    return (ca.to_host(d_w1, conv1_w.shape), ca.to_host(d_b1, conv1_b.shape),
            ca.to_host(d_w2, conv2_w.shape), ca.to_host(d_b2, conv2_b.shape),
            ca.to_host(d_w3, conv3_w.shape), ca.to_host(d_b3, conv3_b.shape))


# ==================== 训练 ====================
lr         = _args.lr
batch_size = 64
epochs     = EPOCHS_CFG
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'epoch_sec': []}
best_acc, best_state = 0.0, None
T_TRAIN0 = time.time()
HID = params['W1'].shape[1]        # 隐藏层宽度（128）

# ---------- 全 GPU 训练器（--gpu full 时才创建）----------
trainer = None
if GPU_MODE == "full":
    import gpu_trainer
    trainer = gpu_trainer.GpuTrainer(
        conv_shapes=[('conv1_w', conv1_w.shape), ('conv1_b', conv1_b.shape),
                     ('conv2_w', conv2_w.shape), ('conv2_b', conv2_b.shape),
                     ('conv3_w', conv3_w.shape), ('conv3_b', conv3_b.shape)]
                    + ([('conv4_w', conv4_w.shape), ('conv4_b', conv4_b.shape)]
                       if USE_CONV4 else []),
        fc_shapes=[('W1', (FC_IN, HID)), ('b1', (1, HID)),
                   ('W2', (HID, len(classes))), ('b2', (1, len(classes)))],
        num_classes=len(classes), lr=lr, img_size=IMG_SIZE,
        fc_in=FC_IN, hid=HID, n_conv=(4 if USE_CONV4 else 3))
    trainer.push_weights({
        'conv1_w': conv1_w, 'conv1_b': conv1_b,
        'conv2_w': conv2_w, 'conv2_b': conv2_b,
        'conv3_w': conv3_w, 'conv3_b': conv3_b,
        'conv4_w': conv4_w, 'conv4_b': conv4_b,
        'W1': params['W1'], 'b1': params['b1'],
        'W2': params['W2'], 'b2': params['b2'],
    })
    _nn = sum(p.size for p in trainer.p.values())
    print(f"  训练器就绪：{len(trainer.p)} 个参数张量，共 {_nn:,} 个数")
    print(f"  显存池: {ca.stats()}")

# ---------- 早停配置 ----------
ES_PATIENCE  = _args.patience   # 连续 N 轮没进步就停（--patience 可改）
ES_MIN_DELTA = 0.005    # 容差
best_loss    = float('inf')   # 历史最低 val_loss
no_improve   = 0              # 已经连续多少轮没进步
stopped_epoch = None          # 实际跑到了第几轮

for epoch in range(epochs):
    T_EPOCH0 = time.time()
    if epoch == 0:
        print(f"配置: lr={lr}  增强={'开' if USE_AUG else '关'}  早停耐心={ES_PATIENCE}")
    print(f"开始第{epoch+1}轮")
    perm = rng.permutation(len(X_train))
    total_loss, correct, total = 0.0, 0, 0

    for start in range(0, len(X_train), batch_size):
        _tA = time.perf_counter()
        bidx = perm[start:start + batch_size]
        xb   = X_train[bidx]
        yb   = y_train[bidx]
        B    = len(yb)
        _tick("1. 取 batch", _tA)

        # ================= 全流程 GPU（增强/卷积/全连接/Adam 都在显卡上）=================
        if GPU_MODE == "full":
            _tA = time.perf_counter()
            prob, gst = trainer.forward(xb, augment=USE_AUG)      # 传未增强的原始图
            _tick("2+3. GPU 前向(含增强)", _tA)

            _tA = time.perf_counter()
            y_onehot = one_hot(yb, len(classes))
            loss = cross_entropy_error(prob, y_onehot)
            total_loss += loss * B
            correct    += (prob.argmax(axis=1) == yb).sum()
            total      += B
            _tick("4. 损失/统计", _tA)

            _tA = time.perf_counter()
            trainer.backward_and_step(gst, y_onehot)
            _tick("5. GPU 反向+Adam", _tA)

            if epoch == 0 and start == 0:
                print(f"  [自检] prob 行和 {prob.sum(1).mean():.6f}  "
                      f"loss={loss:.4f}")
            continue

        # ---------- 在线数据增强（只对训练批次做）----------
        _tA = time.perf_counter()
        xb = augment_batch(xb) if USE_AUG else xb
        _tick("2. augment", _tA)

        _tA = time.perf_counter()
        if GPU_MODE == "conv":
            # ---------- GPU 前向：卷积栈在显卡上，中间结果不回主机 ----------
            d_gap, gpu_state = conv_stack_gpu(xb)
            gap = ca.to_host(d_gap, (B, FC_IN))
        else:
            # ---------- 前向：conv → relu → pool，三层 ----------
            o1,  c1  = conv_forward(xb, conv1_w, conv1_b, 1, 1)   # (B,64,64,32)
            r1       = relu(o1)                                    # ← relu
            p1,  cp1 = maxpool_forward(r1, 2, 2)                   # (B,32,32,32)

            o2,  c2  = conv_forward(p1, conv2_w, conv2_b, 1, 1)   # (B,32,32,64)
            r2       = relu(o2)                                    # ← relu
            p2,  cp2 = maxpool_forward(r2, 2, 2)                   # (B,16,16,64)

            o3,  c3  = conv_forward(p2, conv3_w, conv3_b, 1, 1)   # (B,16,16,128)
            r3       = relu(o3)                                    # ← relu
            p3,  cp3 = maxpool_forward(r3, 2, 2)                   # (B, 8, 8,128)

            # ---------- 全局平均池化 ----------
            gap, p3_shape = global_avg_pool_forward(p3)            # (B,128)

        _tick("3. GPU 前向", _tA)

        # ---------- 全连接（始终在 numpy，只占 5% 计算量）----------
        _tA = time.perf_counter()
        prob, cache = forward_pass(gap, params)

        # ---------- 损失 ----------
        y_onehot = one_hot(yb, len(classes))
        loss = cross_entropy_error(prob, y_onehot)

        # ---------- 全连接反向 ----------
        grads, d_gap = backward_pass(gap, y_onehot, params, cache)
        _tick("4. 全连接前向+反向", _tA)

        _tA = time.perf_counter()
        if GPU_MODE == "conv":
            # ---------- GPU 反向 ----------
            dw1, db1, dw2, db2, dw3, db3 = conv_stack_gpu_backward(d_gap, gpu_state)
        else:
            # ---------- 反向：GAP⁻¹ → pool⁻¹ → relu' → conv⁻¹ ----------
            dp3 = global_avg_pool_backward(d_gap, p3_shape)        # ← GAP 反向

            dr3 = maxpool_backward(dp3, cp3)                       # (B,16,16,128)
            do3 = dr3 * relu_derivative(o3)                        # ← relu
            dp2, dw3, db3 = conv_backward(do3, c3)                 # (B,16,16, 64)

            dr2 = maxpool_backward(dp2, cp2)                       # (B,32,32, 64)
            do2 = dr2 * relu_derivative(o2)                        # ← relu
            dp1, dw2, db2 = conv_backward(do2, c2)                 # (B,32,32, 32)

            dr1 = maxpool_backward(dp1, cp1)                       # (B,64,64, 32)
            do1 = dr1 * relu_derivative(o1)                        # ← relu
            _,   dw1, db1 = conv_backward(do1, c1)
        _tick("5. GPU 反向", _tA)

        # ---------- 健康检查（第 1 轮第 1 批，确认后可以删） ----------
        if epoch == 0 and start == 0:
            print(f"  [自检] gap 范围 {gap.min():.3f}~{gap.max():.3f}  "
                  f"std={gap.std():.3f}")
            print(f"  [自检] A1 非零比 {(cache['A1'] != 0).mean():.3f}  "
                  f"|d_gap|max {np.abs(d_gap).max():.2e}  "
                  f"|dw1|max {np.abs(dw1).max():.2e}")

        # ---------- 更新（Adam） ----------
        _tA = time.perf_counter()
        step += 1
        conv1_w      -= adam('conv1_w', dw1);      conv1_b      -= adam('conv1_b', db1)
        conv2_w      -= adam('conv2_w', dw2);      conv2_b      -= adam('conv2_b', db2)
        conv3_w      -= adam('conv3_w', dw3);      conv3_b      -= adam('conv3_b', db3)
        params['W1'] -= adam('W1', grads['W1']);   params['b1'] -= adam('b1', grads['b1'])
        params['W2'] -= adam('W2', grads['W2']);   params['b2'] -= adam('b2', grads['b2'])
        _tick("6. Adam 更新", _tA)

        # ---------- 统计 ----------
        total_loss += loss * B
        correct    += (prob.argmax(axis=1) == yb).sum()
        total      += B

    # ---------- 算平均数 ----------
    train_loss = total_loss / total
    train_acc  = correct / total

    # ---------- 全 GPU 模式：把权重从显存拉回主机 ----------
    # 后面的 best_state 快照和 npz 保存都需要 numpy 副本，所以每轮结束同步一次。
    if GPU_MODE == "full":
        _w = trainer.pull_weights()
        conv1_w = _w['conv1_w']; conv1_b = _w['conv1_b']
        conv2_w = _w['conv2_w']; conv2_b = _w['conv2_b']
        conv3_w = _w['conv3_w']; conv3_b = _w['conv3_b']
        if USE_CONV4:
            conv4_w = _w['conv4_w']; conv4_b = _w['conv4_b']
        params['W1'] = _w['W1']; params['b1'] = _w['b1']
        params['W2'] = _w['W2']; params['b2'] = _w['b2']

    if PROFILE:
        _nb = (len(X_train) + batch_size - 1) // batch_size
        print("    [剖析] 每 batch 耗时：")
        _sum = 0.0
        for _k in sorted(_PROF.keys()):
            _v = _PROF[_k] / _nb / (epoch + 1) * 1000
            _sum += _v
            print(f"      {_k:22s} {_v:8.2f} ms")
        print(f"      {'合计(不含评估)':22s} {_sum:8.2f} ms")

    # ---------- 验证 ----------
    val_acc, val_loss = evaluate()

    # ---------- 记录曲线数据 ----------
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    # ---------- 保存最好的 ----------
    if val_acc > best_acc:
        best_acc = val_acc
        best_state = {
            'conv1_w': conv1_w.copy(), 'conv1_b': conv1_b.copy(),
            'conv2_w': conv2_w.copy(), 'conv2_b': conv2_b.copy(),
            'conv3_w': conv3_w.copy(), 'conv3_b': conv3_b.copy(),
            'conv4_w': (conv4_w.copy() if USE_CONV4 else None),
            'conv4_b': (conv4_b.copy() if USE_CONV4 else None),
            'params': {k: v.copy() for k, v in params.items()},
        }

    ep_sec = time.time() - T_EPOCH0
    history['epoch_sec'].append(ep_sec)
    print(f"epoch {epoch + 1:2d}/{epochs}  "
          f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
          f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
          f"耗时={ep_sec:.1f}s")

    # ---------- 早停判定 ----------
    # 只有当 val_loss 低于「历史最低 × (1 - 容差)」时，才算真的进步
    if val_loss < best_loss * (1 - ES_MIN_DELTA):
        best_loss  = val_loss
        no_improve = 0
        mark = "← 新低"
    else:
        no_improve += 1
        mark = f"← 无进步 {no_improve}/{ES_PATIENCE}"

    print(f"          [早停] 历史最低 val_loss={best_loss:.4f}  "
          f"门槛={best_loss * (1 - ES_MIN_DELTA):.4f}  {mark}")

    if no_improve >= ES_PATIENCE:
        stopped_epoch = epoch + 1
        print(f"\n>>> 早停触发：连续 {ES_PATIENCE} 轮 val_loss 没有实质性下降"
              f"（容差 {ES_MIN_DELTA*100:.1f}%），停止训练于第 {stopped_epoch} 轮")
        break

if stopped_epoch is None:
    stopped_epoch = epochs

print(f"\n实际训练 {stopped_epoch} 轮（原计划 {epochs} 轮，"
      f"{'提前停止，省下 ' + str(epochs - stopped_epoch) + ' 轮' if stopped_epoch < epochs else '跑满全程'}）")
_total = time.time() - T_TRAIN0
_ne = max(len(history["epoch_sec"]), 1)
print(f"训练总耗时 = {_total:.1f} 秒（{_ne} 轮，平均 {_total/_ne:.1f} 秒/轮）")
print(f"最佳 val_acc = {best_acc:.4f}")

# ==================== 恢复最好的权重 ====================
conv1_w = best_state['conv1_w'];  conv1_b = best_state['conv1_b']
conv2_w = best_state['conv2_w'];  conv2_b = best_state['conv2_b']
conv3_w = best_state['conv3_w'];  conv3_b = best_state['conv3_b']
conv4_w = best_state['conv4_w'];  conv4_b = best_state['conv4_b']
params  = best_state['params']

# ==================== 保存模型 ====================
# n_conv 一起存进去，评测脚本靠它判断该用 3 层还是 4 层卷积
_ckpt = dict(conv1_w=best_state['conv1_w'], conv1_b=best_state['conv1_b'],
             conv2_w=best_state['conv2_w'], conv2_b=best_state['conv2_b'],
             conv3_w=best_state['conv3_w'], conv3_b=best_state['conv3_b'],
             W1=best_state['params']['W1'], b1=best_state['params']['b1'],
             W2=best_state['params']['W2'], b2=best_state['params']['b2'],
             n_conv=np.array(4 if USE_CONV4 else 3))
if USE_CONV4:
    _ckpt['conv4_w'] = best_state['conv4_w']
    _ckpt['conv4_b'] = best_state['conv4_b']
np.savez(MODEL_OUT, **_ckpt)

print("模型已保存为 " + MODEL_OUT)

# ==================== 绘制曲线图 ====================
n_done = len(history['train_loss'])
xs = range(1, n_done + 1)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(xs, history['train_loss'], marker='o', label='train')
plt.plot(xs, history['val_loss'],   marker='s', label='val')
plt.axvline(x=stopped_epoch, color='gray', linestyle='--', linewidth=1)
plt.xlabel('epoch'); plt.ylabel('loss'); plt.title('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(xs, history['train_acc'], marker='o', label='train')
plt.plot(xs, history['val_acc'],   marker='s', label='val')
plt.axvline(x=stopped_epoch, color='gray', linestyle='--', linewidth=1)
plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.title('Accuracy')
plt.legend()

plt.savefig(CURVE_OUT, dpi=150)
plt.show()