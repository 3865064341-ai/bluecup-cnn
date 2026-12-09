import os
import gc
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
import matplotlib.pyplot as plt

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
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    # im2col：用滑动窗口视图一次性取出所有窗口，避免 OH*OW 次 Python 循环
    # 原来这里是两层 for 循环（conv1 要跑 64*64=4096 次），改成向量化后快 1.5~2 倍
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


# ==================== 批归一化（BatchNorm）====================
# 关键点：训练时用「当前这一批」的均值和方差，同时把统计量混进一份滑动平均；
#         推理时必须改用累积的滑动平均，否则训练/推理的结果对不上（而且不报错）。
#         这个开关由训练循环设 True、evaluate()/predict() 设 False。
TRAINING    = True     # True = 训练模式；False = 推理模式
BN_MOMENTUM = 0.1      # 滑动平均的更新速度（新值占 10%）
BN_EPS      = 1e-5     # 防止除以 0


def bn_forward(x, gamma, beta, run_mean, run_var, training=None):
    """x: (B, C)，按「列（通道）」归一化。gamma/beta 是可学习的缩放和平移。"""
    if training is None:
        training = TRAINING
    if training:
        mu   = x.mean(axis=0, keepdims=True)          # (1,C) 这一批的均值
        var  = x.var(axis=0, keepdims=True)           # (1,C) 这一批的方差
        std  = np.sqrt(var + BN_EPS)
        xhat = (x - mu) / std                         # 标准化
        # 顺手把这一批的统计量混进滑动平均（推理时要用这一份）
        run_mean[...] = (1 - BN_MOMENTUM) * run_mean + BN_MOMENTUM * mu
        run_var[...]  = (1 - BN_MOMENTUM) * run_var  + BN_MOMENTUM * var
        cache = (xhat, std, gamma)
    else:
        xhat = (x - run_mean) / np.sqrt(run_var + BN_EPS)   # 用累积的统计量
        cache = None
    return gamma * xhat + beta, cache


def bn_backward(dout, cache):
    """返回 dx, dgamma, dbeta。dx 的公式是 BN 论文里的标准形式。"""
    xhat, std, gamma = cache
    B = dout.shape[0]
    dgamma = np.sum(dout * xhat, axis=0, keepdims=True)
    dbeta  = np.sum(dout, axis=0, keepdims=True)
    dxhat  = dout * gamma
    dx = (1.0 / B) / std * (B * dxhat
                            - dxhat.sum(axis=0, keepdims=True)
                            - xhat * (dxhat * xhat).sum(axis=0, keepdims=True))
    return dx, dgamma, dbeta


# ==================== 在线数据增强（只在训练时用）====================
# 为什么要加：第 25 轮 train_acc=85.9% 而 val_acc=69.4%，差 16.5% —— 典型的过拟合。
#             增强让每轮看到的图都不一样，逼模型学规律而不是记图。
# 为什么在线做：离线做要复制好几份数据，内存扛不住；在线做每批现算，零额外内存。
# ⚠️ 只能用在训练集，验证集和测试集绝对不能增强。
AUG_BRIGHT   = 0.20     # 亮度抖动：每张图乘一个 0.8~1.2 的随机系数
AUG_CONTRAST = 0.20     # 对比度抖动：像素值相对自身的均值拉开或压近 ±20%
AUG_CROP     = 0.125    # 随机裁剪：每边裁掉 12.5%（8 个像素），再最近邻放大回 64×64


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
    N1, cn1 = bn_forward(Z1, params['g1'], params['be1'], params['rm1'], params['rv1'])
    A1 = relu(N1)                                     # ← 先 BN 归一化，再 ReLU
    cache['Z1'], cache['N1'], cache['A1'], cache['cn1'] = Z1, N1, A1, cn1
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
    dN1 = dA1 * relu_derivative(cache['N1'])          # ReLU 的导数要看 BN 之后的值
    dZ1, grads['g1'], grads['be1'] = bn_backward(dN1, cache['cn1'])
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
    global TRAINING
    was_training = TRAINING
    TRAINING = False              # ← 推理模式：BN 改用滑动平均的统计量
    total_loss, ok = 0.0, 0
    for s in range(0, len(X_val), bs):
        x  = X_val[s:s+bs]
        y_ = y_val[s:s+bs]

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

    TRAINING = was_training       # 恢复训练模式，否则后面的训练会用错统计量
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
    global TRAINING
    if img is None:
        return {}

    was_training = TRAINING
    TRAINING = False              # ← 推理模式：BN 必须用滑动平均的统计量

    # ① 预处理 —— 必须和训练时一模一样
    img = img.convert("RGB").resize((64, 64))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = x[None, ...]                              # (1, 64, 64, 3)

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
    TRAINING = was_training       # 恢复原模式
    return {classes[i]: float(prob[i]) for i in top3}


# ==================== 读图 =====================================================================================================================================================
root = r"D:\Pythoncode\butterfly\train"

classes = sorted(d for d in os.listdir(root)
                 if os.path.isdir(os.path.join(root, d)))     # ← 过滤目录
X, y = [], []

for idx, name in enumerate(classes):
    folder = os.path.join(root, name)
    for fn in os.listdir(folder):
        img = Image.open(os.path.join(folder, fn)).convert("RGB").resize((64, 64))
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

# 全局平均池化后，每个通道压成 1 个数 → 输入维度 = 通道数 128
FC_IN = 128                                        # ← 8192 → 128
layer_sizes = [FC_IN, 128, len(classes)]           # [128, 128, 100]
params = {}
for i in range(len(layer_sizes) - 1):
    params[f'W{i+1}'] = he_init((layer_sizes[i], layer_sizes[i+1]))
    params[f'b{i+1}'] = np.zeros((1, layer_sizes[i+1]), dtype=np.float32)

# ---- 批归一化参数（只加在隐藏层 W1 之后）----
# g1 = gamma（缩放，初始 1）、be1 = beta（平移，初始 0），这两个是要训练的
# rm1 / rv1 = 滑动平均的均值/方差，不参与训练，但推理时必须用，所以要一起存进 npz
HID = layer_sizes[1]                               # 128
params['g1']  = np.ones((1, HID),  dtype=np.float32)
params['be1'] = np.zeros((1, HID), dtype=np.float32)
params['rm1'] = np.zeros((1, HID), dtype=np.float32)
params['rv1'] = np.ones((1, HID),  dtype=np.float32)

print("conv1_w std:", conv1_w.std())        # 期望 ≈ 0.27
print("conv2_w std:", conv2_w.std())        # 期望 ≈ 0.083
print("conv3_w std:", conv3_w.std())        # 期望 ≈ 0.059
print("W1      std:", params['W1'].std())   # 期望 ≈ 0.125
print("FC_IN       :", FC_IN)               # 期望 128

total_params = (conv1_w.size + conv1_b.size + conv2_w.size + conv2_b.size +
                conv3_w.size + conv3_b.size +
                sum(p.size for p in params.values()))
print(f"总参数量    : {total_params:,}")     # 期望 ≈ 122,660

# ==================== Adam 状态 ====================
opt = {}
for name_, arr in [('conv1_w', conv1_w), ('conv1_b', conv1_b),
                   ('conv2_w', conv2_w), ('conv2_b', conv2_b),
                   ('conv3_w', conv3_w), ('conv3_b', conv3_b),
                   ('W1', params['W1']), ('b1', params['b1']),
                   ('W2', params['W2']), ('b2', params['b2']),
                   ('g1', params['g1']), ('be1', params['be1'])]:
    opt[name_] = {'m': np.zeros_like(arr), 'v': np.zeros_like(arr)}

step = 0

# ==================== 训练 ====================
lr         = 0.001
batch_size = 64
epochs     = 3
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_acc, best_state = 0.0, None

# ---------- 早停配置 ----------
# 判据用 val_loss（验证集损失）：它比准确率灵敏，过拟合刚开始时 loss 就先回升了。
# 容差 0.5%：val_loss 本身每轮会自然波动 ±1~3%，小幅下降是噪声不是进步，
#            所以要求必须比历史最低再低 0.5% 以上，才重置「没进步」计数器。
ES_PATIENCE  = 6        # 连续 6 轮没有实质进步就停止
ES_MIN_DELTA = 0.005    # 容差 0.5%
best_loss    = float('inf')   # 历史最低 val_loss
no_improve   = 0              # 已经连续多少轮没进步
stopped_epoch = None          # 实际跑到了第几轮

for epoch in range(epochs):
    print(f"开始第{epoch+1}轮")
    perm = rng.permutation(len(X_train))
    total_loss, correct, total = 0.0, 0, 0

    for start in range(0, len(X_train), batch_size):
        bidx = perm[start:start + batch_size]
        xb   = X_train[bidx]
        yb   = y_train[bidx]
        B    = len(yb)

        # ---------- 在线数据增强（只对训练批次做）----------
        xb = augment_batch(xb)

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
        gap, p3_shape = global_avg_pool_forward(p3)            # (B,128)  ← GAP

        # ---------- 全连接 ----------
        prob, cache = forward_pass(gap, params)

        # ---------- 损失 ----------
        y_onehot = one_hot(yb, len(classes))
        loss = cross_entropy_error(prob, y_onehot)

        # ---------- 全连接反向 ----------
        grads, d_gap = backward_pass(gap, y_onehot, params, cache)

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

        # ---------- 健康检查（第 1 轮第 1 批，确认后可以删） ----------
        if epoch == 0 and start == 0:
            print(f"  [自检] gap 范围 {gap.min():.3f}~{gap.max():.3f}  "
                  f"std={gap.std():.3f}")
            print(f"  [自检] A1 非零比 {(cache['A1'] != 0).mean():.3f}  "
                  f"|d_gap|max {np.abs(d_gap).max():.2e}  "
                  f"|dw1|max {np.abs(dw1).max():.2e}")

        # ---------- 更新（Adam） ----------
        step += 1
        conv1_w      -= adam('conv1_w', dw1);      conv1_b      -= adam('conv1_b', db1)
        conv2_w      -= adam('conv2_w', dw2);      conv2_b      -= adam('conv2_b', db2)
        conv3_w      -= adam('conv3_w', dw3);      conv3_b      -= adam('conv3_b', db3)
        params['W1'] -= adam('W1', grads['W1']);   params['b1'] -= adam('b1', grads['b1'])
        params['W2'] -= adam('W2', grads['W2']);   params['b2'] -= adam('b2', grads['b2'])
        params['g1'] -= adam('g1', grads['g1']);   params['be1'] -= adam('be1', grads['be1'])

        # ---------- 统计 ----------
        total_loss += loss * B
        correct    += (prob.argmax(axis=1) == yb).sum()
        total      += B

    # ---------- 算平均数 ----------
    train_loss = total_loss / total
    train_acc  = correct / total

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
            'params': {k: v.copy() for k, v in params.items()},
        }

    print(f"epoch {epoch + 1:2d}/{epochs}  "
          f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
          f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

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
print(f"最佳 val_acc = {best_acc:.4f}")

# ==================== 恢复最好的权重 ====================
conv1_w = best_state['conv1_w'];  conv1_b = best_state['conv1_b']
conv2_w = best_state['conv2_w'];  conv2_b = best_state['conv2_b']
conv3_w = best_state['conv3_w'];  conv3_b = best_state['conv3_b']
params  = best_state['params']

# ==================== 保存模型 ====================
np.savez(r"D:\Pythoncode\butterfly_model.npz",
         conv1_w=best_state['conv1_w'], conv1_b=best_state['conv1_b'],
         conv2_w=best_state['conv2_w'], conv2_b=best_state['conv2_b'],
         conv3_w=best_state['conv3_w'], conv3_b=best_state['conv3_b'],
         W1=best_state['params']['W1'], b1=best_state['params']['b1'],
         W2=best_state['params']['W2'], b2=best_state['params']['b2'],
         # 批归一化的参数和滑动统计量必须一起存，否则推理时无法复现训练行为
         g1=best_state['params']['g1'],  be1=best_state['params']['be1'],
         rm1=best_state['params']['rm1'], rv1=best_state['params']['rv1'])

print("模型已保存为 butterfly_model.npz")

# ==================== 绘制曲线图 ====================
# ⚠️ 早停后实际轮数可能少于 epochs，横坐标必须用实际跑过的轮数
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

plt.savefig(r"D:\Pythoncode\butterfly\curves.png", dpi=150)
plt.show()