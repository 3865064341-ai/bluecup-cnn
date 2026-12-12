# -*- coding: utf-8 -*-
"""蝴蝶分类 —— 第一代：4 层卷积网络（纯 numpy，笔记本上就能跑）

这是不用任何 GPU 的版本。所有卷积、池化、反向传播、Adam 都是手写的，
没有任何深度学习框架参与。

    运行：  python Bluetraining.py
    快跑：  python Bluetraining.py --demo-per-class 5     每类只用 5 张图（答辩演示用）

服务器上的 GPU 版是同名脚本 Bluetraining_cuda.py，代码结构和这里逐行对应，
只是把 conv / pool / backward / adam 换成了 CUDA kernel。
"""
import os
import gc
import sys
import time
import argparse
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

# ============================================================================
#  一、可调参数（答辩时指这里）
# ============================================================================
_ap = argparse.ArgumentParser()
_ap.add_argument("--size", type=int, default=128,
                 help="输入图片边长，训练时会把图缩放到 SxS")
_ap.add_argument("--epochs", type=int, default=60,
                 help="训练轮数")
_ap.add_argument("--lr", type=float, default=0.001,
                 help="学习率")
_ap.add_argument("--batch", type=int, default=64,
                 help="每批多少张图")
_ap.add_argument("--patience", type=int, default=6,
                 help="连续多少轮 val_loss 没进步就早停（999 = 不早停）")
_ap.add_argument("--demo-per-class", type=int, default=0,
                 help="每类只用 N 张图（0 = 全部）。答辩演示时设成 5，一轮只要几秒")
_ap.add_argument("--train-dir", default=r"D:\Pythoncode\butterfly\train")
_ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
_args = _ap.parse_args()

SIZE      = _args.size
EPOCHS    = _args.epochs
LR        = _args.lr
BATCH     = _args.batch
PATIENCE  = _args.patience
TRAIN_DIR = _args.train_dir
OUT_DIR   = _args.out_dir
os.makedirs(OUT_DIR, exist_ok=True)

os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
MODEL_OUT = os.path.join(OUT_DIR, "models", "conv4_laptop_s%d.npz" % SIZE)
CURVE_OUT = os.path.join(OUT_DIR, "curves_laptop_s%d.png" % SIZE)

# ============================================================================
#  二、卷积与池化（手写）
# ============================================================================
def conv_forward(x, w, b, stride=1, pad=1):
    """卷积前向。x:(N,H,W,C)  w:(KH,KW,C,F)  ->  out:(N,OH,OW,F)

    做法叫 im2col：把每个感受野摊成一行，凑成一个矩阵 cols，
    然后一次矩阵乘法把全部位置一起算完。这是纯 numpy 能快起来的关键。
    """
    N, H, W, C = x.shape
    KH, KW, Cw, F = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x

    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1

    win = sliding_window_view(xp, (KH, KW), axis=(1, 2))
    win = win[:, ::stride, ::stride, :, :, :][:, :OH, :OW]
    cols = np.ascontiguousarray(win.transpose(0, 1, 2, 4, 5, 3))
    cols = cols.reshape(N * OH * OW, KH * KW * C)

    out = cols @ w.reshape(KH * KW * C, F) + b
    return out.reshape(N, OH, OW, F), (xp.shape, cols, w, stride, pad, x.shape)


def conv_backward(dout, cache):
    """卷积反向 -> (dx, dw, db)"""
    xp_shape, cols, w, stride, pad, x_shape = cache
    N, OH, OW, F = dout.shape
    KH, KW, C, _ = w.shape
    dout_mat = dout.reshape(N * OH * OW, F)

    dw = (cols.T @ dout_mat).reshape(KH, KW, C, F)
    db = dout_mat.sum(axis=0)

    # dx：把 cols 的梯度按感受野位置累加回原图（也叫 col2im）
    dcols = (dout_mat @ w.reshape(KH * KW * C, F).T).reshape(N, OH, OW, KH, KW, C)
    dxp = np.zeros(xp_shape, dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            dxp[:, i*stride:i*stride+KH, j*stride:j*stride+KW, :] += dcols[:, i, j]

    dx = dxp[:, pad:pad+x_shape[1], pad:pad+x_shape[2], :] if pad > 0 else dxp
    return dx, dw, db


def maxpool_forward(x, size=2, stride=2):
    """最大池化。返回 (输出, mask)，mask 记住最大值在哪，反向要用"""
    N, H, W, C = x.shape
    OH = (H - size) // stride + 1
    OW = (W - size) // stride + 1
    xr = x.reshape(N, OH, size, OW, size, C)
    out = xr.max(axis=(2, 4))
    mask = (xr == out[:, :, None, :, None, :]).reshape(N, H, W, C)
    return out, (mask, size, stride, x.shape)


def maxpool_backward(dout, cache):
    """最大池化反向：梯度只传回当初最大的那个位置"""
    mask, size, stride, x_shape = cache
    N, OH, OW, C = dout.shape
    H, W = x_shape[1], x_shape[2]
    dx = (mask.reshape(N, OH, size, OW, size, C)
          * dout[:, :, None, :, None, :]).reshape(N, H, W, C)
    return dx.astype(np.float32)


def global_avg_pool_forward(x):
    """全局平均池化：每个通道求平均，把 (N,H,W,C) 压成 (N,C)"""
    return x.mean(axis=(1, 2)), x.shape


def global_avg_pool_backward(dout, x_shape):
    N, H, W, C = x_shape
    scale = 1.0 / (H * W)
    return np.broadcast_to(dout[:, None, None, :] * scale, x_shape).astype(np.float32)


# ============================================================================
#  三、激活、损失、初始化
# ============================================================================
def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(np.float32)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)     # 减最大值，防止 exp 溢出
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(prob, y_onehot):
    return -np.sum(y_onehot * np.log(prob + 1e-7)) / prob.shape[0]


def he_init(shape):
    """He 初始化：标准差 sqrt(2/fan_in)，让每层输出的方差保持稳定"""
    fan_in = shape[0] if len(shape) == 2 else shape[0] * shape[1] * shape[2]
    return (np.random.randn(*shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)


# ============================================================================
#  四、全连接层
# ============================================================================
def fc_forward(x, P):
    """x:(N,128) -> prob:(N,100)"""
    z1 = x @ P['W1'] + P['b1']
    a1 = relu(z1)
    prob = softmax(a1 @ P['W2'] + P['b2'])
    return prob, {'x': x, 'z1': z1, 'a1': a1, 'prob': prob}


def fc_backward(y_onehot, P, cache):
    """-> (梯度字典, 对输入的梯度 d_x)"""
    m = cache['x'].shape[0]
    dz2 = (cache['prob'] - y_onehot) / m
    g = {'W2': cache['a1'].T @ dz2,
         'b2': dz2.sum(axis=0, keepdims=True)}
    da1 = dz2 @ P['W2'].T
    dz1 = da1 * relu_derivative(cache['z1'])
    g['W1'] = cache['x'].T @ dz1
    g['b1'] = dz1.sum(axis=0, keepdims=True)
    return g, dz1 @ P['W1'].T


# ============================================================================
#  五、Adam 优化器
# ============================================================================
step = 0
opt = {}


def adam(name, grad):
    """Adam 更新量。step 必须在使用前加 1，否则偏差修正会用错轮次"""
    o = opt[name]
    o['m'] = 0.9 * o['m'] + 0.1 * grad
    o['v'] = 0.999 * o['v'] + 0.001 * grad * grad
    mh = o['m'] / (1 - 0.9 ** step)
    vh = o['v'] / (1 - 0.999 ** step)
    return LR * mh / (np.sqrt(vh) + 1e-8)


# ============================================================================
#  六、读图与划分
# ============================================================================
classes = sorted(d for d in os.listdir(TRAIN_DIR)
                 if os.path.isdir(os.path.join(TRAIN_DIR, d)))
print(f"类别数: {len(classes)}   图片缩放到 {SIZE}x{SIZE}")

X, y = [], []
t0 = time.time()
for idx, name in enumerate(classes):
    folder = os.path.join(TRAIN_DIR, name)
    files = os.listdir(folder)
    if _args.demo_per_class > 0:
        files = files[:_args.demo_per_class]
    for fn in files:
        with Image.open(os.path.join(folder, fn)) as im:
            X.append(np.asarray(im.convert("RGB").resize((SIZE, SIZE)),
                                dtype=np.float32) / 255.0)
        y.append(idx)

X, y = np.array(X), np.array(y)
print(f"全部数据: {X.shape}   读图耗时 {time.time()-t0:.1f} 秒")

# 从 train 里自己切出 20% 当验证集（test 只在最后用一次）
rng = np.random.RandomState(42)
idx = rng.permutation(len(X))
n_val = max(int(len(X) * 0.2), 1)
X_val, y_val = X[idx[:n_val]], y[idx[:n_val]]
X_train, y_train = X[idx[n_val:]], y[idx[n_val:]]
del X, y
gc.collect()

# 水平翻转扩充训练集（唯一验证过有效的增强：不改变内容，只改朝向）
X_train = np.concatenate([X_train, X_train[:, :, ::-1, :]], axis=0)
y_train = np.concatenate([y_train, y_train], axis=0)
print(f"训练集: {len(y_train)}   验证集: {len(y_val)}")


# ============================================================================
#  七、初始化网络参数
# ============================================================================
W = {
    'c1w': he_init((3, 3, 3, 32)),    'c1b': np.zeros(32, np.float32),
    'c2w': he_init((3, 3, 32, 64)),   'c2b': np.zeros(64, np.float32),
    'c3w': he_init((3, 3, 64, 128)),  'c3b': np.zeros(128, np.float32),
    'c4w': he_init((3, 3, 128, 128)), 'c4b': np.zeros(128, np.float32),
}
FC_IN = 128                                  # GAP 之后每张图就是 128 维
P = {'W1': he_init((FC_IN, 128)), 'b1': np.zeros((1, 128), np.float32),
     'W2': he_init((128, len(classes))), 'b2': np.zeros((1, len(classes)), np.float32)}

for k, v in list(W.items()) + list(P.items()):
    opt[k] = {'m': np.zeros_like(v), 'v': np.zeros_like(v)}

print(f"参数量: {sum(v.size for v in W.values()) + sum(v.size for v in P.values()):,}")


# ============================================================================
#  八、前向与反向（把 4 层卷积 + 全连接串起来）
# ============================================================================
def forward(xb):
    o1, cc1 = conv_forward(xb, W['c1w'], W['c1b'])       # (B,S,S,32)
    p1, k1 = maxpool_forward(relu(o1))
    o2, cc2 = conv_forward(p1, W['c2w'], W['c2b'])       # (B,S/2,S/2,64)
    p2, k2 = maxpool_forward(relu(o2))
    o3, cc3 = conv_forward(p2, W['c3w'], W['c3b'])       # (B,S/4,S/4,128)
    p3, k3 = maxpool_forward(relu(o3))
    o4, cc4 = conv_forward(p3, W['c4w'], W['c4b'])       # (B,S/8,S/8,128)
    p4, k4 = maxpool_forward(relu(o4))

    gap, gs = global_avg_pool_forward(p4)                # (B,128)
    prob, fcc = fc_forward(gap, P)
    return prob, dict(cc1=cc1, k1=k1, o1=o1, cc2=cc2, k2=k2, o2=o2,
                      cc3=cc3, k3=k3, o3=o3, cc4=cc4, k4=k4, o4=o4,
                      gs=gs, fcc=fcc)


def backward(y_onehot, st):
    """反向传播，返回所有参数的梯度"""
    g_fc, d_gap = fc_backward(y_onehot, P, st['fcc'])

    d = global_avg_pool_backward(d_gap, st['gs'])
    d = maxpool_backward(d, st['k4']); d, g_c4w, g_c4b = conv_backward(d * relu_derivative(st['o4']), st['cc4'])
    d = maxpool_backward(d, st['k3']); d, g_c3w, g_c3b = conv_backward(d * relu_derivative(st['o3']), st['cc3'])
    d = maxpool_backward(d, st['k2']); d, g_c2w, g_c2b = conv_backward(d * relu_derivative(st['o2']), st['cc2'])
    d = maxpool_backward(d, st['k1']); _, g_c1w, g_c1b = conv_backward(d * relu_derivative(st['o1']), st['cc1'])

    g_fc.update({'c1w': g_c1w, 'c1b': g_c1b, 'c2w': g_c2w, 'c2b': g_c2b,
                 'c3w': g_c3w, 'c3b': g_c3b, 'c4w': g_c4w, 'c4b': g_c4b})
    return g_fc


def evaluate():
    """在验证集上算准确率和损失（不启用 dropout / 增强，纯推理）"""
    total_loss, ok = 0.0, 0
    for s in range(0, len(X_val), 128):
        xb, yb = X_val[s:s+128], y_val[s:s+128]
        prob, _ = forward(xb)
        total_loss += cross_entropy(prob, np.eye(len(classes), dtype=np.float32)[yb]) * len(yb)
        ok += int((prob.argmax(axis=1) == yb).sum())
    return ok / len(y_val), total_loss / len(y_val)


# ============================================================================
#  九、训练
# ============================================================================
print()
print("=" * 68)
print(f"开始训练：{EPOCHS} 轮  学习率={LR}  批大小={BATCH}  早停耐心={PATIENCE}")
print("=" * 68)

hist = {'tr_loss': [], 'tr_acc': [], 'va_loss': [], 'va_acc': [], 'sec': []}
best_acc, best_state = -1.0, None
best_loss, no_improve = float('inf'), 0
perm_rng = np.random.RandomState(0)
T0 = time.time()

for epoch in range(EPOCHS):
    te = time.time()
    perm = perm_rng.permutation(len(y_train))
    tot_loss, ok, total = 0.0, 0, 0

    for s in range(0, len(y_train), BATCH):
        bidx = perm[s:s+BATCH]
        xb, yb = X_train[bidx], y_train[bidx]
        B = len(yb)

        prob, st = forward(xb)
        y_onehot = np.eye(len(classes), dtype=np.float32)[yb]
        loss = cross_entropy(prob, y_onehot)
        grads = backward(y_onehot, st)

        step += 1
        for k in W:
            W[k] -= adam(k, grads[k])
        for k in P:
            P[k] -= adam(k, grads[k])

        tot_loss += loss * B
        ok += int((prob.argmax(axis=1) == yb).sum())
        total += B

    tr_loss, tr_acc = tot_loss / total, ok / total
    va_acc, va_loss = evaluate()

    if va_acc > best_acc:
        best_acc = va_acc
        best_state = ({k: v.copy() for k, v in W.items()},
                      {k: v.copy() for k, v in P.items()})

    sec = time.time() - te
    for k, v in [('tr_loss', tr_loss), ('tr_acc', tr_acc),
                 ('va_loss', va_loss), ('va_acc', va_acc), ('sec', sec)]:
        hist[k].append(v)

    print(f"epoch {epoch+1:3d}/{EPOCHS}  train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
          f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}  耗时={sec:.1f}s")

    # 早停：val_loss 连续 PATIENCE 轮没有实质下降就停
    if va_loss < best_loss * 0.995:
        best_loss, no_improve = va_loss, 0
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\n>>> 早停：连续 {PATIENCE} 轮 val_loss 没有实质下降")
            break

elapsed = time.time() - T0
n_ep = len(hist['sec'])
print()
print(f"训练总耗时 {elapsed:.1f} 秒（{n_ep} 轮，平均 {elapsed/n_ep:.1f} 秒/轮）")
print(f"最佳 val_acc = {best_acc:.4f}")


# ============================================================================
#  十、保存模型 + 画曲线
# ============================================================================
if best_state is not None:
    W, P = best_state
    np.savez(MODEL_OUT,
             conv1_w=W['c1w'], conv1_b=W['c1b'],
             conv2_w=W['c2w'], conv2_b=W['c2b'],
             conv3_w=W['c3w'], conv3_b=W['c3b'],
             conv4_w=W['c4w'], conv4_b=W['c4b'],
             W1=P['W1'], b1=P['b1'], W2=P['W2'], b2=P['b2'],
             n_conv=np.array(4))
    print(f"模型已保存: {MODEL_OUT}")

n = len(hist['tr_loss'])
xs = range(1, n + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(xs, hist['tr_loss'], label='train')
ax[0].plot(xs, hist['va_loss'], label='val')
ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].set_title('Loss')
ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(xs, hist['tr_acc'], label='train')
ax[1].plot(xs, hist['va_acc'], label='val')
ax[1].set_xlabel('epoch'); ax[1].set_ylabel('accuracy'); ax[1].set_title('Accuracy')
ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig(CURVE_OUT, dpi=140)
print(f"曲线已保存: {CURVE_OUT}")
