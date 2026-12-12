# -*- coding: utf-8 -*-
"""蝴蝶分类 —— 第一代：4 层卷积网络（CUDA 加速版，跑在服务器上）

和 Bluetraining_cuda_cpu 版（Bluetraining.py）是同一个网络、同一套训练流程，
唯一的区别是：所有耗时的大运算都改成了调用自己写的 CUDA kernel。

    ============================================================
    numpy 版（笔记本）                    CUDA 版（服务器）
    ============================================================
    conv_forward(x, w, b)             →  ca.conv_forward(x, w, b)
    conv_backward(dout, cache)        →  ca.conv_backward(dout, cache)
    relu(o)                           →  ca.relu_(o)            就地做
    relu_derivative(o)                →  ca.relu_backward_(d, o) 就地做
    maxpool_forward(x)                →  ca.maxpool_forward(x)
    maxpool_backward(dout, cache)     →  ca.maxpool_backward(dout, cache)
    global_avg_pool_forward(x)        →  ca.gap_forward(x)
    global_avg_pool_backward(...)     →  ca.gap_backward(...)
    x @ W                             →  ca.matmul(x, W, shape, "nn")
    softmax(z)                        →  ca.softmax_(z)          就地做
    Adam（手写 8 行）                  →  ca.adam_(...)
    ============================================================

那些 kernel 在 cuda/cnn_kernels.cu 里，一共 20 个，全部手写，
没有用 cuDNN，也没有用 cupy / numba 之类的封装库。

    编译：  nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 \\
                 -o libcnn.so cnn_kernels.cu -L/usr/local/cuda/lib64 -lcublas
    运行：  python Bluetraining_cuda.py
    快跑：  python Bluetraining_cuda.py --demo-per-class 5
"""
import os
import gc
import sys
import time
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cuda_accel as ca

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

# ============================================================================
#  一、可调参数（和 CPU 版完全一致）
# ============================================================================
_ap = argparse.ArgumentParser()
_ap.add_argument("--size", type=int, default=128)
_ap.add_argument("--epochs", type=int, default=60)
_ap.add_argument("--lr", type=float, default=0.001)
_ap.add_argument("--batch", type=int, default=64)
_ap.add_argument("--patience", type=int, default=6)
_ap.add_argument("--demo-per-class", type=int, default=0,
                 help="每类只用 N 张图（0 = 全部）。答辩演示时设成 5")
_ap.add_argument("--train-dir", default="/root/butterfly/train")
_ap.add_argument("--out-dir", default="/root/out")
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
MODEL_OUT = os.path.join(OUT_DIR, "models", "conv4_cuda_s%d.npz" % SIZE)
CURVE_OUT = os.path.join(OUT_DIR, "curves_cuda_s%d.png" % SIZE)

ca.init()


# ============================================================================
#  二、初始化网络参数（He 初始化，算完直接搬进显存）
# ============================================================================
def he_init(shape):
    """标准差 sqrt(2/fan_in)"""
    fan_in = shape[0] if len(shape) == 2 else shape[0] * shape[1] * shape[2]
    return (np.random.randn(*shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)


def h2d(arr):
    return ca.to_dev(arr)


def zeros(n):
    return h2d(np.zeros(n, np.float32))


# ============================================================================
#  三、前向与反向（和 CPU 版逐个算子对应）
# ============================================================================
def forward(d_xb, P):
    """返回 (主机上的概率, 反向要用的缓存)"""
    B = d_xb.shape[0]

    # ---- 4 个卷积块：卷积 → ReLU → 池化 ----
    # CPU 版是 o1, c1 = conv_forward(...); p1, k1 = maxpool_forward(relu(o1))
    # GPU 版把 ReLU 就地做在 o1 上，省一次显存分配
    o1, c1 = ca.conv_forward(d_xb, P['c1w'], P['c1b'], 1, 1)
    ca.relu_(o1)
    p1, k1 = ca.maxpool_forward(o1, 2, 2)

    o2, c2 = ca.conv_forward(p1, P['c2w'], P['c2b'], 1, 1)
    ca.relu_(o2)
    p2, k2 = ca.maxpool_forward(o2, 2, 2)

    o3, c3 = ca.conv_forward(p2, P['c3w'], P['c3b'], 1, 1)
    ca.relu_(o3)
    p3, k3 = ca.maxpool_forward(o3, 2, 2)

    o4, c4 = ca.conv_forward(p3, P['c4w'], P['c4b'], 1, 1)
    ca.relu_(o4)
    p4, k4 = ca.maxpool_forward(o4, 2, 2)

    # ---- 全局平均池化：(B,H,W,128) → (B,128) ----
    d_gap, gs = ca.gap_forward(p4)

    # ---- 全连接：(B,128) → (B,128) → (B,100) ----
    # CPU 版是 z1 = gap @ W1 + b1；GPU 版 matmul 之后再单独加偏置
    d_z1 = ca.matmul(d_gap, P['W1'], (B, 128), "nn")
    ca.add_bias_(d_z1, P['b1'], rows=B, cols=128)
    ca.relu_(d_z1)

    d_z2 = ca.matmul(d_z1, P['W2'], (B, N_CLASS), "nn")
    ca.add_bias_(d_z2, P['b2'], rows=B, cols=N_CLASS)

    d_prob = ca.softmax_(d_z2)
    ca.sync()

    # 只有这一步要把结果搬回主机：算损失和准确率需要它
    prob = ca.to_host(d_prob, (B, N_CLASS))
    return prob, dict(c1=c1, k1=k1, o1=o1, c2=c2, k2=k2, o2=o2,
                      c3=c3, k3=k3, o3=o3, c4=c4, k4=k4, o4=o4,
                      gs=gs, d_gap=d_gap, d_z1=d_z1, d_prob=d_prob, B=B)


def backward(y_onehot, st, P):
    """全部在显存里反向，返回梯度字典（显存）"""
    B = st['B']

    # ---- 全连接反向 ----
    # CPU 版 dz2 = (prob - onehot)/B；这里直接在显存上做标量减法
    d_yh = ca.to_dev(y_onehot)
    d_dz2 = st['d_prob']
    ca.sub_scale_(d_dz2, d_yh, 1.0 / B)

    g_W2 = ca.matmul(st['d_z1'], d_dz2, (128, N_CLASS), "tn")
    g_b2 = ca.colsum(d_dz2)
    d_da1 = ca.matmul(d_dz2, P['W2'], (B, 128), "nt")

    ca.relu_backward_(d_da1, st['d_z1'])
    g_W1 = ca.matmul(st['d_gap'], d_da1, (128, 128), "tn")
    g_b1 = ca.colsum(d_da1)
    d_dgap = ca.matmul(d_da1, P['W1'], (B, 128), "nt")

    # ---- 卷积栈反向：GAP⁻¹ → pool⁻¹ → relu' → conv⁻¹ ----
    d = ca.gap_backward(d_dgap, st['gs'])

    d = ca.maxpool_backward(d, st['k4'])
    ca.relu_backward_(d, st['o4'])
    d, g_c4w, g_c4b = ca.conv_backward(d, st['c4'])

    d = ca.maxpool_backward(d, st['k3'])
    ca.relu_backward_(d, st['o3'])
    d, g_c3w, g_c3b = ca.conv_backward(d, st['c3'])

    d = ca.maxpool_backward(d, st['k2'])
    ca.relu_backward_(d, st['o2'])
    d, g_c2w, g_c2b = ca.conv_backward(d, st['c2'])

    d = ca.maxpool_backward(d, st['k1'])
    ca.relu_backward_(d, st['o1'])
    _, g_c1w, g_c1b = ca.conv_backward(d, st['c1'])

    ca.sync()
    return {'c1w': g_c1w, 'c1b': g_c1b, 'c2w': g_c2w, 'c2b': g_c2b,
            'c3w': g_c3w, 'c3b': g_c3b, 'c4w': g_c4w, 'c4b': g_c4b,
            'W1': g_W1, 'b1': g_b1, 'W2': g_W2, 'b2': g_b2}


# ============================================================================
#  四、读图与划分（和 CPU 版逐行相同）
# ============================================================================
classes = sorted(d for d in os.listdir(TRAIN_DIR)
                 if os.path.isdir(os.path.join(TRAIN_DIR, d)))
N_CLASS = len(classes)
print(f"类别数: {N_CLASS}   图片缩放到 {SIZE}x{SIZE}")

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

rng = np.random.RandomState(42)
idx = rng.permutation(len(X))
n_val = max(int(len(X) * 0.2), 1)
X_val, y_val = X[idx[:n_val]], y[idx[:n_val]]
X_train, y_train = X[idx[n_val:]], y[idx[n_val:]]
del X, y
gc.collect()

X_train = np.concatenate([X_train, X_train[:, :, ::-1, :]], axis=0)
y_train = np.concatenate([y_train, y_train], axis=0)
print(f"训练集: {len(y_train)}   验证集: {len(y_val)}")


# ============================================================================
#  五、参数放进显存 + Adam 状态
# ============================================================================
W_host = {
    'c1w': he_init((3, 3, 3, 32)),    'c1b': np.zeros(32, np.float32),
    'c2w': he_init((3, 3, 32, 64)),   'c2b': np.zeros(64, np.float32),
    'c3w': he_init((3, 3, 64, 128)),  'c3b': np.zeros(128, np.float32),
    'c4w': he_init((3, 3, 128, 128)), 'c4b': np.zeros(128, np.float32),
}
P_host = {'W1': he_init((128, 128)), 'b1': np.zeros((1, 128), np.float32),
          'W2': he_init((128, N_CLASS)), 'b2': np.zeros((1, N_CLASS), np.float32)}

P = {k: h2d(v) for k, v in list(W_host.items()) + list(P_host.items())}
opt_m = {k: ca.zeros_dev(v.shape) for k, v in P.items()}
opt_v = {k: ca.zeros_dev(v.shape) for k, v in P.items()}
print(f"参数量: {sum(v.size for v in P_host.values()) + sum(v.size for v in W_host.values()):,}")
print(f"显存池: {ca.stats()}")

step = 0


def adam_step(grads):
    """一次 Adam 更新（CPU 版那 8 行，这里是 1 个 kernel 调用）"""
    global step
    step += 1
    bc1 = 1.0 - 0.9 ** step
    bc2 = 1.0 - 0.999 ** step
    for k, g in grads.items():
        ca.adam_(P[k], g, opt_m[k], opt_v[k], LR, bc1, bc2, 0.0)


def cross_entropy(prob, y_onehot):
    return -np.sum(y_onehot * np.log(prob + 1e-7)) / prob.shape[0]


def evaluate():
    """验证集评估（只前向，不需要反向）"""
    total_loss, ok = 0.0, 0
    for s in range(0, len(X_val), 128):
        xb, yb = X_val[s:s+128], y_val[s:s+128]
        prob, _ = forward(ca.to_dev(xb), P)
        total_loss += cross_entropy(prob, np.eye(N_CLASS, dtype=np.float32)[yb]) * len(yb)
        ok += int((prob.argmax(axis=1) == yb).sum())
    return ok / len(y_val), total_loss / len(y_val)


# ============================================================================
#  六、训练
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

        d_xb = ca.to_dev(xb)
        prob, st = forward(d_xb, P)
        y_onehot = np.eye(N_CLASS, dtype=np.float32)[yb]
        loss = cross_entropy(prob, y_onehot)

        grads = backward(y_onehot, st, P)
        adam_step(grads)

        tot_loss += loss * B
        ok += int((prob.argmax(axis=1) == yb).sum())
        total += B

    tr_loss, tr_acc = tot_loss / total, ok / total
    va_acc, va_loss = evaluate()

    if va_acc > best_acc:
        best_acc = va_acc
        best_state = {k: ca.to_host(v) for k, v in P.items()}

    sec = time.time() - te
    for k, v in [('tr_loss', tr_loss), ('tr_acc', tr_acc),
                 ('va_loss', va_loss), ('va_acc', va_acc), ('sec', sec)]:
        hist[k].append(v)

    print(f"epoch {epoch+1:3d}/{EPOCHS}  train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
          f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}  耗时={sec:.1f}s")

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
#  七、保存模型 + 画曲线（npz 的键名和 CPU 版一致，评测脚本都能读）
# ============================================================================
if best_state is not None:
    np.savez(MODEL_OUT,
             conv1_w=best_state['c1w'], conv1_b=best_state['c1b'],
             conv2_w=best_state['c2w'], conv2_b=best_state['c2b'],
             conv3_w=best_state['c3w'], conv3_b=best_state['c3b'],
             conv4_w=best_state['c4w'], conv4_b=best_state['c4b'],
             W1=best_state['W1'], b1=best_state['b1'],
             W2=best_state['W2'], b2=best_state['b2'],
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
