# -*- coding: utf-8 -*-
"""ResNet-14（CIFAR 风格）的纯 numpy 参考实现

用途：
  ① 作为 GPU 版的「标准答案」，逐层对拍
  ② 用有限差分验证反向传播的梯度对不对

结构（13 个卷积 + 1 个全连接 = 14 层）：

    输入 128×128×3
      │
    stem   conv 3×3, 3→16, stride 2        → 64×64×16
      │
    stage1 2 个残差块（16→16，stride 1）     → 64×64×16
      │
    stage2 2 个残差块（16→32，stride 2）     → 32×32×32
      │
    stage3 2 个残差块（32→64，stride 2）     → 16×16×64
      │
    GAP                                     → 64
      │
    FC 64→100

每个残差块（BasicBlock）：
    x ──conv3×3─BN─ReLU──conv3×3─BN──(+)──╮
    │                                    │→ ReLU
    └──────── shortcut ─────────────────┘
    shortcut 在通道数变化时用 1×1 卷积 + BN 对齐

⚠️ BN 的关键点（之前踩过坑）：
   训练时用当前 batch 的均值/方差，同时把统计量混进滑动平均；
   推理时必须改用滑动平均，否则训练/推理结果对不上，而且**不报错**。
"""
# 让输出在任何控制台都不崩（cmd.exe 是 GBK，遇到 ✓ ✅ 这类字符会抛
# UnicodeEncodeError 直接中断程序）。errors="replace" 表示编码不了的字符显示成 ?。
import sys as _sys
try:
    _sys.stdout.reconfigure(errors="replace")
    _sys.stderr.reconfigure(errors="replace")
except Exception:
    pass
import numpy as np

F32 = np.float32
EPS = 1e-5
MOMENTUM = 0.1

# ============================================================================
#  基础算子
# ============================================================================
def _im2col_forward(xp, KH, KW, stride, OH, OW):
    """xp: 补零后的 (N,Hp,Wp,C) -> cols (N*OH*OW, KH*KW*C)"""
    N, Hp, Wp, C = xp.shape
    win = np.lib.stride_tricks.sliding_window_view(xp, (KH, KW), axis=(1, 2))
    win = win[:, ::stride, ::stride, :, :, :][:, :OH, :OW]
    cols = np.ascontiguousarray(win.transpose(0, 1, 2, 4, 5, 3))
    return cols.reshape(N * OH * OW, KH * KW * C)


def conv_forward(x, w, b, stride=1, pad=0):
    N, H, W, C = x.shape
    KH, KW, Cw, F = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    cols = _im2col_forward(xp, KH, KW, stride, OH, OW)
    wmat = w.reshape(KH * KW * C, F)
    out = (cols @ wmat + b).reshape(N, OH, OW, F)
    return out, (cols, w, stride, pad, x.shape, OH, OW, F)


def conv_backward(dout, cache):
    cols, w, stride, pad, x_shape, OH, OW, F = cache
    N, H, W, C = x_shape
    KH, KW, Cw, _ = w.shape
    K1 = KH * KW * C
    dout_mat = dout.reshape(N * OH * OW, F)
    wmat = w.reshape(K1, F)

    dw = (cols.T @ dout_mat).reshape(KH, KW, C, F)
    db = dout_mat.sum(axis=0)
    dcols = (dout_mat @ wmat.T).reshape(N, OH, OW, KH, KW, C)

    dxp = np.zeros((N, H + 2 * pad, W + 2 * pad, C), dtype=F32)
    for i in range(OH):
        for j in range(OW):
            dxp[:, i * stride:i * stride + KH, j * stride:j * stride + KW, :] += dcols[:, i, j]
    dx = dxp[:, pad:pad + H, pad:pad + W, :] if pad > 0 else dxp
    return dx, dw, db


def relu(z):
    return np.maximum(0, z)


def bn_forward(x, gamma, beta, run_mean, run_var, training):
    """x: (N,H,W,C) 或 (N,C)。按**通道**归一化。
    训练：用当前 batch 的均值方差，并更新滑动平均
    推理：用滑动平均"""
    axes = tuple(range(x.ndim - 1))            # 除最后一维（通道）以外的全部轴
    shape = (1,) * (x.ndim - 1) + (x.shape[-1],)
    if training:
        mu = x.mean(axis=axes, keepdims=True)
        var = x.var(axis=axes, keepdims=True)
        run_mean[...] = (1 - MOMENTUM) * run_mean + MOMENTUM * mu.reshape(-1)
        run_var[...] = (1 - MOMENTUM) * run_var + MOMENTUM * var.reshape(-1)
        inv = 1.0 / np.sqrt(var + EPS)
        xhat = (x - mu) * inv
        cache = (xhat, inv, gamma, axes, shape)
    else:
        mu = run_mean.reshape(shape)
        var = run_var.reshape(shape)
        xhat = (x - mu) / np.sqrt(var + EPS)
        cache = None
    return gamma.reshape(shape) * xhat + beta.reshape(shape), cache


def bn_backward(dy, cache):
    xhat, inv, gamma, axes, shape = cache
    m = 1
    for a in axes:
        m *= xhat.shape[a]
    g = gamma.reshape(shape)
    dgamma = (dy * xhat).sum(axis=axes)
    dbeta = dy.sum(axis=axes)
    dxhat = dy * g
    dx = inv / m * (m * dxhat
                    - dxhat.sum(axis=axes, keepdims=True)
                    - xhat * (dxhat * xhat).sum(axis=axes, keepdims=True))
    return dx, dgamma, dbeta


def global_avg_pool(x):
    return x.mean(axis=(1, 2))


# ============================================================================
#  参数初始化
# ============================================================================
_ZERO_CACHE = {}


def _zeros(n):
    """零偏置（每个通道数缓存一份，避免每层都新建）"""
    d = _ZERO_CACHE.get(n)
    if d is None:
        d = np.zeros(n, F32)
        _ZERO_CACHE[n] = d
    return d


def layer_plan(base):
    """返回 [(块名, 输入通道, 输出通道, stride, 是否需要 shortcut), ...]
    stride 由网络结构决定，不能存在权重文件里 —— GPU 版就没存，两边要一致。"""
    plan = []
    cin = base
    for si in range(3):
        cout = base * (2 ** si)
        stride = 1 if si == 0 else 2
        for bi in range(2):
            ci = cin if bi == 0 else cout
            st = stride if bi == 0 else 1
            need_s = (bi == 0) and (ci != cout or st != 1)
            plan.append((f's{si+1}b{bi+1}', ci, cout, st, need_s))
        cin = cout
    return plan


def he_conv(shape):
    KH, KW, C, F = shape
    return (np.random.randn(*shape) * np.sqrt(2.0 / (KH * KW * C))).astype(F32)


def he_fc(shape):
    return (np.random.randn(*shape) * np.sqrt(2.0 / shape[0])).astype(F32)


def init_params(n_class=100, base=16):
    """返回参数字典。动量统计量也放进去，一起存 npz。"""
    P = {}
    P['stem_w'] = he_conv((3, 3, 3, base))
    P['stem_g'] = np.ones(base, F32)
    P['stem_be'] = np.zeros(base, F32)
    P['stem_rm'] = np.zeros(base, F32)
    P['stem_rv'] = np.ones(base, F32)

    cin = base
    for si in range(3):
        cout = base * (2 ** si)
        stride = 1 if si == 0 else 2
        for bi in range(2):
            p = f's{si+1}b{bi+1}'
            ci = cin if bi == 0 else cout
            st = stride if bi == 0 else 1
            P[p + '_w1'] = he_conv((3, 3, ci, cout))
            P[p + '_g1'] = np.ones(cout, F32)
            P[p + '_be1'] = np.zeros(cout, F32)
            P[p + '_rm1'] = np.zeros(cout, F32)
            P[p + '_rv1'] = np.ones(cout, F32)
            P[p + '_w2'] = he_conv((3, 3, cout, cout))
            P[p + '_g2'] = np.ones(cout, F32)
            P[p + '_be2'] = np.zeros(cout, F32)
            P[p + '_rm2'] = np.zeros(cout, F32)
            P[p + '_rv2'] = np.ones(cout, F32)
            if bi == 0 and (ci != cout or st != 1):
                # shortcut 的 1×1 卷积（只做通道/分辨率对齐，不加 BN 更简单也更稳）
                P[p + '_ws'] = he_conv((1, 1, ci, cout))
                nn = ci // st if False else None
        cin = cout

    # ⚠️ 故意不设卷积偏置：BN 会减掉均值，使得前面那层的偏置梯度恒为 0，
    #    留着只是死参数（有限差分验证时会被误判成「梯度错误」）。
    P['fc_w'] = he_fc((base * 4, n_class))
    P['fc_b'] = np.zeros((1, n_class), F32)
    return P


# ============================================================================
#  残差块
# ============================================================================
def block_forward(x, P, p, training, st=1):
    """x: (N,H,W,C) -> y（已加残差）与 cache。st 是第一个卷积的 stride"""
    c1, cache1 = conv_forward(x, P[p + '_w1'], _zeros(P[p + '_w1'].shape[-1]), st, 1)
    n1, bnc1 = bn_forward(c1, P[p + '_g1'], P[p + '_be1'],
                          P[p + '_rm1'], P[p + '_rv1'], training)
    r1 = relu(n1)

    c2, cache2 = conv_forward(r1, P[p + '_w2'], _zeros(P[p + '_w2'].shape[-1]), 1, 1)
    n2, bnc2 = bn_forward(c2, P[p + '_g2'], P[p + '_be2'],
                          P[p + '_rm2'], P[p + '_rv2'], training)

    # shortcut
    has_s = (p + '_ws') in P
    if has_s:
        sc, scache = conv_forward(x, P[p + '_ws'], _zeros(P[p + '_ws'].shape[-1]), st, 0)
    else:
        sc, scache = x, None

    y = n2 + sc
    cache = dict(cache1=cache1, bnc1=bnc1, r1=r1, cache2=cache2, bnc2=bnc2,
                 scache=scache, x=x, y=y, st=st)
    return y, cache


def block_backward(dy, P, p, cache):
    grads = {}
    d2 = dy
    # ---- 第二个 conv/BN ----
    dc2, grads[p + '_g2'], grads[p + '_be2'] = bn_backward(d2, cache['bnc2'])
    dr1, grads[p + '_w2'], _ = conv_backward(dc2, cache['cache2'])
    # ---- ReLU ----
    dr1 = dr1 * (cache['r1'] > 0)
    # ---- 第一个 conv/BN ----
    dc1, grads[p + '_g1'], grads[p + '_be1'] = bn_backward(dr1, cache['bnc1'])
    dx, grads[p + '_w1'], _ = conv_backward(dc1, cache['cache1'])
    # ---- shortcut ----
    if cache['scache'] is not None:
        ds, grads[p + '_ws'], _ = conv_backward(dy, cache['scache'])
        dx = dx + ds
    else:
        dx = dx + dy
    return dx, grads


# ============================================================================
#  整体前向 / 反向
# ============================================================================
def resnet_forward(x, P, training):
    """x: (N,H,W,3) float32 [0,1] -> (logits (N,n_class), cache)"""
    c, cstem = conv_forward(x, P['stem_w'], _zeros(P['stem_w'].shape[-1]), 2, 1)
    n, bnc = bn_forward(c, P['stem_g'], P['stem_be'],
                        P['stem_rm'], P['stem_rv'], training)
    h = relu(n)

    base = P['stem_w'].shape[-1]
    caches = [('stem', dict(cache=cstem, bnc=bnc, out=h))]
    for name, ci, co, st, need_s in layer_plan(base):
        h, bc = block_forward(h, P, name, training, st)
        h = relu(h)
        bc['pre'] = h
        caches.append((name, bc))

    gap = global_avg_pool(h)
    logits = gap @ P['fc_w'] + P['fc_b']
    return logits, (caches, gap, h.shape)


def resnet_backward(dlogits, P, cache):
    grads = {}
    caches, gap, h_shape = cache

    grads['fc_w'] = gap.T @ dlogits
    grads['fc_b'] = dlogits.sum(axis=0, keepdims=True)
    dgap = dlogits @ P['fc_w'].T

    N, H, W, C = h_shape
    dh = np.broadcast_to(dgap[:, None, None, :] / (H * W), h_shape).astype(F32)

    # 逐块反传（倒序）
    for p, bc in reversed(caches[1:]):
        dh = dh * (bc['pre'] > 0)          # ReLU 反向
        dh, g = block_backward(dh, P, p, bc)
        grads.update(g)

    # stem：⚠️ 这里必须先过 ReLU 的反向！前向是 conv -> BN -> ReLU，
    # 所以 dh 是对 relu(BN(conv(x))) 的梯度，要乘上 (relu输出 > 0) 才回到 BN 的输出。
    st_c = caches[0][1]
    dh = dh * (st_c['out'] > 0)
    dn, grads['stem_g'], grads['stem_be'] = bn_backward(dh, st_c['bnc'])
    _, grads['stem_w'], _ = conv_backward(dn, st_c['cache'])
    return grads


# ============================================================================
#  有限差分梯度检查
# ============================================================================
def grad_check(seed=0, N=2, H=16, n_class=5, base=4, verbose=True):
    """用有限差分验证反向传播。CPU、随机小数据，几秒出结果。"""
    np.random.seed(seed)
    P = init_params(n_class=n_class, base=base)
    x = np.random.rand(N, H, H, 3).astype(F32)
    y = np.random.randint(0, n_class, N)
    Y = np.eye(n_class, dtype=F32)[y]

    def loss_of(P_):
        logits, _ = resnet_forward(x, P_, training=True)
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        prob = e / e.sum(axis=1, keepdims=True)
        return float(-np.sum(Y * np.log(prob + 1e-7)) / N)

    # 解析梯度（需要先把 BN 的滑动统计量重置成同样状态，避免两次调用互相污染）
    logits, cache = resnet_forward(x, P, training=True)
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    prob = e / e.sum(axis=1, keepdims=True)
    dlogits = (prob - Y) / N
    # 注意：上面的前向已经把 run_mean/run_var 改了，但反向只用 cache，没问题
    grads = resnet_backward(dlogits, P, cache)

    if verbose:
        print("  参数个数:", len([k for k in P if k.endswith(('_w1', '_w2', '_ws', '_w', 'fc_w'))]))
        print(f"{'参数':14s}{'解析方向导':>14s}{'数值方向导':>14s}{'相对误差':>14s}")
        print("-" * 60)

    # 方向导数检验（比逐元素比对可靠得多）
    #
    # 逐元素比对的坑：某个元素梯度接近 0 时相对误差的分母趋零，误差会爆成 0.9。
    # 换成本方法：
    #   解析方向导数 = sum(g * v)
    #   数值方向导数 = [L(θ + h·v) − L(θ − h·v)] / (2h)
    # v 是归一化随机方向，两个量都是标量且量级相当。
    #
    # 还有个坑：float32 下损失本身有 ~2e-7 的舍入误差，除以 2h=2e-3 后
    # 数值导数的噪声约 1e-4。所以当某个张量的方向导数只有 1e-3 量级时，
    # 相对误差天然就有 10%。判据要按「全体梯度中最大的量级」归一化，而不是各自为政。
    rng = np.random.RandomState(123)
    h = 1e-3
    rows = []
    for name in grads:
        g = grads[name]
        arr = P[name]
        v = rng.randn(*arr.shape).astype(F32)
        v /= max(np.linalg.norm(v), 1e-12)

        ana = float(np.sum(g * v))
        arr += h * v
        lp = loss_of(P)
        arr -= 2 * h * v
        lm = loss_of(P)
        arr += h * v
        num = (lp - lm) / (2 * h)
        rows.append((name, ana, num))

    scale = max(max(abs(a) for _, a, _ in rows), 1e-8) * 0.01   # 全体量级的 1%
    worst = 0.0
    for name, ana, num in rows:
        rel = abs(num - ana) / max(abs(num), abs(ana), scale)
        worst = max(worst, rel)
        if verbose:
            print(f"{name:14s}{ana:14.4e}{num:14.4e}{rel:14.3e}")

    if verbose:
        print("-" * 60)
        print(f"  归一化尺度 = {scale:.2e}（全体最大方向导数的 1%）")
        print(f"  最差相对误差 = {worst:.3e}   "
              f"{'[通过]' if worst < 5e-2 else '[失败]'}")
    return worst


if __name__ == "__main__":
    print("=" * 60)
    print("ResNet-14 有限差分梯度检查")
    print("=" * 60)
    w = grad_check()
    raise SystemExit(0 if w < 5e-2 else 1)
