# -*- coding: utf-8 -*-
"""CUDA 加速后端 —— 用 ctypes 调用自编译的 libcnn.so

设计：
  · 只接管「卷积栈」（conv → relu → maxpool → GAP），这部分占 95% 的计算量
  · 全连接层 / softmax / 损失 留在 numpy（只占 5%，搬来搬去反而慢）
  · 所有中间结果留在显存，一个 batch 只上传输入、下载梯度末梢
  · 不依赖 PyCUDA / CuPy / 任何第三方包，只有 Python 标准库 ctypes

用法：
    import cuda_accel as ca
    ca.init()
    d_x   = ca.to_dev(xb)                       # numpy -> 显存
    d_o1, c1 = ca.conv_forward(d_x, d_w1, d_b1, 1, 1)
    ca.relu_(d_o1)                               # 就地
    d_p1, m1 = ca.maxpool_forward(d_o1, 2, 2)
    ...
    ca.free_all()
"""
import os
import ctypes
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_CANDIDATES = [
    os.path.join(_HERE, "libcnn.so"),
    os.path.join(_HERE, "cuda", "libcnn.so"),
    "/root/libcnn.so",
]

_lib = None
_ready = False

F32 = np.float32


# ============================================================================
#  加载动态库 + 声明函数签名
# ============================================================================
def _load():
    global _lib
    if _lib is not None:
        return _lib
    path = None
    for p in _LIB_CANDIDATES:
        if os.path.exists(p):
            path = p
            break
    if path is None:
        raise RuntimeError(
            "找不到 libcnn.so。请先编译：\n"
            "  nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 "
            "-o libcnn.so cnn_kernels.cu -lcublas")
    L = ctypes.CDLL(path)

    P = ctypes.c_void_p
    I = ctypes.c_int
    Lg = ctypes.c_long
    F = ctypes.c_float

    L.cnn_last_error.restype = ctypes.c_char_p
    L.cnn_last_error.argtypes = []
    L.cnn_clear_error.argtypes = []
    L.cnn_init.restype = I
    L.cnn_init.argtypes = []
    L.cnn_shutdown.argtypes = []
    L.cnn_alloc.restype = P
    L.cnn_alloc.argtypes = [Lg]
    L.cnn_free.restype = I
    L.cnn_free.argtypes = [P]
    L.cnn_h2d.restype = I
    L.cnn_h2d.argtypes = [P, P, Lg]
    L.cnn_d2h.restype = I
    L.cnn_d2h.argtypes = [P, P, Lg]
    L.cnn_memset0.restype = I
    L.cnn_memset0.argtypes = [P, Lg]
    L.cnn_sync.restype = I
    L.cnn_sync.argtypes = []

    L.launch_im2col.restype = I
    L.launch_im2col.argtypes = [P, P] + [I] * 10
    L.launch_col2im.restype = I
    L.launch_col2im.argtypes = [P, P] + [I] * 10
    L.launch_add_bias.restype = I
    L.launch_add_bias.argtypes = [P, P, I, Lg]
    L.launch_relu_fwd.restype = I
    L.launch_relu_fwd.argtypes = [P, Lg]
    L.launch_relu_bwd.restype = I
    L.launch_relu_bwd.argtypes = [P, P, Lg]
    L.launch_maxpool_fwd.restype = I
    L.launch_maxpool_fwd.argtypes = [P, P, P] + [I] * 6
    L.launch_maxpool_bwd.restype = I
    L.launch_maxpool_bwd.argtypes = [P, P, P] + [I] * 5
    L.launch_gap_fwd.restype = I
    L.launch_gap_fwd.argtypes = [P, P] + [I] * 4
    L.launch_gap_bwd.restype = I
    L.launch_gap_bwd.argtypes = [P, P] + [I] * 4

    L.gemm_nn.restype = I
    L.gemm_nn.argtypes = [P, P, P, I, I, I]
    L.gemm_tn.restype = I
    L.gemm_tn.argtypes = [P, P, P, I, I, I]
    L.gemm_nt.restype = I
    L.gemm_nt.argtypes = [P, P, P, I, I, I]

    # ---- 全流程上 GPU 的新算子 ----
    L.launch_softmax.restype = I
    L.launch_softmax.argtypes = [P, I, I]
    L.launch_sub_scale.restype = I
    L.launch_sub_scale.argtypes = [P, P, F, Lg]
    L.launch_image_mean.restype = I
    L.launch_image_mean.argtypes = [P, P, I, Lg]
    # 10 个指针 + 5 个 int（N,H,W,C,s）
    L.launch_augment.restype = I
    L.launch_augment.argtypes = [P, P, P, P, P, P, P, P, P, P, I, I, I, I, I]
    L.launch_adam.restype = I
    L.launch_adam.argtypes = [P, P, P, P, F, F, F, F, Lg]
    L.launch_colsum.restype = I
    L.launch_colsum.argtypes = [P, P, I, I]

    # ---- BatchNorm / 残差需要的 ----
    L.launch_chan_sums.restype = I
    L.launch_chan_sums.argtypes = [P, P, P, Lg, I]
    L.launch_bn_apply.restype = I
    L.launch_bn_apply.argtypes = [P, P, P, P, P, P, P, Lg, I, F]
    L.launch_bn_bwd_sums.restype = I
    L.launch_bn_bwd_sums.argtypes = [P, P, P, P, P, P, P, Lg, I]
    L.launch_bn_bwd_dx.restype = I
    L.launch_bn_bwd_dx.argtypes = [P, P, P, P, P, P, P, Lg, I, F, F]
    L.launch_add_inplace.restype = I
    L.launch_add_inplace.argtypes = [P, P, Lg]

    _lib = L
    return L


def _chk(rc, what):
    """检查返回码，出错就抛出带 CUDA 错误信息的异常"""
    if rc != 0:
        msg = _lib.cnn_last_error().decode("utf-8", "replace")
        _lib.cnn_clear_error()
        raise RuntimeError(f"CUDA 出错 [{what}]: {msg}")


def init():
    """初始化 CUDA 上下文和 cuBLAS 句柄。可重复调用。"""
    global _ready
    if _ready:
        return
    L = _load()
    _chk(L.cnn_init(), "cnn_init")
    _ready = True


def shutdown():
    global _ready
    if _lib is not None:
        _lib.cnn_shutdown()
    _ready = False


def is_available():
    """检测 CUDA 是否可用（不抛异常）"""
    try:
        init()
        return True
    except Exception:
        return False


def sync():
    """等所有 GPU 任务跑完（测速、调试用）"""
    _chk(_load().cnn_sync(), "sync")


# ============================================================================
#  全流程上 GPU 需要的新算子
# ============================================================================
def to_dev_i32(arr):
    """int32 numpy -> 显存（给索引表用）"""
    a = np.ascontiguousarray(arr, dtype=np.int32)
    d = _alloc(a.shape)
    _chk(_load().cnn_h2d(d.ptr, a.ctypes.data_as(ctypes.c_void_p), a.nbytes), "h2d i32")
    return d


def softmax_(d):
    """就地行内 softmax。d: (rows, K)"""
    rows, K = d.shape
    _chk(_load().launch_softmax(d.ptr, rows, K), "softmax")
    return d


def sub_scale_(d_a, d_b, scale):
    """就地：d_a = (d_a - d_b) * scale"""
    assert d_a.size == d_b.size, f"sub_scale 尺寸不匹配 {d_a.shape} vs {d_b.shape}"
    _chk(_load().launch_sub_scale(d_a.ptr, d_b.ptr, float(scale), d_a.size), "sub_scale")
    return d_a


def image_mean(d_x):
    """逐图均值。d_x: (N,H,W,C) -> (N,) 显存"""
    N, H, W, C = d_x.shape
    out = _alloc((N,))
    _chk(_load().launch_image_mean(d_x.ptr, out.ptr, N, H * W * C), "image_mean")
    return out


_AUG_TABLES = {}


def augment_tables(H, W, crop):
    """裁剪+双线性放大的索引表和权重表（和 numpy 版 augment_batch 完全一致）。
    这些表和随机参数无关，所以按 (H,W,crop) 缓存，只算一次。"""
    key = (H, W, crop)
    got = _AUG_TABLES.get(key)
    if got is not None:
        return got
    s = int(H * (1 - crop))
    ys = np.clip((np.arange(H) + 0.5) * s / H - 0.5, 0, s - 1)
    xs = np.clip((np.arange(W) + 0.5) * s / W - 0.5, 0, s - 1)
    y0 = np.floor(ys).astype(np.int32)
    y1 = np.minimum(y0 + 1, s - 1)
    x0 = np.floor(xs).astype(np.int32)
    x1 = np.minimum(x0 + 1, s - 1)
    wy = (ys - y0).astype(F32)
    wx = (xs - x0).astype(F32)
    tab = (to_dev_i32(y0), to_dev_i32(y1), to_dev(wy),
           to_dev_i32(x0), to_dev_i32(x1), to_dev(wx), s)
    _AUG_TABLES[key] = tab
    return tab


def augment(d_x, k, c, h0, w0, crop=0.125):
    """GPU 版 augment_batch。
    d_x: (B,H,W,C) 显存；k/c/h0/w0 是长度 B 的 numpy 数组（随机参数在 CPU 上生成）
    返回新的显存数组，形状同 d_x
    """
    L = _load()
    B, H, W, C = d_x.shape
    ty0, ty1, twy, tx0, tx1, twx, s = augment_tables(H, W, crop)

    mu = image_mean(d_x)
    prm = np.stack([np.asarray(k, F32), np.asarray(c, F32),
                    np.asarray(h0, F32), np.asarray(w0, F32)], axis=1).astype(F32)
    d_prm = to_dev(prm)

    out = _alloc((B, H, W, C))
    _chk(L.launch_augment(d_x.ptr, out.ptr, mu.ptr, d_prm.ptr,
                          ty0.ptr, ty1.ptr, twy.ptr, tx0.ptr, tx1.ptr, twx.ptr,
                          B, H, W, C, s), "augment")
    return out, s


def adam_(d_p, d_g, d_m, d_v, lr, bc1, bc2, wd=0.0):
    """就地 Adam 更新（p 会被改动）。wd>0 时用解耦权重衰减（AdamW）"""
    assert d_p.size == d_g.size == d_m.size == d_v.size
    _chk(_load().launch_adam(d_p.ptr, d_g.ptr, d_m.ptr, d_v.ptr,
                             float(lr), float(bc1), float(bc2), float(wd),
                             d_p.size), "adam")
    return d_p


def colsum(d_x):
    """按列求和。d_x: (rows, cols) -> (cols,) 显存"""
    rows, cols = d_x.shape
    out = _alloc((cols,))
    _chk(_load().launch_colsum(d_x.ptr, out.ptr, rows, cols), "colsum")
    return out


def zeros_dev_like(d):
    return zeros_dev(d.shape)


# ============================================================================
#  BatchNorm（沿 (N,H,W) 归约，按通道归一化）
#
#  实现说明：均值/方差用「一遍扫描法」——先求 sum(x) 和 sum(x²)，再算
#      mean = sum/m,  var = sum2/m - mean²
#  相比两遍扫描会损失一点精度，但本网络的激活值量级温和（mean 与 std 同阶），
#  舍入误差在 1e-4 量级，对训练无影响。对拍测试里会量化这个差异。
# ============================================================================
BN_EPS = 1e-5
BN_MOMENTUM = 0.1


def chan_sums(d_x):
    """逐通道 sum(x) 与 sum(x²)。d_x: (N,H,W,C) -> (sum1 (C,), sum2 (C,))"""
    C = d_x.shape[-1]
    total = d_x.size
    s1 = zeros_dev((C,))
    s2 = zeros_dev((C,))
    _chk(_load().launch_chan_sums(d_x.ptr, s1.ptr, s2.ptr, total, C), "chan_sums")
    return s1, s2


def bn_apply(d_x, d_mean, d_var, d_gamma, d_beta, eps=BN_EPS):
    """归一化。返回 (out, xhat)，xhat 留着给反向用"""
    C = d_x.shape[-1]
    total = d_x.size
    out = _alloc(d_x.shape)
    xhat = _alloc(d_x.shape)
    _chk(_load().launch_bn_apply(d_x.ptr, out.ptr, xhat.ptr,
                                 d_mean.ptr, d_var.ptr, d_gamma.ptr, d_beta.ptr,
                                 total, C, float(eps)), "bn_apply")
    return out, xhat


def bn_bwd_sums(d_dy, d_xhat, d_gamma):
    """返回 (s1, s2, dgamma, dbeta)"""
    C = d_dy.shape[-1]
    total = d_dy.size
    s1 = zeros_dev((C,))
    s2 = zeros_dev((C,))
    dg = zeros_dev((C,))
    db = zeros_dev((C,))
    _chk(_load().launch_bn_bwd_sums(d_dy.ptr, d_xhat.ptr, d_gamma.ptr,
                                    s1.ptr, s2.ptr, dg.ptr, db.ptr,
                                    total, C), "bn_bwd_sums")
    return s1, s2, dg, db


def bn_bwd_dx(d_dy, d_xhat, d_gamma, d_var, d_s1, d_s2, m, eps=BN_EPS):
    """返回 dx"""
    C = d_dy.shape[-1]
    total = d_dy.size
    dx = _alloc(d_dy.shape)
    _chk(_load().launch_bn_bwd_dx(d_dy.ptr, d_xhat.ptr, d_gamma.ptr, d_var.ptr,
                                  d_s1.ptr, d_s2.ptr, dx.ptr,
                                  total, C, float(m), float(eps)), "bn_bwd_dx")
    return dx


def add_inplace(d_y, d_x):
    """就地 y += x（残差连接）"""
    assert d_y.size == d_x.size, f"add_inplace 尺寸不匹配 {d_y.shape} vs {d_x.shape}"
    _chk(_load().launch_add_inplace(d_y.ptr, d_x.ptr, d_y.size), "add_inplace")
    return d_y


class BnState:
    """一层 BN 的显存状态：gamma/beta/滑动均值/滑动方差"""
    __slots__ = ("gamma", "beta", "rm", "rv")

    def __init__(self, gamma, beta, rm, rv):
        self.gamma, self.beta, self.rm, self.rv = gamma, beta, rm, rv


def bn_forward(d_x, st, training, eps=BN_EPS, momentum=BN_MOMENTUM):
    """BN 前向。
    training=True : 用当前 batch 的均值方差，并把统计量混进滑动平均
    training=False: 用滑动平均（推理必须走这条，否则结果对不上且不报错）
    返回 (out, cache)，cache 在推理时为 None
    """
    C = d_x.shape[-1]
    if training:
        m = d_x.size // C
        s1, s2 = chan_sums(d_x)
        mean_np = to_host(s1, (C,)) / m
        var_np = to_host(s2, (C,)) / m - mean_np ** 2
        var_np = np.maximum(var_np, 0.0).astype(F32)

        # 滑动平均在主机侧更新（只有 C 个数，代价可忽略）
        rm = to_host(st.rm, (C,))
        rv = to_host(st.rv, (C,))
        rm[...] = (1 - momentum) * rm + momentum * mean_np
        rv[...] = (1 - momentum) * rv + momentum * var_np
        _chk(_load().cnn_h2d(st.rm.ptr, rm.ctypes.data_as(ctypes.c_void_p), rm.nbytes), "h2d rm")
        _chk(_load().cnn_h2d(st.rv.ptr, rv.ctypes.data_as(ctypes.c_void_p), rv.nbytes), "h2d rv")

        d_mean = to_dev(mean_np)
        d_var = to_dev(var_np)
        out, xhat = bn_apply(d_x, d_mean, d_var, st.gamma, st.beta, eps)
        return out, (xhat, d_mean, d_var, m)
    else:
        out, xhat = bn_apply(d_x, st.rm, st.rv, st.gamma, st.beta, eps)
        return out, None


def bn_backward(d_dy, st, cache, eps=BN_EPS):
    """返回 (dx, dgamma, dbeta)，都是显存数组"""
    xhat, d_mean, d_var, m = cache
    s1, s2, dg, db = bn_bwd_sums(d_dy, xhat, st.gamma)
    dx = bn_bwd_dx(d_dy, xhat, st.gamma, d_var, s1, s2, m, eps)
    return dx, dg, db


def matmul(d_a, d_b, out_shape, mode="nn"):
    """显存上的矩阵乘，返回新的显存数组。

    mode='nn' : C(m,n) = A(m,k) @ B(k,n)
    mode='tn' : C(m,n) = A(k,m)^T @ B(k,n)
    mode='nt' : C(m,n) = A(m,k) @ B(n,k)^T

    out_shape 只用来决定输出形状（元素个数必须等于 m*n）
    """
    L = _load()
    out_shape = tuple(int(s) for s in out_shape)
    n_out = int(np.prod(out_shape))
    d_c = _alloc(out_shape)

    if mode == "nn":
        m, k = d_a.shape
        n = d_b.shape[1]
        _chk(L.gemm_nn(d_a.ptr, d_b.ptr, d_c.ptr, m, k, n), "gemm_nn")
    elif mode == "tn":
        k, m = d_a.shape
        n = d_b.shape[1]
        _chk(L.gemm_tn(d_a.ptr, d_b.ptr, d_c.ptr, m, k, n), "gemm_tn")
    elif mode == "nt":
        m, k = d_a.shape
        n = d_b.shape[0]
        _chk(L.gemm_nt(d_a.ptr, d_b.ptr, d_c.ptr, m, k, n), "gemm_nt")
    else:
        raise ValueError("mode 必须是 nn / tn / nt")
    return d_c


def add_bias_(d_y, d_b, rows=None, cols=None):
    """就地加偏置。d_y: (rows, cols)，d_b: (cols,)"""
    if rows is None:
        rows, cols = d_y.shape[0], d_y.shape[-1]
    _chk(_load().launch_add_bias(d_y.ptr, d_b.ptr, int(cols), int(rows)), "add_bias")
    return d_y


# ============================================================================
#  显存数组（Dev） + 显存池
#  反复 cudaMalloc/cudaFree 很慢，所以把小块的分配缓存起来复用
# ============================================================================
_pool = {}          # nbytes -> [ptr, ptr, ...]
_pool_bytes = 0
_POOL_LIMIT = 3_000_000_000     # 池子最多缓存 3 GB


class Dev:
    """显存里的一块 float32 数组"""

    __slots__ = ("ptr", "shape", "nbytes", "_freed")

    def __init__(self, ptr, shape):
        self.ptr = ptr
        self.shape = tuple(int(s) for s in shape)
        self.nbytes = int(np.prod(self.shape)) * 4
        self._freed = False

    @property
    def size(self):
        return int(np.prod(self.shape))

    def free(self):
        """归还到显存池（不是真的 cudaFree）"""
        global _pool_bytes
        if self._freed or not self.ptr:
            return
        if _pool_bytes + self.nbytes <= _POOL_LIMIT:
            _pool.setdefault(self.nbytes, []).append(self.ptr)
            _pool_bytes += self.nbytes
        else:
            _lib.cnn_free(self.ptr)
        self._freed = True
        self.ptr = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    def __repr__(self):
        return f"Dev{self.shape}"


def _alloc(shape):
    global _pool_bytes
    shape = tuple(int(s) for s in shape)
    nbytes = int(np.prod(shape)) * 4
    lst = _pool.get(nbytes)
    if lst:
        p = lst.pop()
        _pool_bytes -= nbytes        # ⚠️ 必须减回去，否则计数只增不减会假性触顶
        return Dev(p, shape)
    L = _load()
    p = L.cnn_alloc(nbytes)
    _chk(0 if p else -1, "cnn_alloc")
    return Dev(p, shape)


def free_all():
    """清空显存池（真的 cudaFree）"""
    global _pool_bytes
    L = _load()
    _ones_cache.clear()          # ⚠️ 必须先清缓存，否则缓存的 Dev 会指向已释放的显存
    for lst in _pool.values():
        for p in lst:
            L.cnn_free(p)
    _pool.clear()
    _pool_bytes = 0


def stats():
    """当前显存池状态"""
    return {"pooled_bytes": _pool_bytes, "pooled_blocks": sum(len(v) for v in _pool.values())}


def to_dev(arr, shape=None):
    """numpy -> 显存"""
    a = np.ascontiguousarray(arr, dtype=F32)
    d = _alloc(shape if shape is not None else a.shape)
    L = _load()
    _chk(L.cnn_h2d(d.ptr, a.ctypes.data_as(ctypes.c_void_p), a.nbytes), "h2d")
    return d


def to_host(d, shape=None):
    """显存 -> numpy（float32）"""
    shp = shape if shape is not None else d.shape
    need = int(np.prod(shp)) * 4
    if need > d.nbytes:
        raise ValueError(f"to_host 形状不匹配：请求 {shp}（{need} 字节），"
                         f"但显存块只有 {d.nbytes} 字节")
    out = np.empty(shp, dtype=F32)
    L = _load()
    _chk(L.cnn_d2h(out.ctypes.data_as(ctypes.c_void_p), d.ptr, out.nbytes), "d2h")
    return out


def to_host_u8(d, shape):
    """显存 -> numpy（uint8）。用于池化 mask —— mask 每元素只占 1 字节，
    不能按 float32 读（那样会把 4 个字节拼成一个 float，读出来是乱码）。
    分配时按 float32 尺寸给的缓冲（4 倍大），所以只读 size 字节是安全的。"""
    n = int(np.prod(shape))
    flat = np.empty(n, dtype=np.uint8)
    L = _load()
    _chk(L.cnn_d2h(flat.ctypes.data_as(ctypes.c_void_p), d.ptr, n), "d2h u8")
    return flat.reshape(shape)


def zeros_dev(shape):
    d = _alloc(shape)
    _chk(_load().cnn_memset0(d.ptr, d.nbytes), "memset0")
    return d


# ============================================================================
#  卷积
# ============================================================================
def im2col_dev(d_x, KH, KW, stride=1, pad=0):
    """单独暴露 im2col：d_x (N,H,W,C) -> d_cols (N*OH*OW, KH*KW*C)。测试用。"""
    L = _load()
    N, H, W, C = d_x.shape
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    cols = _alloc((N * OH * OW, KH * KW * C))
    _chk(L.launch_im2col(d_x.ptr, cols.ptr, N, H, W, C,
                         KH, KW, OH, OW, stride, pad), "im2col")
    return cols, (OH, OW)


def col2im_dev(d_cols, x_shape, KH, KW, stride=1, pad=0):
    """单独暴露 col2im：d_cols (N*OH*OW, KH*KW*C) -> d_x (N,H,W,C)。测试用。"""
    L = _load()
    N, H, W, C = x_shape
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    d_x = zeros_dev((N, H, W, C))
    _chk(L.launch_col2im(d_cols.ptr, d_x.ptr, N, H, W, C,
                         KH, KW, OH, OW, stride, pad), "col2im")
    return d_x


def conv_forward(d_x, d_w, d_b, stride=1, pad=0):
    """d_x: (N,H,W,C)  d_w: (KH,KW,C,F)  d_b: (F,)  ->  (d_out, cache)
       d_out: (N,OH,OW,F)"""
    L = _load()
    N, H, W, C = d_x.shape
    KH, KW, Cw, F = d_w.shape
    assert C == Cw, f"通道数不匹配 {C} vs {Cw}"
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    R = N * OH * OW
    K1 = KH * KW * C

    cols, _ = im2col_dev(d_x, KH, KW, stride, pad)

    # ⚠️ 直接按 4 维分配：gemm 只认「连续 R*F 个浮点」，形状由我们定。
    #    如果这里返回 (R,F)，调用方拿它去做 maxpool 会崩（形状不对）。
    out = _alloc((N, OH, OW, F))
    # d_w 的形状 (KH,KW,C,F) 在内存里正好等价于 (K1,F)，直接用同一个指针
    _chk(L.gemm_nn(cols.ptr, d_w.ptr, out.ptr, R, K1, F), "gemm conv fwd")
    _chk(L.launch_add_bias(out.ptr, d_b.ptr, F, R), "add_bias")

    cache = (cols, d_w, stride, pad, (N, H, W, C), OH, OW, F)
    return out, cache


def conv_backward(d_dout, cache, return_dcols=False):
    """d_dout: (N,OH,OW,F) -> (d_x, d_w, d_b)"""
    L = _load()
    cols, d_w, stride, pad, x_shape, OH, OW, F = cache
    N, H, W, C = x_shape
    KH, KW, Cw, _ = d_w.shape
    K1 = KH * KW * C
    R = N * OH * OW

    # ⚠️ 梯度变量必须叫 d_dw，不能复用 d_w —— 否则会把「权重」覆盖成「权重梯度」，
    #    紧接着算 dcols 时用到的就是梯度而不是权重，dx 会全错（而且不报错）。
    # dw = cols^T @ dout      (K1,F)
    d_dw = _alloc((K1, F))
    _chk(L.gemm_tn(cols.ptr, d_dout.ptr, d_dw.ptr, K1, R, F), "gemm dw")

    # db = ones(1,R) @ dout   -> F 个元素（就是 (1,F) 摊平）
    ones = _ones_dev(R)
    d_db = _alloc((F,))
    _chk(L.gemm_nn(ones.ptr, d_dout.ptr, d_db.ptr, 1, R, F), "gemm db")

    # dcols = dout @ w^T      (R,K1)   ← 这里用的是真正的权重 d_w
    # ⚠️ gemm_nt 的签名是 (m, k, n)：A=(m,k)=dout(R,F) 所以 m=R,k=F；B=(n,k)=w(K1,F) 所以 n=K1
    dcols = _alloc((R, K1))
    _chk(L.gemm_nt(d_dout.ptr, d_w.ptr, dcols.ptr, R, F, K1), "gemm dcols")

    # col2im: 直接写进未补零的 dx（边界判断自动完成裁剪）
    d_x = col2im_dev(dcols, x_shape, KH, KW, stride, pad)
    _chk(L.cnn_sync(), "sync")          # ⚠️ 必须等 kernel 跑完再还缓冲，否则可能被复用

    if return_dcols:
        return d_x, d_dw, d_db, dcols
    dcols.free()
    return d_x, d_dw, d_db


# ---------- 直接测 GEMM 三种形式 ----------
def gemm_test(a, b, mode):
    """mode: 'nn' | 'tn' | 'nt'  —— 返回显存结果，供对拍"""
    L = _load()
    d_a, d_b = to_dev(a), to_dev(b)
    if mode == "nn":            # C = A@B
        m, k = a.shape
        n = b.shape[1]
        d_c = _alloc((m, n))
        _chk(L.gemm_nn(d_a.ptr, d_b.ptr, d_c.ptr, m, k, n), "gemm_nn")
    elif mode == "tn":          # C = A^T@B
        k, m = a.shape
        n = b.shape[1]
        d_c = _alloc((m, n))
        _chk(L.gemm_tn(d_a.ptr, d_b.ptr, d_c.ptr, m, k, n), "gemm_tn")
    else:                       # C = A@B^T
        m, k = a.shape
        n = b.shape[0]
        d_c = _alloc((m, n))
        _chk(L.gemm_nt(d_a.ptr, d_b.ptr, d_c.ptr, m, k, n), "gemm_nt")
    return d_c


_ones_cache = {}


def _ones_dev(n):
    """缓存一个全 1 的 (1,n) 显存数组（算 bias 梯度用）"""
    d = _ones_cache.get(n)
    if d is None:
        d = to_dev(np.ones((1, n), dtype=F32))
        _ones_cache[n] = d
    return d


# ============================================================================
#  激活 / 池化
# ============================================================================
def relu_(d):
    """就地 ReLU"""
    _chk(_load().launch_relu_fwd(d.ptr, d.size), "relu_fwd")
    return d


def relu_backward_(d_dout, d_o):
    """就地：d_dout *= (d_o > 0)"""
    _chk(_load().launch_relu_bwd(d_dout.ptr, d_o.ptr, d_dout.size), "relu_bwd")
    return d_dout


def maxpool_forward(d_x, size=2, stride=2):
    """d_x: (N,H,W,C) -> (d_out, cache)    d_out: (N,H/size,W/size,C)"""
    L = _load()
    N, H, W, C = d_x.shape
    assert size == stride, "只支持窗口不重叠（size == stride）"
    assert H % size == 0 and W % size == 0, f"H,W 必须能被 {size} 整除，当前 {H},{W}"
    OH, OW = H // size, W // size

    out = _alloc((N, OH, OW, C))
    mask = _alloc((N, H, W, C))
    _chk(L.launch_maxpool_fwd(d_x.ptr, out.ptr, mask.ptr, N, H, W, C, size, stride),
         "maxpool_fwd")
    return out, (mask, size, (N, H, W, C))


def maxpool_backward(d_dout, cache):
    """d_dout: (N,OH,OW,C) -> d_x: (N,H,W,C)"""
    L = _load()
    mask, size, (N, H, W, C) = cache
    d_x = _alloc((N, H, W, C))
    _chk(L.launch_maxpool_bwd(d_dout.ptr, mask.ptr, d_x.ptr, N, H, W, C, size),
         "maxpool_bwd")
    return d_x


# ============================================================================
#  全局平均池化
# ============================================================================
def gap_forward(d_x):
    """d_x: (N,H,W,C) -> (d_out (N,C), cache)"""
    L = _load()
    N, H, W, C = d_x.shape
    out = _alloc((N, C))
    _chk(L.launch_gap_fwd(d_x.ptr, out.ptr, N, H, W, C), "gap_fwd")
    return out, (N, H, W, C)


def gap_backward(d_dout, cache):
    """d_dout: (N,C) -> d_x: (N,H,W,C)"""
    L = _load()
    N, H, W, C = cache
    d_x = _alloc((N, H, W, C))
    _chk(L.launch_gap_bwd(d_dout.ptr, d_x.ptr, N, H, W, C), "gap_bwd")
    return d_x


# ============================================================================
#  自检
# ============================================================================
if __name__ == "__main__":
    print("库加载:", _LIB_CANDIDATES)
    ok = is_available()
    print("CUDA 可用:", ok)
    if not ok:
        raise SystemExit(1)
    a = np.random.randn(4, 8).astype(F32)
    d = to_dev(a)
    b = to_host(d)
    print("往返一致:", np.array_equal(a, b))
    print("显存池:", stats())
