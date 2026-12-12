# -*- coding: utf-8 -*-
"""CUDA 后端逐层对拍（和 Bluetraining.py 里的 numpy 实现比）

python test_cuda.py

关键设计：
  · 用**非对称形状**（N=3, H=8, W=10, C=3, F=5），这样行列主序搞反一定会暴露
  · 每层单独比对，失败时打印最大差异出现的位置
  · 最后跑一遍端到端：同一个 batch，numpy 和 GPU 的梯度是否一致
"""
import os
import re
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
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 父目录（模块都在根目录）
sys.path.insert(0, HERE)

SRC = os.path.join(HERE, "Bluetraining.py")


# ============================================================================
#  从 Bluetraining.py 里取出 numpy 参考实现（跳过会开始训练的顶层代码）
# ============================================================================
def load_reference():
    src = open(SRC, encoding="utf-8").read()
    m = re.search(r"^# =+ 读图", src, re.M)
    if not m:
        raise RuntimeError("找不到 # ==== 读图 这一行，Bluetraining.py 结构变了？")
    ns = {"__name__": "reference_only", "__file__": SRC}   # __file__ 也要给，否则顶层代码报错
    exec(compile(src[:m.start()], SRC, "exec"), ns)
    return ns


REF = load_reference()
np_conv_forward     = REF["conv_forward"]
np_conv_backward    = REF["conv_backward"]
np_maxpool_forward  = REF["maxpool_forward"]
np_maxpool_backward = REF["maxpool_backward"]
np_relu             = REF["relu"]
np_relu_derivative  = REF["relu_derivative"]
np_gap_fwd          = REF["global_avg_pool_forward"]
np_gap_bwd          = REF["global_avg_pool_backward"]
np_he_conv          = REF["he_init_conv"]

import cuda_accel as ca

F32 = np.float32
RESULTS = []


def check(name, a, b, atol=1e-5, rtol=1e-4):
    """比对两个数组，记录结果并打印"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        RESULTS.append((name, False, f"形状不一致 {a.shape} vs {b.shape}"))
        print(f"  [失败] {name}: 形状 {a.shape} vs {b.shape}")
        return False
    diff = np.abs(a - b)
    mx = float(diff.max()) if diff.size else 0.0
    scale = max(float(np.abs(a).max()), 1e-12)
    ok = np.allclose(a, b, atol=atol, rtol=rtol)
    if ok:
        RESULTS.append((name, True, f"max|diff|={mx:.2e}  相对={mx/scale:.2e}"))
        print(f"  [通过] {name:26s} max|diff|={mx:.2e}   相对 {mx/scale:.1e}")
    else:
        idx = np.unravel_index(np.argmax(diff), diff.shape)
        RESULTS.append((name, False, f"max|diff|={mx:.2e} @ {idx}"))
        print(f"  [失败] {name:26s} max|diff|={mx:.2e} @ 位置{idx}   "
              f"参考={a[idx]:.6f} 实际={b[idx]:.6f}")
    return ok


def section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


# ============================================================================
def main():
    print("=" * 76)
    print("CUDA 后端对拍测试")
    print("=" * 76)
    t0 = time.time()
    ca.init()
    print("CUDA 初始化完成，显存池:", ca.stats())

    np.random.seed(0)

    # ------------------------------------------------------------------
    # 先单独测最底层的三个原语，方便把 bug 定位到具体一层
    # ------------------------------------------------------------------
    section("0-A  cuBLAS 三种矩阵乘（行主序语义）")
    A = np.random.randn(7, 5).astype(F32)          # (m,k)
    Bm = np.random.randn(5, 4).astype(F32)         # (k,n)
    Bt = np.random.randn(4, 5).astype(F32)         # (n,k)
    At = np.random.randn(5, 7).astype(F32)         # (k,m)，给 tn 用
    check("gemm_nn  C=A@B",   A @ Bm,   ca.to_host(ca.gemm_test(A, Bm, "nn"), (7, 4)))
    check("gemm_nt  C=A@B^T", A @ Bt.T, ca.to_host(ca.gemm_test(A, Bt, "nt"), (7, 4)))
    check("gemm_tn  C=A^T@B", At.T @ Bm, ca.to_host(ca.gemm_test(At, Bm, "tn"), (7, 4)))

    section("0-B  im2col / col2im 原语")
    xs = np.random.randn(2, 7, 9, 3).astype(F32)      # 非对称，且 H≠W
    ws = np_he_conv((3, 3, 3, 4))
    _, c_ref = np_conv_forward(xs, ws, np.zeros(4, F32), 1, 1)
    cols_ref = c_ref[1]

    d_xs = ca.to_dev(xs)
    d_cols, (OH, OW) = ca.im2col_dev(d_xs, 3, 3, 1, 1)
    check("im2col", cols_ref, ca.to_host(d_cols, cols_ref.shape))

    # col2im 的 numpy 参考实现（和 conv_backward 里的散播逻辑一致）
    def np_col2im(dcols, x_shape, KH, KW, stride, pad):
        N, H, W, C = x_shape
        OH2 = (H + 2 * pad - KH) // stride + 1
        OW2 = (W + 2 * pad - KW) // stride + 1
        dc = dcols.reshape(N, OH2, OW2, KH, KW, C)
        dxp = np.zeros((N, H + 2 * pad, W + 2 * pad, C), np.float32)
        for i in range(OH2):
            for j in range(OW2):
                dxp[:, i * stride:i * stride + KH, j * stride:j * stride + KW, :] += dc[:, i, j]
        return dxp[:, pad:pad + H, pad:pad + W, :]

    test_shape = (2, 7, 9, 3)
    d_dc = np.random.randn(*cols_ref.shape).astype(F32)
    ref2 = np_col2im(d_dc, test_shape, 3, 3, 1, 1)
    # 形状要按 cols_ref 的行数推出的 OH/OW 来计算
    R_test = cols_ref.shape[0] // 2
    got2 = ca.to_host(ca.col2im_dev(ca.to_dev(d_dc), test_shape, 3, 3, 1, 1), test_shape)
    check("col2im", ref2, got2, atol=1e-4)

    # ------------------------------------------------------------------
    # 用非对称形状：行列主序搞反必暴露
    # ------------------------------------------------------------------
    N, H, W, C = 3, 8, 10, 3
    KH, KW, F = 3, 3, 5
    stride, pad = 1, 1

    section("(1) 卷积前向")
    x  = np.random.randn(N, H, W, C).astype(F32)
    w  = np_he_conv((KH, KW, C, F))
    b  = np.random.randn(F).astype(F32) * 0.1

    out_ref, cache_ref = np_conv_forward(x, w, b, stride, pad)
    d_x, d_w, d_b = ca.to_dev(x), ca.to_dev(w), ca.to_dev(b)
    d_out, cu_cache = ca.conv_forward(d_x, d_w, d_b, stride, pad)
    out_got = ca.to_host(d_out, out_ref.shape)
    check("conv_forward", out_ref, out_got)

    section("(2) 卷积反向")
    dout = np.random.randn(*out_ref.shape).astype(F32)
    dx_ref, dw_ref, db_ref = np_conv_backward(dout, cache_ref)

    d_dout = ca.to_dev(dout)
    d_dx, d_dw, d_db, d_dcols_int = ca.conv_backward(d_dout, cu_cache, return_dcols=True)
    check("conv_backward dx", dx_ref, ca.to_host(d_dx, dx_ref.shape), atol=1e-4)
    check("conv_backward dw", dw_ref, ca.to_host(d_dw, dw_ref.shape))
    check("conv_backward db", db_ref, ca.to_host(d_db, db_ref.shape))

    # ---- 下钻：把 conv_backward 拆成两半，看是哪一半错 ----
    dout_mat = dout.reshape(-1, F)
    wmat = w.reshape(-1, F)
    dcols_ref = dout_mat @ wmat.T                       # (R, K1)

    # ① conv_backward 内部算出来的 dcols 对不对？
    dcols_int_np = ca.to_host(d_dcols_int, dcols_ref.shape)
    check("  内部 dcols", dcols_ref, dcols_int_np)

    # ② 用 numpy 的 col2im 处理内部 dcols，看能不能对上 dx_ref
    dx_from_int = np_col2im(dcols_int_np, (N, H, W, C), KH, KW, stride, pad)
    check("  np_col2im(内部dcols)", dx_ref, dx_from_int, atol=1e-4)

    # ③ 用「参考 dcols」喂给 GPU 的 col2im
    d_x_from_ref = ca.col2im_dev(ca.to_dev(dcols_ref), (N, H, W, C), KH, KW, stride, pad)
    check("  col2im(参考dcols)", dx_ref, ca.to_host(d_x_from_ref, dx_ref.shape), atol=1e-4)

    # ④ 大小检查：conv_forward 的输出形状是否真的是 4 维
    _OH = (H + 2 * pad - KH) // stride + 1
    _OW = (W + 2 * pad - KW) // stride + 1
    print(f"  [信息] conv_forward 输出形状 = {tuple(d_out.shape)}  "
          f"（应为 {(N, _OH, _OW, F)}）")

    # ------------------------------------------------------------------
    section("(3) 最大池化前向")
    xp_in = np.random.randn(3, 8, 8, 4).astype(F32)
    # 故意制造并列最大值，检查 mask 的并列行为是否一致
    xp_in[0, 0, 0, 0] = xp_in[0, 0, 1, 0] = 5.0
    pool_ref, pool_cache_ref = np_maxpool_forward(xp_in, 2, 2)

    d_p = ca.to_dev(xp_in)
    d_pool, cu_pool_cache = ca.maxpool_forward(d_p, 2, 2)
    check("maxpool_forward", pool_ref, ca.to_host(d_pool, pool_ref.shape))
    mask_ref = pool_cache_ref[0]
    mask_got = ca.to_host_u8(cu_pool_cache[0], mask_ref.shape).astype(bool)
    check("maxpool mask", mask_ref.astype(F32), mask_got.astype(F32), atol=0)

    section("(4) 最大池化反向")
    dp = np.random.randn(*pool_ref.shape).astype(F32)
    dxp_ref = np_maxpool_backward(dp, pool_cache_ref)
    d_dp = ca.to_dev(dp)
    d_dxp = ca.maxpool_backward(d_dp, cu_pool_cache)
    check("maxpool_backward", dxp_ref, ca.to_host(d_dxp, dxp_ref.shape))

    # ------------------------------------------------------------------
    section("(5) ReLU 前向 / 反向")
    z = np.random.randn(64, 77).astype(F32)
    z[0, 0] = 0.0                                   # 边界：0 的导数应为 0
    check("relu", np_relu(z), ca.to_host(ca.relu_(ca.to_dev(z)), z.shape))

    dz = np.random.randn(*z.shape).astype(F32)
    deriv_ref = np_relu_derivative(z)
    d_z, d_dz = ca.to_dev(z), ca.to_dev(dz)
    ca.relu_backward_(d_dz, d_z)
    check("relu_derivative", dz * deriv_ref, ca.to_host(d_dz, z.shape))

    # ------------------------------------------------------------------
    section("(6) 全局平均池化")
    g_in = np.random.randn(5, 4, 6, 7).astype(F32)
    g_ref, g_shape = np_gap_fwd(g_in)
    d_g = ca.to_dev(g_in)
    d_gout, cu_g_cache = ca.gap_forward(d_g)
    check("gap_forward", g_ref, ca.to_host(d_gout, g_ref.shape))

    dg = np.random.randn(*g_ref.shape).astype(F32)
    dgin_ref = np_gap_bwd(dg, g_shape)
    d_dg = ca.to_dev(dg)
    d_dgin = ca.gap_backward(d_dg, cu_g_cache)
    check("gap_backward", dgin_ref, ca.to_host(d_dgin, dgin_ref.shape))

    # ------------------------------------------------------------------
    section("(7) 端到端：完整卷积栈（真实网络尺寸 64x64）")
    B = 8
    xb = np.random.rand(B, 64, 64, 3).astype(F32)
    w1 = np_he_conv((3, 3, 3, 32));   b1 = np.zeros(32, dtype=F32)
    w2 = np_he_conv((3, 3, 32, 64));  b2 = np.zeros(64, dtype=F32)
    w3 = np_he_conv((3, 3, 64, 128)); b3 = np.zeros(128, dtype=F32)

    def numpy_stack():
        o1, c1 = np_conv_forward(xb, w1, b1, 1, 1)
        p1, k1 = np_maxpool_forward(np_relu(o1), 2, 2)
        o2, c2 = np_conv_forward(p1, w2, b2, 1, 1)
        p2, k2 = np_maxpool_forward(np_relu(o2), 2, 2)
        o3, c3 = np_conv_forward(p2, w3, b3, 1, 1)
        p3, k3 = np_maxpool_forward(np_relu(o3), 2, 2)
        gap, gs = np_gap_fwd(p3)
        return gap, (o1, c1, k1, o2, c2, k2, o3, c3, k3, gs)

    t = time.time()
    gap_ref, refs = numpy_stack()
    t_np = time.time() - t

    def gpu_stack():
        d_xb = ca.to_dev(xb)
        d_w1, d_b1 = ca.to_dev(w1), ca.to_dev(b1)
        d_w2, d_b2 = ca.to_dev(w2), ca.to_dev(b2)
        d_w3, d_b3 = ca.to_dev(w3), ca.to_dev(b3)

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
        ca.sync()
        out = ca.to_host(gap, gap_ref.shape)
        return out, (o1, c1, k1, o2, c2, k2, o3, c3, k3, gs)

    ca.free_all()
    t = time.time()
    gap_got, gpu_state = gpu_stack()
    t_gpu = time.time() - t

    check("端到端 gap", gap_ref, gap_got, atol=1e-4)
    print(f"  numpy {t_np*1000:.1f} ms   GPU {t_gpu*1000:.1f} ms   "
          f"加速 {t_np/t_gpu:.2f}x  (batch={B}，含首次分配，不代表稳态)")

    section("(8) 端到端反向")
    dgap = np.random.randn(*gap_ref.shape).astype(F32)

    def numpy_back():
        o1, c1, k1, o2, c2, k2, o3, c3, k3, gs = refs
        dp3 = np_gap_bwd(dgap, gs)
        dr3 = np_maxpool_backward(dp3, k3)
        do3 = dr3 * np_relu_derivative(o3)
        dp2, dw3r, db3r = np_conv_backward(do3, c3)
        dr2 = np_maxpool_backward(dp2, k2)
        do2 = dr2 * np_relu_derivative(o2)
        dp1, dw2r, db2r = np_conv_backward(do2, c2)
        dr1 = np_maxpool_backward(dp1, k1)
        do1 = dr1 * np_relu_derivative(o1)
        _, dw1r, db1r = np_conv_backward(do1, c1)
        return dw1r, db1r, dw2r, db2r, dw3r, db3r

    g1, gb1, g2, gb2, g3, gb3 = numpy_back()

    d_dgap = ca.to_dev(dgap)
    o1, c1, k1, o2, c2, k2, o3, c3, k3, gs = gpu_state

    dp3 = ca.gap_backward(d_dgap, gs)          # 对 p3 的梯度
    dr3 = ca.maxpool_backward(dp3, k3)         # 对 relu(o3) 的梯度
    ca.relu_backward_(dr3, o3)                 # 对 o3 的梯度
    dp2, dw3g, db3g = ca.conv_backward(dr3, c3)   # dp2 = 对 p2 的梯度

    dr2 = ca.maxpool_backward(dp2, k2)
    ca.relu_backward_(dr2, o2)
    dp1, dw2g, db2g = ca.conv_backward(dr2, c2)

    dr1 = ca.maxpool_backward(dp1, k1)
    ca.relu_backward_(dr1, o1)
    _, dw1g, db1g = ca.conv_backward(dr1, c1)
    ca.sync()

    check("梯度 dw1", g1, ca.to_host(dw1g, g1.shape), atol=1e-4)
    check("梯度 db1", gb1, ca.to_host(db1g, gb1.shape), atol=1e-4)
    check("梯度 dw2", g2, ca.to_host(dw2g, g2.shape), atol=1e-4)
    check("梯度 db2", gb2, ca.to_host(db2g, gb2.shape), atol=1e-4)
    check("梯度 dw3", g3, ca.to_host(dw3g, g3.shape), atol=1e-4)
    check("梯度 db3", gb3, ca.to_host(db3g, gb3.shape), atol=1e-4)

    # ------------------------------------------------------------------
    section("(9) 稳态速度（连续 5 个 batch，不含首次分配）")
    bench_stack(xb, w1, b1, w2, b2, w3, b3)

    # ------------------------------------------------------------------
    # 全流程上 GPU 需要的新算子
    # ------------------------------------------------------------------
    section("(10) softmax")
    zs = np.random.randn(13, 11).astype(F32) * 3.0        # 非对称、数值范围大
    zs[0, 0] = 100.0                                       # 测数值稳定性
    e = np.exp(zs - zs.max(axis=1, keepdims=True))
    sm_ref = e / e.sum(axis=1, keepdims=True)
    check("softmax", sm_ref, ca.to_host(ca.softmax_(ca.to_dev(zs)), zs.shape))

    section("(11) sub_scale  (a-b)*s")
    aa = np.random.randn(9, 7).astype(F32)
    bb = np.random.randn(9, 7).astype(F32)
    check("sub_scale", (aa - bb) * 0.125,
          ca.to_host(ca.sub_scale_(ca.to_dev(aa), ca.to_dev(bb), 0.125), aa.shape))

    section("(12) image_mean 逐图均值")
    im = np.random.randn(5, 6, 7, 3).astype(F32) * 2 + 0.5
    check("image_mean", im.mean(axis=(1, 2, 3)),
          ca.to_host(ca.image_mean(ca.to_dev(im)), (5,)))

    section("(13) colsum 按列求和")
    cs = np.random.randn(17, 6).astype(F32)
    check("colsum", cs.sum(axis=0), ca.to_host(ca.colsum(ca.to_dev(cs)), (6,)))

    section("(14) adam 更新")
    p0 = np.random.randn(23, 5).astype(F32)
    g0 = np.random.randn(23, 5).astype(F32) * 0.01
    lr0, tt = 0.001, 7
    bc1_ = 1 - 0.9 ** tt
    bc2_ = 1 - 0.999 ** tt
    m0 = np.zeros_like(p0); v0 = np.zeros_like(p0)
    # numpy 参考（同一套公式）
    m1 = 0.9 * m0 + 0.1 * g0
    v1 = 0.999 * v0 + 0.001 * g0 * g0
    p_ref = p0 - lr0 * (m1 / bc1_) / (np.sqrt(v1 / bc2_) + 1e-8)
    dp = ca.to_dev(p0); dg = ca.to_dev(g0)
    dm = ca.to_dev(m0); dv = ca.to_dev(v0)
    ca.adam_(dp, dg, dm, dv, lr0, bc1_, bc2_)
    check("adam 参数", p_ref, ca.to_host(dp, p0.shape), atol=1e-6)

    section("(15) 数据增强 augment")
    Bq, Hq, Wq, Cq = 4, 64, 64, 3
    xq = (np.random.rand(Bq, Hq, Wq, Cq) * 0.8 + 0.1).astype(F32)
    rng2 = np.random.RandomState(7)
    kq = rng2.uniform(0.8, 1.2, Bq).astype(F32)
    cq = rng2.uniform(0.8, 1.2, Bq).astype(F32)
    h0q = rng2.randint(0, 64 - int(64 * 0.875) + 1, Bq).astype(np.int32)
    w0q = rng2.randint(0, 64 - int(64 * 0.875) + 1, Bq).astype(np.int32)

    def np_augment(xb_, k_, c_, h0_, w0_, crop=0.125):
        """和 Bluetraining.py 里 augment_batch 完全相同的算法，只是随机参数由外部给"""
        B_, H_, W_, C_ = xb_.shape
        out_ = xb_.copy()
        out_ = out_ * k_.reshape(B_, 1, 1, 1)
        mu_ = out_.mean(axis=(1, 2, 3), keepdims=True)
        out_ = (out_ - mu_) * c_.reshape(B_, 1, 1, 1) + mu_
        s_ = int(H_ * (1 - crop))
        ys_ = np.clip((np.arange(H_) + 0.5) * s_ / H_ - 0.5, 0, s_ - 1)
        xs_ = np.clip((np.arange(W_) + 0.5) * s_ / W_ - 0.5, 0, s_ - 1)
        y0_ = np.floor(ys_).astype(np.int32); y1_ = np.minimum(y0_ + 1, s_ - 1)
        x0_ = np.floor(xs_).astype(np.int32); x1_ = np.minimum(x0_ + 1, s_ - 1)
        wy_ = (ys_ - y0_)[:, None, None].astype(F32)
        wx_ = (xs_ - x0_)[None, :, None].astype(F32)
        for i in range(B_):
            cr = out_[i, h0_[i]:h0_[i] + s_, w0_[i]:w0_[i] + s_, :]
            top = cr[y0_][:, x0_] * (1 - wx_) + cr[y0_][:, x1_] * wx_
            bot = cr[y1_][:, x0_] * (1 - wx_) + cr[y1_][:, x1_] * wx_
            out_[i] = top * (1 - wy_) + bot * wy_
        return np.clip(out_, 0.0, 1.0)

    aug_ref = np_augment(xq, kq, cq, h0q, w0q)
    d_aug, _s = ca.augment(ca.to_dev(xq), kq, cq, h0q, w0q)
    check("augment", aug_ref, ca.to_host(d_aug, xq.shape), atol=2e-5)

    # ------------------------------------------------------------------
    section("汇总")
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    n_all = len(RESULTS)
    print(f"  通过 {n_ok}/{n_all}")
    if n_ok < n_all:
        print("\n  失败的项：")
        for name, ok, msg in RESULTS:
            if not ok:
                print(f"    - {name}: {msg}")
        print(f"\n总耗时 {time.time()-t0:.1f} 秒")
        sys.exit(1)
    print(f"\n全部通过。总耗时 {time.time()-t0:.1f} 秒")
    ca.free_all()


def bench_stack(xb, w1, b1, w2, b2, w3, b3, reps=5):
    """测稳态速度：重复跑整个卷积栈，取中位数"""
    ca.free_all()
    d_xb = ca.to_dev(xb)
    d_w1, d_b1 = ca.to_dev(w1), ca.to_dev(b1)
    d_w2, d_b2 = ca.to_dev(w2), ca.to_dev(b2)
    d_w3, d_b3 = ca.to_dev(w3), ca.to_dev(b3)

    def one_pass():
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
        ca.sync()
        return gap

    one_pass()                                  # 预热
    ts = []
    for _ in range(reps):
        t = time.time()
        one_pass()
        ts.append(time.time() - t)
    med = float(np.median(ts))
    print(f"  GPU 前向 中位 {med*1000:.1f} ms  (batch={len(xb)})")
    print(f"  折算到 batch=64: 约 {med*1000*64/len(xb):.1f} ms")
    print(f"  显存池: {ca.stats()}")


if __name__ == "__main__":
    main()
