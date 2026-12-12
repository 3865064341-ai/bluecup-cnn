# -*- coding: utf-8 -*-
"""BatchNorm 的 GPU 实现 vs numpy 实现对拍

python test_bn.py

覆盖：
  ① 训练模式前向（输出、xhat、滑动平均更新）
  ② 推理模式前向（用滑动平均）
  ③ 反向（dx、dgamma、dbeta）
"""
import os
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

import resnet14 as R
import cuda_accel as ca

F32 = np.float32
RESULTS = []
EPS = 1e-5


def check(name, a, b, atol=1e-5, rtol=1e-4):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        RESULTS.append((name, False, f"形状 {a.shape} vs {b.shape}"))
        print(f"  [失败] {name}: 形状 {a.shape} vs {b.shape}")
        return False
    diff = np.abs(a - b)
    mx = float(diff.max()) if diff.size else 0.0
    scale = max(float(np.abs(a).max()), 1e-12)
    ok = np.allclose(a, b, atol=atol, rtol=rtol)
    tag = "[通过]" if ok else "[失败]"
    print(f"  {tag} {name:24s} max|diff|={mx:.3e}   相对 {mx/scale:.1e}")
    RESULTS.append((name, ok, f"max|diff|={mx:.2e}"))
    return ok


def main():
    t0 = time.time()
    print("=" * 68)
    print("BatchNorm GPU vs numpy 对拍")
    print("=" * 68)
    ca.init()

    np.random.seed(0)
    # 故意用非对称形状 + 通道数不是 2 的幂，避免「凑巧对上」
    N, H, W, C = 3, 7, 5, 6
    x = (np.random.randn(N, H, W, C) * 2.5 + 1.5).astype(F32)   # 均值不为 0，能测出减法
    gamma = (np.random.rand(C) * 0.5 + 0.8).astype(F32)
    beta = (np.random.randn(C) * 0.3).astype(F32)
    m = N * H * W

    # ---------- numpy 参考 ----------
    rm_ref = np.zeros(C, F32)
    rv_ref = np.ones(C, F32)
    y_ref, bnc_ref = R.bn_forward(x, gamma, beta, rm_ref, rv_ref, training=True)
    xhat_ref = bnc_ref[0]

    # ---------- GPU ----------
    d_x = ca.to_dev(x)
    st = ca.BnState(ca.to_dev(gamma), ca.to_dev(beta),
                    ca.zeros_dev((C,)), to_dev_ones(C))
    y_gpu, cache = ca.bn_forward(d_x, st, training=True)
    y_got = ca.to_host(y_gpu, (N, H, W, C))
    xhat_got = ca.to_host(cache[0], (N, H, W, C))

    print("\n[1] 训练模式前向")
    check("bn 输出 y", y_ref, y_got, atol=2e-5)
    check("xhat", xhat_ref, xhat_got, atol=2e-5)
    check("滑动均值 rm", rm_ref,
          ca.to_host(st.rm, (C,)), atol=2e-5)
    check("滑动方差 rv", rv_ref,
          ca.to_host(st.rv, (C,)), atol=2e-5)

    # 再跑一次训练前向，检查滑动平均的累积是否正确
    y_ref2, _ = R.bn_forward(x, gamma, beta, rm_ref, rv_ref, training=True)
    y_gpu2, cache2 = ca.bn_forward(d_x, st, training=True)
    print("\n[2] 第二次训练前向（滑动平均累积）")
    check("rm 第二次", rm_ref, ca.to_host(st.rm, (C,)), atol=2e-5)
    check("rv 第二次", rv_ref, ca.to_host(st.rv, (C,)), atol=2e-5)

    # ---------- 推理模式 ----------
    y_inf_ref, _ = R.bn_forward(x, gamma, beta, rm_ref, rv_ref, training=False)
    y_inf_gpu, _ = ca.bn_forward(d_x, st, training=False)
    print("\n[3] 推理模式前向（必须用滑动平均）")
    check("推理输出", y_inf_ref, ca.to_host(y_inf_gpu, (N, H, W, C)), atol=2e-5)

    # ---------- 反向 ----------
    dy = np.random.randn(N, H, W, C).astype(F32)
    dx_ref, dg_ref, db_ref = R.bn_backward(dy, bnc_ref)

    d_dy = ca.to_dev(dy)
    dx_gpu, dg_gpu, db_gpu = ca.bn_backward(d_dy, st, cache)
    ca.sync()
    print("\n[4] 反向")
    check("dx", dx_ref, ca.to_host(dx_gpu, (N, H, W, C)), atol=2e-5)
    check("dgamma", dg_ref, ca.to_host(dg_gpu, (C,)), atol=2e-4)
    check("dbeta", db_ref, ca.to_host(db_gpu, (C,)), atol=2e-4)

    # ---------- 大尺寸（真实网络大小）----------
    print("\n[5] 真实尺寸（64x64x16, batch=16）")
    N2, C2 = 16, 16
    x2 = np.random.randn(N2, 64, 64, C2).astype(F32)
    d_x2 = ca.to_dev(x2)
    st2 = ca.BnState(ca.to_dev(np.ones(C2, F32)), ca.to_dev(np.zeros(C2, F32)),
                     ca.zeros_dev((C2,)), to_dev_ones(C2))
    y2_gpu, cache3 = ca.bn_forward(d_x2, st2, training=True)
    np.random.seed(1)
    rm2 = np.zeros(C2, F32); rv2 = np.ones(C2, F32)
    y2_ref, _ = R.bn_forward(x2, np.ones(C2, F32), np.zeros(C2, F32), rm2, rv2, training=True)
    check("大尺寸输出", y2_ref, ca.to_host(y2_gpu, x2.shape), atol=3e-5)

    # ---------- 汇总 ----------
    print("\n" + "=" * 68)
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"通过 {n_ok}/{len(RESULTS)}   总耗时 {time.time()-t0:.1f} 秒")
    if n_ok < len(RESULTS):
        for n, ok, msg in RESULTS:
            if not ok:
                print(f"  失败: {n} -> {msg}")
        sys.exit(1)
    print("全部通过")
    ca.free_all()


def to_dev_ones(n):
    return ca.to_dev(np.ones(n, F32))


if __name__ == "__main__":
    main()
