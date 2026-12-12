# -*- coding: utf-8 -*-
"""ResNet-14：GPU 实现 vs numpy 实现对拍

python test_resnet14.py

做三件事：
  ① 用同一套权重，比较前向输出（softmax 前的 logits 和概率）
  ② 比较反向梯度（每个参数张量的相对误差）
  ③ 比较 BN 的滑动统计量是否同步更新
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
import train_resnet as TR

F32 = np.float32
RESULTS = []


def check(name, a, b, atol=1e-4, rtol=1e-3):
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
    print(f"  {'[通过]' if ok else '[失败]'} {name:22s} max|diff|={mx:.3e}   相对 {mx/scale:.1e}")
    RESULTS.append((name, ok, f"{mx:.2e}"))
    return ok


def main():
    t0 = time.time()
    print("=" * 70)
    print("ResNet-14  GPU vs numpy 对拍")
    print("=" * 70)
    ca.init()

    np.random.seed(0)
    n_class, base = 5, 4
    N, Hh = 2, 32

    # ---------- numpy 参数 ----------
    P = R.init_params(n_class=n_class, base=base)
    x = np.random.rand(N, Hh, Hh, 3).astype(F32)
    y = np.random.randint(0, n_class, N)
    Y = np.eye(n_class, dtype=F32)[y]

    # ---------- GPU 训练器，把同一套权重塞进去 ----------
    tr = TR.ResNet14(n_class=n_class, base=base, lr=0.001)
    print(f"  GPU 训练器参数个数: {tr.num_params():,}")
    print(f"  残差块计划: {[(n, c) for n, c, *_ in tr.plan]}")
    print()

    for name, d in tr.p.items():
        if name in P:
            d2 = ca.to_dev(P[name])
            tr.p[name] = d2
        else:
            print(f"  [警告] GPU 有、numpy 没有的参数: {name}")
    for k in P:
        if '_rm' in k or '_rv' in k:
            tr.stats[k] = ca.to_dev(P[k])
    for k in ['fc_w', 'fc_b']:
        tr.p[k] = ca.to_dev(P[k])

    # ---------- 前向 ----------
    print("[1] 前向（训练模式）")
    logits_ref, cache_ref = R.resnet_forward(x, P, training=True)
    z = logits_ref - logits_ref.max(axis=1, keepdims=True)
    e = np.exp(z)
    prob_ref = e / e.sum(axis=1, keepdims=True)

    prob_gpu, cache_gpu = tr.forward(x, training=True)
    check("概率 prob", prob_ref, prob_gpu, atol=1e-4)

    print("\n[2] BN 滑动统计量")
    ok_stat = True
    for k in P:
        if '_rm' in k or '_rv' in k:
            got = ca.to_host(tr.stats[k], P[k].shape)
            if not check(f"  {k}", P[k], got, atol=1e-5):
                ok_stat = False

    # ---------- 反向 ----------
    print("\n[3] 反向梯度")
    dlogits = (prob_ref - Y) / N
    grads_ref = R.resnet_backward(dlogits, P, cache_ref)

    # GPU 侧：backward_and_step 内部用 softmax 的概率算 dZ = (prob - y)/B，
    # 和上面 dlogits 完全一样，所以可以直接比
    tr.lr = 0.0   # 学习率设 0，Adam 就不会改权重，返回的是纯梯度
    grads_gpu = tr.backward_and_step(cache_gpu, Y)
    ca.sync()

    worst = 0.0
    scale_all = 0.0
    pairs = []
    for name, dg in grads_gpu.items():
        if name not in grads_ref:
            print(f"  [警告] numpy 里没有梯度: {name}")
            continue
        g = ca.to_host(dg, grads_ref[name].shape)
        pairs.append((name, grads_ref[name], g))
        scale_all = max(scale_all, float(np.abs(grads_ref[name]).max()))

    floor = max(scale_all * 1e-3, 1e-7)
    for name, ref, got in pairs:
        diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
        mx = float(diff.max())
        rel = mx / max(float(np.abs(ref).max()), floor)
        worst = max(worst, rel)
        tag = "[通过]" if rel < 5e-3 else "[失败]"
        print(f"  {tag} {name:16s} max|diff|={mx:.3e}  相对 {rel:.1e}")

    print("\n" + "=" * 70)
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"逐项检查: 通过 {n_ok}/{len(RESULTS)}")
    print(f"梯度最差相对误差: {worst:.3e}  {'[通过]' if worst < 5e-3 else '[失败]'}")
    print(f"总耗时 {time.time()-t0:.1f} 秒")

    if n_ok < len(RESULTS) or worst >= 5e-3:
        print("\n>>> 有失败项")
        sys.exit(1)
    print("\n>>> 全部通过")
    ca.free_all()


if __name__ == "__main__":
    main()
