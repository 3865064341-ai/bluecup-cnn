# -*- coding: utf-8 -*-
"""鲁棒性测试（进阶第 2 条）

python robust_test.py
python robust_test.py --model D:\Pythoncode\butterfly_modelbeifen.npz

用验证集不用 test：test 只允许推理一次，这里要推理 11 遍。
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
import csv
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 父目录（模块都在根目录）
import extra_test as E


def load_val_split():
    """复现训练时的验证集划分：同顺序 + seed=42 + 20%"""
    classes = E.load_classes()
    paths, labels = [], []
    for ci, name in enumerate(classes):
        folder = os.path.join(E.TRAIN_ROOT, name)
        for fn in os.listdir(folder):          # 训练脚本不排序，这里也不能排
            paths.append(os.path.join(folder, fn))
            labels.append(ci)
    labels = np.array(labels, dtype=np.int64)

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(paths))
    n_val = int(len(paths) * 0.2)
    val_idx = idx[:n_val]

    print(f"  全部训练图片 {len(paths)} 张，验证集 {n_val} 张")
    X = np.empty((n_val, E.IMG_SIZE, E.IMG_SIZE, 3), dtype=np.float32)
    for k, i in enumerate(val_idx):
        img = Image.open(paths[i]).convert("RGB").resize((E.IMG_SIZE, E.IMG_SIZE))
        X[k] = np.asarray(img, dtype=np.float32) / 255.0
    return X, labels[val_idx]


def pert_noise(x, s):
    return np.clip(x + np.random.randn(*x.shape).astype(np.float32) * s, 0, 1)


def pert_blur(x, k):
    """k×k 次平移相加再除以 k²，不用现成卷积函数"""
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
    acc = np.zeros_like(x)
    for dy in range(k):
        for dx in range(k):
            acc += xp[:, dy:dy + x.shape[1], dx:dx + x.shape[2], :]
    return acc / float(k * k)


def pert_bright(x, f):
    return np.clip(x * f, 0, 1)


def pert_gray(x):
    """ITU-R BT.601 亮度，再复制成 3 通道"""
    g = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    return np.repeat(g[..., None], 3, axis=3).astype(np.float32)


def cosine(a, b):
    """逐图余弦相似度。a,b 形状 (B, 任意维)"""
    a = a.reshape(len(a), -1)
    b = b.reshape(len(b), -1)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / (na * nb + 1e-12)


def run(X, y, W):
    """返回 [(名称, 准确率, [conv1余弦, conv2余弦, conv3余弦])]"""
    N = len(y)
    cases = [
        ("干净（基线）     ", lambda x: x, True),
        ("噪声 σ=0.05      ", lambda x: pert_noise(x, 0.05), False),
        ("噪声 σ=0.10      ", lambda x: pert_noise(x, 0.10), False),
        ("噪声 σ=0.20      ", lambda x: pert_noise(x, 0.20), False),
        ("模糊 k=3         ", lambda x: pert_blur(x, 3), False),
        ("模糊 k=5         ", lambda x: pert_blur(x, 5), False),
        ("亮度 ×0.5（欠曝）", lambda x: pert_bright(x, 0.5), False),
        ("亮度 ×0.7        ", lambda x: pert_bright(x, 0.7), False),
        ("亮度 ×1.3        ", lambda x: pert_bright(x, 1.3), False),
        ("亮度 ×1.5（过曝）", lambda x: pert_bright(x, 1.5), False),
        ("转灰度           ", lambda x: pert_gray(x), False),
    ]

    # 干净数据的三层特征，作为对比基准
    ref = [[], [], []]
    for s in range(0, N, E.BATCH):
        feats = E.conv_features(X[s:s + E.BATCH], W)
        for L in range(3):
            ref[L].append(feats[L].reshape(len(feats[L]), -1))
    ref = [np.concatenate(f, axis=0) for f in ref]

    out = []
    for name, fn, is_clean in cases:
        probs, cos_sum = [], np.zeros(3)
        for s in range(0, N, E.BATCH):
            xb = fn(X[s:s + E.BATCH])
            probs.append(E.forward_all(xb, W))
            if is_clean:
                cos_sum += len(xb)                     # 自己比自己，余弦恒为 1
                continue
            feats = E.conv_features(xb, W)
            for L in range(3):
                f = feats[L].reshape(len(feats[L]), -1)
                cos_sum[L] += cosine(ref[L][s:s + E.BATCH], f).sum()
        acc = float((np.concatenate(probs).argmax(1) == y).mean())
        out.append((name, acc, cos_sum / N))
        print(f"  {name} 准确率 {acc:.4f}  ({acc - out[0][1]:+.4f})")
    return out


def report(results):
    base = results[0][1]
    print("\n" + "=" * 76)
    print(f"{'扰动':<20}{'准确率':>9}{'变化':>9}{'下降':>9}"
          f"{'conv1':>8}{'conv2':>8}{'conv3':>8}{'最敏感':>8}")
    print("-" * 76)
    for name, acc, cos in results:
        tag = "" if name.startswith("干净") else f"conv{int(np.argmin(cos)) + 1}"
        print(f"{name:<20}{acc:>9.4f}{acc - base:>+9.4f}"
              f"{(acc - base) / base * 100:>+8.1f}%"
              f"{cos[0]:>8.4f}{cos[1]:>8.4f}{cos[2]:>8.4f}{tag:>8}")
    print("-" * 76)

    dev = np.mean([1.0 - r[2] for r in results[1:]], axis=0)
    order = np.argsort(-dev)
    print(f"平均特征偏离(1-余弦): conv1={dev[0]:.4f}  conv2={dev[1]:.4f}  conv3={dev[2]:.4f}")
    print(f"→ 最敏感 conv{order[0] + 1}，最稳 conv{order[2] + 1}")
    worst = min(results[1:], key=lambda r: r[1])
    print(f"→ 最致命扰动: {worst[0].strip()}（准确率 {worst[1]:.4f}）")

    os.makedirs(E.OUT_DIR, exist_ok=True)
    path = os.path.join(E.OUT_DIR, "robustness.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["扰动", "准确率", "相对基线变化", "cos_conv1", "cos_conv2", "cos_conv3"])
        for name, acc, cos in results:
            w.writerow([name.strip(), f"{acc:.4f}", f"{acc - base:+.4f}",
                        f"{cos[0]:.4f}", f"{cos[1]:.4f}", f"{cos[2]:.4f}"])
    print(f"\nCSV: {path}")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    names = [r[0].strip() for r in results]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].barh(range(len(names)), [r[1] for r in results], color="#4C78A8")
    ax[0].set_yticks(range(len(names)))
    ax[0].set_yticklabels(names, fontsize=8)
    ax[0].axvline(results[0][1], color="red", ls="--", lw=1)
    ax[0].set_xlabel("准确率")
    ax[0].set_title("各扰动下的准确率")
    im = ax[1].imshow(np.array([r[2] for r in results]).T,
                      cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax[1].set_yticks([0, 1, 2])
    ax[1].set_yticklabels(["conv1", "conv2", "conv3"])
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax[1].set_title("各层特征图余弦相似度")
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    plt.tight_layout()
    p = os.path.join(E.OUT_DIR, "robustness.png")
    plt.savefig(p, dpi=140)
    plt.close(fig)
    print(f"图: {p}")


def main():
    t0 = time.time()
    print("=" * 76)
    print("鲁棒性测试（进阶第 2 条）  数据集：验证集")
    print("=" * 76)
    np.random.seed(42)                  # 噪声随机，固定种子保证可复现
    W, _ = E.load_model()
    X, y = load_val_split()
    print(f"  验证集 {len(y)} 张\n")
    res = run(X, y, W)
    report(res)
    plot(res)
    print(f"\n耗时: {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    if "--model" in sys.argv:
        i = sys.argv.index("--model")
        if i + 1 < len(sys.argv):
            E.MODEL_PATH = sys.argv[i + 1]
    main()
