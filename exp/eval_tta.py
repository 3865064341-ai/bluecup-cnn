# -*- coding: utf-8 -*-
"""在验证集上对比「不用 TTA」和「用 TTA」的准确率

⚠️ 只用验证集（从 train/ 切出的 20%），绝不碰 test/。

python eval_tta.py --size 128 --model /root/out/butterfly_model_s128.npz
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
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 父目录
sys.path.insert(0, HERE)
import extra_test as E


def load_val_split():
    """复现 Bluetraining.py 的验证集切分（同顺序 + seed=42 + 20%）"""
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

    print(f"  全部训练图 {len(paths)} 张 -> 验证集 {n_val} 张")
    X = np.empty((n_val, E.IMG_SIZE, E.IMG_SIZE, 3), dtype=np.float32)
    for k, i in enumerate(val_idx):
        with Image.open(paths[i]) as im:
            X[k] = np.asarray(im.convert("RGB").resize((E.IMG_SIZE, E.IMG_SIZE)),
                              dtype=np.float32) / 255.0
    return X, labels[val_idx]


def main():
    t0 = time.time()
    print("=" * 66)
    print("测试时增强（TTA）对比 —— 验证集")
    print("=" * 66)
    W, _ = E.load_model()
    print(f"  模型: {E.MODEL_PATH}")
    print(f"  卷积层数: {E.model_n_conv(W)}")
    print()

    X, y = load_val_split()
    N = len(y)
    print()

    def evaluate(tta):
        ok = 0
        for s in range(0, N, E.BATCH):
            xb = X[s:s + E.BATCH]
            p = E.predict_probs(xb, W, tta)
            ok += int((p.argmax(axis=1) == y[s:s + E.BATCH]).sum())
        return ok / N

    t1 = time.time()
    acc_plain = evaluate(False)
    t_plain = time.time() - t1

    t1 = time.time()
    acc_tta = evaluate(True)
    t_tta = time.time() - t1

    print("=" * 66)
    print("结果")
    print("=" * 66)
    print(f"  不用 TTA : {acc_plain:.4f}   （耗时 {t_plain:.1f} 秒）")
    print(f"  用   TTA : {acc_tta:.4f}   （耗时 {t_tta:.1f} 秒）")
    print(f"  差值     : {acc_tta - acc_plain:+.4f}  "
          f"（{(acc_tta - acc_plain) * 100:+.2f} 个百分点）")
    print()
    if acc_tta > acc_plain:
        print("  -> TTA 有效，最终评测建议加上 --tta")
    elif acc_tta < acc_plain:
        print("  -> TTA 反而变差，不要用")
    else:
        print("  -> 没有变化")
    print(f"\n总耗时 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
