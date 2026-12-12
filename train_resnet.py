# -*- coding: utf-8 -*-
"""ResNet-14 训练脚本（全 GPU）

python train_resnet.py --size 128 --epochs 60 --lr 0.001

和 Bluetraining.py 的区别：
  · 网络换成 ResNet-14（13 个卷积 + 残差 + BN）
  · 数据只做水平翻转（其他增强已验证有害）
  · 学习率按里程碑衰减（后期震荡的根治办法）
  · 权重衰减（抑制背答案）

只读 train/ 目录，验证集自己切 20%，**绝不碰 test/**。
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
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cuda_accel as ca
import gpu_resnet as GR

F32 = np.float32

_ap = argparse.ArgumentParser()
_ap.add_argument("--size", type=int, default=128)
_ap.add_argument("--epochs", type=int, default=60)
_ap.add_argument("--lr", type=float, default=0.001)
_ap.add_argument("--base", type=int, default=16, help="stem 通道数")
_ap.add_argument("--batch", type=int, default=64)
_ap.add_argument("--wd", type=float, default=0.0, help="权重衰减系数")
_ap.add_argument("--patience", type=int, default=999)
_ap.add_argument("--train-dir", default="/root/butterfly/train")
_ap.add_argument("--out-dir", default="/root/out")
_args, _ = _ap.parse_known_args()

IMG = _args.size
OUT = _args.out_dir
os.makedirs(OUT, exist_ok=True)
MODEL_OUT = os.path.join(OUT, "resnet14_s%d.npz" % IMG)
CURVE_OUT = os.path.join(OUT, "resnet14_curves_s%d.png" % IMG)


def load_data():
    """读图 + 划分。划分逻辑和 Bluetraining.py 完全一致（seed=42, 20%）"""
    root = _args.train_dir
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    X, y = [], []
    t0 = time.time()
    for ci, name in enumerate(classes):
        folder = os.path.join(root, name)
        for fn in os.listdir(folder):
            with Image.open(os.path.join(folder, fn)) as im:
                X.append(np.asarray(im.convert("RGB").resize((IMG, IMG)),
                                    dtype=F32) / 255.0)
            y.append(ci)
    X = np.array(X)
    y = np.array(y)
    print(f"全部数据: {X.shape}   读图 {time.time()-t0:.1f} 秒")

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    n_val = int(len(X) * 0.2)
    X_val, y_val = X[idx[:n_val]], y[idx[:n_val]]
    X_tr, y_tr = X[idx[n_val:]], y[idx[n_val:]]
    del X, y

    # 水平翻转扩充训练集（唯一验证过有效的增强，无损）
    X_tr = np.concatenate([X_tr, X_tr[:, :, ::-1, :]], axis=0)
    y_tr = np.concatenate([y_tr, y_tr], axis=0)
    print(f"训练集: {len(y_tr)}   验证集: {len(y_val)}")
    return X_tr, y_tr, X_val, y_val, classes


def main():
    t_start = time.time()
    print("=" * 70)
    print("ResNet-14 训练（13 卷积 + 残差 + BN）")
    print("=" * 70)

    X_tr, y_tr, X_val, y_val, classes = load_data()
    n_class = len(classes)

    tr = GR.GpuResNet14(n_class=n_class, base=_args.base, lr=_args.lr,
                        img_size=IMG, wd=_args.wd)
    n_par = tr.num_params()
    print(f"参数量: {n_par:,}")
    print(f"配置: lr={_args.lr}  batch={_args.batch}  epochs={_args.epochs}  "
          f"权重衰减={_args.wd}")
    print(f"显存池: {ca.stats()}")
    print()

    hist = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], sec=[])
    best_acc, best_state = 0.0, None
    best_loss, no_improve = float("inf"), 0
    rng = np.random.RandomState(0)
    T0 = time.time()

    # 学习率衰减里程碑：总轮数的 60% 和 85%
    mile1 = int(_args.epochs * 0.6)
    mile2 = int(_args.epochs * 0.85)

    for epoch in range(_args.epochs):
        te = time.time()

        # 学习率衰减
        if epoch == mile1:
            tr.lr *= 0.2
            print(f"  >>> 第{epoch+1}轮：学习率降到 {tr.lr:.6f}")
        if epoch == mile2:
            tr.lr *= 0.2
            print(f"  >>> 第{epoch+1}轮：学习率降到 {tr.lr:.6f}")

        perm = rng.permutation(len(y_tr))
        tot_loss, correct, total = 0.0, 0, 0

        for s in range(0, len(y_tr), _args.batch):
            bi = perm[s:s + _args.batch]
            xb, yb = X_tr[bi], y_tr[bi]
            B = len(yb)

            prob, cache = tr.forward(xb, training=True)
            yh = np.eye(n_class, dtype=F32)[yb]
            loss = float(-np.sum(yh * np.log(prob + 1e-7)) / B)

            grads = tr.backward_and_step(cache, yh, apply=False, return_grads=True)
            tr.apply_adam(grads)

            tot_loss += loss * B
            correct += int((prob.argmax(axis=1) == yb).sum())
            total += B

        train_loss, train_acc = tot_loss / total, correct / total

        # ---- 验证（推理模式，用滑动平均统计量）----
        v_loss, v_ok = 0.0, 0
        for s in range(0, len(y_val), 128):
            xb, yb = X_val[s:s + 128], y_val[s:s + 128]
            prob, _ = tr.forward(xb, training=False)
            yh = np.eye(n_class, dtype=F32)[yb]
            # 注意：这里已经是对整个 batch 求和了，不要再乘 batch size
            v_loss += float(-np.sum(yh * np.log(prob + 1e-7)))
            v_ok += int((prob.argmax(axis=1) == yb).sum())
        val_loss, val_acc = v_loss / len(y_val), v_ok / len(y_val)

        sec = time.time() - te
        hist['train_loss'].append(train_loss); hist['train_acc'].append(train_acc)
        hist['val_loss'].append(val_loss);     hist['val_acc'].append(val_acc)
        hist['sec'].append(sec)

        mark = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = tr.pull()
            mark = "  <- 新最好"
        if val_loss < best_loss * 0.995:
            best_loss, no_improve = val_loss, 0
        else:
            no_improve += 1

        print(f"epoch {epoch+1:3d}/{_args.epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"耗时={sec:.1f}s{mark}")

        if no_improve >= _args.patience:
            print(f"\n>>> 早停：连续 {_args.patience} 轮 val_loss 没实质下降")
            break

    print()
    print(f"最佳 val_acc = {best_acc:.4f}")
    print(f"训练总耗时 = {time.time()-T0:.1f} 秒（{len(hist['sec'])} 轮，"
          f"平均 {np.mean(hist['sec']):.1f} 秒/轮）")

    # ---- 保存 ----
    if best_state is not None:
        np.savez(MODEL_OUT, **{k: v for k, v in best_state.items()})
        print(f"模型已保存: {MODEL_OUT}")
        # 把最好的权重写回训练器，保证曲线和模型对应
        for k, v in best_state.items():
            if k in tr.p:
                tr.p[k] = ca.to_dev(v)
    else:
        print("[警告] 没有比初始更好的轮次，未保存")

    # ---- 曲线 ----
    n = len(hist['sec'])
    xs = range(1, n + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(xs, hist['train_loss'], label='train')
    ax[0].plot(xs, hist['val_loss'], label='val')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss')
    ax[0].set_title('ResNet-14 loss'); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(xs, hist['train_acc'], label='train')
    ax[1].plot(xs, hist['val_acc'], label='val')
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('accuracy')
    ax[1].set_title('ResNet-14 accuracy'); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(CURVE_OUT, dpi=140)
    plt.close(fig)
    print(f"曲线已保存: {CURVE_OUT}")
    print(f"总耗时 {time.time()-t_start:.1f} 秒")


if __name__ == "__main__":
    main()
