# -*- coding: utf-8 -*-
"""蝴蝶分类 —— 独立评测脚本（基础第 7 条）

直接加载训练好的模型，不重新训练。读入测试集图片，逐张输出预测类别，
最后打印准确率和混淆矩阵。

    python test.py

要换模型或数据，改下面「一、可调参数」里的常量就行。
"""
import os
import csv
import time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
#  一、可调参数 —— 答辩时改这里
# ============================================================================
_HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(_HERE, "models", "resnet14_s128.npz")   # 用哪个模型
TEST_DIR   = os.path.join(_HERE, "butterfly", "test")          # 用哪份数据
TRAIN_DIR  = os.path.join(_HERE, "butterfly", "train")         # 只用来读类别名
OUT_DIR    = os.path.join(_HERE, "eval_out")                   # 结果输出到哪
SIZE       = 128                                               # 必须和训练时一致
USE_TTA    = True                                              # 原图+水平翻转取平均
BATCH      = 128

os.makedirs(OUT_DIR, exist_ok=True)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _setup_cjk_font():
    """让 matplotlib 能显示中文。

    matplotlib 默认字体不含中文字形，中文会显示成方块（豆腐块）。
    这里不是只看字体名字，而是真的检查字体文件里有没有「混」字的字形 ——
    有些系统（比如 AutoDL 容器）字体列表里有名字像中文的字体，但实际没有中文字形。
    一个可用字体都找不到就返回 False，调用方改用英文标签。
    """
    from matplotlib import font_manager as fm
    from matplotlib.ft2font import FT2Font

    have = {f.name for f in fm.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                 'Noto Sans SC', 'WenQuanYi Zen Hei', 'WenQuanYi Micro Hei',
                 'Source Han Sans SC', 'PingFang SC', 'Heiti SC'):
        if name not in have:
            continue
        try:
            path = fm.findfont(name, fallback_to_default=False)
            if FT2Font(path).get_char_index(ord('混')) == 0:    # 0 = 没有这个字形
                continue
            plt.rcParams['font.sans-serif'] = [name]
            plt.rcParams['axes.unicode_minus'] = False
            return True
        except Exception:
            continue
    return False


HAS_CJK = _setup_cjk_font()
if not HAS_CJK:
    print("[注意] 系统里没找到中文字体，混淆矩阵图的中文标签会换成英文")


# ============================================================================
#  二、读模型，并且认出它是一代还是二代
# ============================================================================
def load_model():
    d = np.load(MODEL_PATH)
    W = {k: d[k].astype(np.float32) for k in d.files}

    if 'stem_w' in W and 'fc_w' in W:
        arch = 'resnet14'        # 二代：stem_w + 残差块 + BN
    elif 'conv3_w' in W:
        arch = 'conv'            # 一代：conv1_w..conv4_w
    else:
        raise KeyError("认不出模型结构：既没有 stem_w（ResNet）也没有 conv3_w（普通卷积）")
    return W, arch


def load_classes():
    return sorted(d for d in os.listdir(TRAIN_DIR)
                  if os.path.isdir(os.path.join(TRAIN_DIR, d)))


# ============================================================================
#  三、普通卷积版的前向（一代用）
# ============================================================================
def conv_forward(x, w, b, stride=1, pad=1):
    N, H, W, C = x.shape
    KH, KW, Cw, F = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    cols = np.empty((N * OH * OW, KH * KW * C), dtype=np.float32)
    k = 0
    for i in range(OH):
        for j in range(OW):
            patch = xp[:, i*stride:i*stride+KH, j*stride:j*stride+KW, :]
            cols[k:k+N] = patch.reshape(N, -1)
            k += N
    out = cols @ w.reshape(KH * KW * C, F) + b
    return out.reshape(N, OH, OW, F)


def maxpool_forward(x, size=2):
    N, H, W, C = x.shape
    return (x.reshape(N, H // size, size, W // size, size, C)
             .max(axis=(2, 4)))


def conv_stack_forward(x, W):
    """一代：4 层卷积，每层跟着 ReLU + 池化，最后全局平均池化"""
    n = int(W.get('n_conv', 4))
    for i in range(1, n + 1):
        x = np.maximum(0, conv_forward(x, W[f'conv{i}_w'], W[f'conv{i}_b']))
        x = maxpool_forward(x, 2)
    return x.mean(axis=(1, 2))              # 全局平均池化 -> (N, 128)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_probs(x, W, arch):
    """统一的预测入口：按架构分派"""
    if arch == 'resnet14':
        import resnet14
        logits, _ = resnet14.resnet_forward(x, W, training=False)   # 推理模式
        return softmax(logits)
    gap = conv_stack_forward(x, W)
    z1 = np.maximum(0, gap @ W['W1'] + W['b1'])
    return softmax(z1 @ W['W2'] + W['b2'])


# ============================================================================
#  四、读测试图
# ============================================================================
def read_batch(paths):
    out = np.empty((len(paths), SIZE, SIZE, 3), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            out[i] = np.asarray(im.convert("RGB").resize((SIZE, SIZE)),
                                dtype=np.float32) / 255.0
    return out


def scan_test(classes):
    cls2idx = {c: i for i, c in enumerate(classes)}
    paths, labels, skipped = [], [], 0
    for name in sorted(os.listdir(TEST_DIR)):
        folder = os.path.join(TEST_DIR, name)
        if not os.path.isdir(folder):
            continue
        if name not in cls2idx:
            skipped += 1
            continue
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(folder, fn))
                labels.append(cls2idx[name])
    return paths, np.array(labels), skipped


# ============================================================================
#  五、评测
# ============================================================================
def main():
    t0 = time.time()
    print("=" * 74)
    print("蝴蝶分类 —— 独立评测脚本")
    print("=" * 74)
    print(f"模型      : {MODEL_PATH}")
    print(f"数据      : {TEST_DIR}")
    print(f"输入尺寸  : {SIZE}x{SIZE}")
    print(f"测试时增强: {'开' if USE_TTA else '关'}")

    W, arch = load_model()
    n_conv = int(W.get('n_conv', 14 if arch == 'resnet14' else 4))
    print(f"网络结构  : {'ResNet-14（13 卷积 + 残差 + BN）' if arch == 'resnet14' else str(n_conv) + ' 层卷积'}")

    classes = load_classes()
    paths, y_true, skipped = scan_test(classes)
    if skipped:
        print(f"[注意] 有 {skipped} 个测试集子目录在训练集里找不到对应类别，已跳过")
    print(f"类别数    : {len(classes)}")
    print(f"测试图片  : {len(paths)} 张")
    print("=" * 74)

    # ---------- 逐批推理 ----------
    y_pred = np.zeros(len(paths), dtype=int)
    y_conf = np.zeros(len(paths), dtype=np.float32)
    t1 = time.time()
    for s in range(0, len(paths), BATCH):
        x = read_batch(paths[s:s+BATCH])
        p = predict_probs(x, W, arch)
        if USE_TTA:
            p_flip = predict_probs(np.ascontiguousarray(x[:, :, ::-1, :]), W, arch)
            p = 0.5 * (p + p_flip)
        y_pred[s:s+BATCH] = p.argmax(axis=1)
        y_conf[s:s+BATCH] = p.max(axis=1)

    acc = float((y_pred == y_true).mean())
    print(f"推理耗时  : {time.time()-t1:.1f} 秒")

    # ---------- 准确率 ----------
    print()
    print("=" * 74)
    print(f"测试集准确率  Top-1 = {acc:.4f}   ({int(round(acc*len(y_true)))}/{len(y_true)})")
    print("=" * 74)

    # ---------- 混淆矩阵 ----------
    cm = np.zeros((len(classes), len(classes)), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    print()
    print(f"混淆矩阵（{len(classes)}x{len(classes)}，行=真实，列=预测，只打印非零项）")
    for i, name in enumerate(classes):
        nz = [(classes[j], cm[i, j]) for j in range(len(classes)) if cm[i, j] > 0]
        print(f"  {name[:34]:36s} 共 {cm[i].sum():2d} 张: " +
              "  ".join(f"{n}({c})" for n, c in nz))

    # ---------- 写文件 ----------
    cm_csv = os.path.join(OUT_DIR, "confusion_matrix.csv")
    with open(cm_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["真实\\预测"] + classes)
        for i, name in enumerate(classes):
            w.writerow([name] + cm[i].tolist())

    pred_csv = os.path.join(OUT_DIR, "predictions.csv")
    with open(pred_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["序号", "图片", "真实类别", "预测类别", "置信度", "是否正确"])
        for i, path in enumerate(paths):
            w.writerow([i + 1, os.path.basename(path),
                        classes[y_true[i]], classes[y_pred[i]],
                        f"{y_conf[i]:.4f}", "是" if y_pred[i] == y_true[i] else "否"])

    # ---------- 混淆矩阵图 ----------
    png = os.path.join(OUT_DIR, "confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("预测类别" if HAS_CJK else "Predicted")
    ax.set_ylabel("真实类别" if HAS_CJK else "True")
    ax.set_title(("混淆矩阵" if HAS_CJK else "Confusion Matrix") +
                 f"   Top-1 = {acc:.2%}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(png, dpi=130)
    plt.close(fig)

    print()
    print(f"混淆矩阵 CSV : {cm_csv}")
    print(f"逐图预测 CSV : {pred_csv}")
    print(f"混淆矩阵图   : {png}")
    print(f"总耗时 {time.time()-t0:.1f} 秒")
    print()
    print("评测完成（test 只推理这一次，不要再据此调参）")


if __name__ == "__main__":
    main()
