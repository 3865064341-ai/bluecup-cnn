# -*- coding: utf-8 -*-
"""独立评测脚本（基础第 7 条）

直接运行即可，默认就是最终模型（ResNet-14 @128 + TTA，测试集 91.80%）：

python extra_test.py

启动演示界面：

python extra_test.py --demo

需要换模型或做对比实验时，再覆盖默认值：

python extra_test.py --size 64 --model butterfly_model_s64.npz     评测旧的 3 层模型
python extra_test.py --size 128 --model resnet14_s128.npz --no-tta 关掉测试时增强

test 目录要求 test/类别名/*.jpg
"""
import os
import csv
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
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 父目录（模块都在根目录）
import numpy as np
from PIL import Image

_ap = argparse.ArgumentParser()
_HERE = os.path.dirname(os.path.abspath(__file__))

_ap.add_argument("--size", type=int, default=128,
                 help="输入分辨率，必须和训练时一致（默认 128，对应最终模型）")
_ap.add_argument("--model",
                 default=os.path.join(_HERE, "models", "resnet14_s128.npz"),
                 help="模型文件路径（默认用 ResNet-14 最终模型）")
_ap.add_argument("--train-dir", default=os.path.join(_HERE, "butterfly", "train"),
                 help="训练集目录，只用来读类别名以确定顺序")
_ap.add_argument("--test-dir", default=os.path.join(_HERE, "butterfly", "test"))
_ap.add_argument("--out-dir", default=os.path.join(_HERE, "eval_out"))
_ap.add_argument("--demo", action="store_true", help="启动 gradio 演示界面")
_ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                 help="测试时增强：原图+水平翻转各算一次取平均（默认开，用 --no-tta 关闭）")
_args, _ = _ap.parse_known_args()   # 宽容模式：被 robust_test 等脚本 import 时忽略多余参数

IMG_SIZE   = _args.size
MODEL_PATH = _args.model
TRAIN_ROOT = _args.train_dir
TEST_ROOT  = _args.test_dir
OUT_DIR    = _args.out_dir
BATCH      = 128
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FC_IN      = 128
BN_EPS     = 1e-5

_CACHE = {}


def conv_forward(x, w, b, stride=1, pad=0):
    N, H, W, C = x.shape
    KH, KW, Cw, F = w.shape
    assert C == Cw, f"通道数不匹配: 输入 {C} vs 卷积核 {Cw}"
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    cols = np.zeros((N, OH, OW, KH, KW, C), dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            cols[:, i, j] = xp[:, i * stride:i * stride + KH,
                                  j * stride:j * stride + KW, :]
    cols = cols.reshape(N * OH * OW, KH * KW * C)
    out = cols @ w.reshape(KH * KW * C, F) + b
    return out.reshape(N, OH, OW, F).astype(np.float32)


def maxpool_forward(x, size=2, stride=2):
    N, H, W, C = x.shape
    OH = (H - size) // stride + 1
    OW = (W - size) // stride + 1
    out = np.zeros((N, OH, OW, C), dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            hs, ws = i * stride, j * stride
            out[:, i, j, :] = x[:, hs:hs + size, ws:ws + size, :].max(axis=(1, 2))
    return out


def relu(Z):
    return np.maximum(0, Z)


def bn_apply(z, W):
    if 'g1' not in W:                # 老模型没有 BN 参数
        return z
    return (z - W['rm1']) / np.sqrt(W['rv1'] + BN_EPS) * W['g1'] + W['be1']


def conv_features(x, W):
    o1 = conv_forward(x,  W['conv1_w'], W['conv1_b'], 1, 1)
    p1 = maxpool_forward(relu(o1), 2, 2)
    o2 = conv_forward(p1, W['conv2_w'], W['conv2_b'], 1, 1)
    p2 = maxpool_forward(relu(o2), 2, 2)
    o3 = conv_forward(p2, W['conv3_w'], W['conv3_b'], 1, 1)
    p3 = maxpool_forward(relu(o3), 2, 2)
    return p1, p2, p3


def model_n_conv(W):
    """模型用了几层卷积：新模型存了 n_conv，老模型没有就是 3 层"""
    return int(W['n_conv']) if 'n_conv' in W else 3


def conv_stack_output(x, W):
    """卷积栈的最终输出（3 层返回 pool(relu(conv3))；4 层再走一层 conv4）"""
    p1, p2, p3 = conv_features(x, W)
    if model_n_conv(W) == 4:
        o4 = conv_forward(p3, W['conv4_w'], W['conv4_b'], 1, 1)
        return maxpool_forward(relu(o4), 2, 2)
    return p3


def forward_all(x, W):
    p_last = conv_stack_output(x, W)
    gap = p_last.mean(axis=(1, 2))
    z1 = gap @ W['W1'] + W['b1']
    z1 = bn_apply(z1, W)
    a1 = relu(z1)
    z2 = a1 @ W['W2'] + W['b2']
    z2 = z2 - z2.max(axis=1, keepdims=True)
    e = np.exp(z2)
    return e / e.sum(axis=1, keepdims=True)


def forward_prob(x, W):
    """按架构分派，返回 (N, n_class) 的概率。"""
    if model_arch(W) == 'resnet14':
        import resnet14 as R
        logits, _ = R.resnet_forward(x, W, training=False)   # [注意] 必须是推理模式
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    return forward_all(x, W)


def predict_probs(x, W, tta=False):
    """预测概率。tta=True 时把「原图」和「水平翻转图」的概率取平均。

    为什么有效：卷积对翻转后的输入会给出不同的（但都合理的）判断，
    平均后能压低单次判断的偶然性。代价是推理时间翻倍。
    """
    p = forward_prob(x, W)
    if not tta:
        return p
    # 轴 2 是宽度方向。翻转后要保证内存连续，否则 im2col 的跨步视图会出错
    x_flip = np.ascontiguousarray(x[:, :, ::-1, :])
    p_flip = forward_prob(x_flip, W)
    return 0.5 * (p + p_flip)


def load_classes():
    if not os.path.isdir(TRAIN_ROOT):
        raise FileNotFoundError(f"找不到训练集目录: {TRAIN_ROOT}")
    return sorted(d for d in os.listdir(TRAIN_ROOT)
                  if os.path.isdir(os.path.join(TRAIN_ROOT, d)))


def load_model():
    if _CACHE.get('path') == MODEL_PATH:
        return _CACHE['W'], _CACHE['classes']
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型文件: {MODEL_PATH}")
    d = np.load(MODEL_PATH)
    W = {k: d[k].astype(np.float32) for k in d.files}

    # ---- 判断是哪种架构 ----
    # ResNet-14 的参数是 stem_w / s1b1_w1 / BN 的 g,be,rm,rv
    # 4 层卷积是 conv1_w..conv4_w / W1 / b1
    if 'stem_w' in W and 'fc_w' in W:
        arch = 'resnet14'
    elif 'conv3_w' in W:
        arch = 'conv'
        if W.get('n_conv', 3) == 4 and 'conv4_w' not in W:
            raise KeyError("模型标了 n_conv=4 但没有 conv4_w")
    else:
        raise KeyError("认不出模型结构：既没有 stem_w（ResNet）也没有 conv3_w（普通卷积）")

    if arch == 'conv' and W['W1'].shape[0] != FC_IN:
        raise ValueError(f"W1 形状 {W['W1'].shape}，期望首维 {FC_IN} —— 这是展平版本的旧模型")

    classes = load_classes()
    _CACHE.update(path=MODEL_PATH, W=W, classes=classes, arch=arch)
    return W, classes


def model_arch(W=None):
    """返回 'conv' 或 'resnet14'"""
    if W is None:
        W, _ = load_model()
    return 'resnet14' if ('stem_w' in W and 'fc_w' in W) else 'conv'


def load_test_set(classes):
    if not os.path.isdir(TEST_ROOT):
        raise FileNotFoundError(f"找不到测试集目录: {TEST_ROOT}")
    cls2idx = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for name in sorted(os.listdir(TEST_ROOT)):
        folder = os.path.join(TEST_ROOT, name)
        if not os.path.isdir(folder):
            continue
        if name not in cls2idx:
            print(f"  [注意] 跳过未知类别目录: {name}")
            continue
        for fn in sorted(os.listdir(folder)):
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(folder, fn))
                labels.append(cls2idx[name])
    return paths, np.array(labels, dtype=np.int64)


def read_batch(paths):
    xb = np.zeros((len(paths), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            xb[i] = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)),
                               dtype=np.float32) / 255.0
    return xb


def save_outputs(cm, prob, paths, y_true, y_pred, classes, top1):
    os.makedirs(OUT_DIR, exist_ok=True)

    p1 = os.path.join(OUT_DIR, "confusion_matrix.csv")
    with open(p1, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["真实\\预测"] + classes)
        for i, c in enumerate(classes):
            w.writerow([c] + cm[i].tolist())

    p2 = os.path.join(OUT_DIR, "predictions.csv")
    with open(p2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["序号", "图片", "真实类别", "预测类别", "置信度", "是否正确"])
        for i in range(len(paths)):
            w.writerow([i + 1, os.path.basename(paths[i]),
                        classes[y_true[i]], classes[y_pred[i]],
                        f"{prob[i, y_pred[i]]:.4f}",
                        "是" if y_pred[i] == y_true[i] else "否"])
    print(f"\n已保存: {p1}")
    print(f"已保存: {p2}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(f"混淆矩阵   Top-1 = {top1:.2%}")
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        png = os.path.join(OUT_DIR, "confusion_matrix.png")
        plt.savefig(png, dpi=140)
        plt.close(fig)
        print(f"已保存: {png}")
    except Exception as e:
        print(f"（热力图跳过：{e}）")


def main():
    t0 = time.time()
    print("=" * 78)
    print("独立评测脚本 —— 加载已训练参数，不重新训练（基础第 7 条）")
    print("=" * 78)
    print(f"模型: {MODEL_PATH}")

    W, classes = load_model()
    K = len(classes)
    print(f"参数 {len(W)} 个    类别 {K} 个    "
          f"{'含 BatchNorm' if 'g1' in W else '无 BatchNorm'}")

    paths, y_true = load_test_set(classes)
    n = len(paths)
    if n == 0:
        raise RuntimeError(f"{TEST_ROOT} 里没找到可评测的图片")
    print(f"测试图片: {n} 张")

    probs = []
    for s in range(0, n, BATCH):
        probs.append(predict_probs(read_batch(paths[s:s + BATCH]), W, _args.tta))
    prob = np.concatenate(probs, axis=0)
    y_pred = prob.argmax(axis=1)

    print("\n" + "=" * 78)
    print(f"逐张预测结果（共 {n} 张）")
    print("=" * 78)
    for i in range(n):
        mark = "[OK]" if y_pred[i] == y_true[i] else "[X] "
        print(f"[{i + 1:4d}/{n}] {mark}  {os.path.basename(paths[i]):32s} "
              f"预测={classes[y_pred[i]]:26s} "
              f"置信度={prob[i, y_pred[i]]:.4f}   "
              f"真实={classes[y_true[i]]}")

    top1 = float((y_pred == y_true).mean())
    print("\n" + "=" * 78)
    print(f"测试集准确率  Top-1 = {top1:.4f}   ({int(round(top1 * n))}/{n})")
    print("=" * 78)

    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    print(f"混淆矩阵（{K}×{K}，行=真实，列=预测，只打印非零项）")
    print("-" * 78)
    for i in range(K):
        nz = [(j, cm[i, j]) for j in range(K) if cm[i, j] > 0]
        if not nz:
            continue
        total = sum(v for _, v in nz)
        items = "  ".join(f"{classes[j]}:{v}" for j, v in nz)
        print(f"  真实 {classes[i]:26s} (共{total:3d}) → {items}")

    save_outputs(cm, prob, paths, y_true, y_pred, classes, top1)

    print(f"\n总耗时: {time.time() - t0:.1f} 秒")
    print("\n评测完成    （test 只推理这一次，不要再据此调参）")


# ==================== 演示界面（基础第 6 条）====================
def demo_predict(img):
    if img is None:
        return {}
    W, classes = load_model()
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    prob = predict_probs(x[None, ...], W, _args.tta)[0]
    top3 = np.argsort(prob)[::-1][:3]
    return {classes[i]: float(prob[i]) for i in top3}


def launch_demo():
    import gradio as gr
    W, classes = load_model()
    print("=" * 70)
    print("蝴蝶种类识别 · 演示界面（基础第 6 条）")
    print("=" * 70)
    print(f"模型: {MODEL_PATH}")
    print(f"类别数: {len(classes)}")
    gr.Interface(
        fn=demo_predict,
        inputs=gr.Image(type="pil", label="上传蝴蝶图片"),
        outputs=gr.Label(num_top_classes=3, label="预测结果（前 3 名及置信度）"),
        title="蝴蝶种类识别",
        description="上传一张蝴蝶照片，模型会给出最可能的 3 个种类及对应置信度",
    ).launch()


if __name__ == "__main__":
    print("=" * 78)
    print(f"输入分辨率: {IMG_SIZE}x{IMG_SIZE}")
    print(f"模型文件  : {MODEL_PATH}")
    try:
        _W, _ = load_model()
        _a = model_arch(_W)
        _name = 'ResNet-14（13 卷积 + 残差 + BN）' if _a == 'resnet14' else \
                f"{int(_W.get('n_conv', 3))} 层卷积"
        print(f"网络结构  : {_name}")
    except Exception as _e:
        print(f"网络结构  : 加载失败（{_e}）")
    print(f"测试时增强: {'开' if _args.tta else '关'}")
    if not os.path.isfile(MODEL_PATH):
        print()
        print("!" * 78)
        print(f"!! 错误：模型文件不存在 {MODEL_PATH}")
        print("!!       请确认模型文件和本脚本在同一目录，或用 --model 指定路径")
        print("!" * 78)
    print("=" * 78)
    print()

    if _args.demo:
        launch_demo()
    else:
        main()
        print()
        print("=" * 78)
        print(f"本次配置: size={IMG_SIZE}  model={os.path.basename(MODEL_PATH)}  "
              f"tta={'开' if _args.tta else '关'}")
        print("=" * 78)
