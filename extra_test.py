import os
import csv
import sys
import time
import numpy as np
from PIL import Image

# ==================== 配置区 ====================
MODEL_PATH = r"D:\Pythoncode\butterfly_model.npz"      # 训练好的权重
TRAIN_ROOT = r"D:\Pythoncode\butterfly\train"          # 用来确定类别顺序
TEST_ROOT  = r"D:\Pythoncode\butterfly\test"           # 待评测的测试集
OUT_DIR    = r"D:\Pythoncode\eval_out"                 # 输出目录
IMG_SIZE   = 64                                        # 必须和训练时一致
BATCH      = 128                                       # 推理批大小

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FC_IN    = 128                                         # ← 新增：GAP 之后的维度


# ==============================================================
#  一、网络前向（三层卷积 + ReLU + GAP，与训练脚本一致）
# ==============================================================
def conv_forward(x, w, b, stride=1, pad=0):
    """x: (N,H,W,C)  w: (KH,KW,C,F)  b: (F,)  ->  (N,OH,OW,F)"""
    N, H, W, C = x.shape
    KH, KW, Cw, F = w.shape
    assert C == Cw, f"通道数不匹配: 输入 {C} vs 卷积核 {Cw}"

    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x

    Hp, Wp = xp.shape[1], xp.shape[2]
    OH = (Hp - KH) // stride + 1
    OW = (Wp - KW) // stride + 1

    cols = np.zeros((N, OH, OW, KH, KW, C), dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            cols[:, i, j] = xp[:, i * stride:i * stride + KH,
                                  j * stride:j * stride + KW, :]
    cols = cols.reshape(N * OH * OW, KH * KW * C)
    out = cols @ w.reshape(KH * KW * C, F) + b
    return out.reshape(N, OH, OW, F).astype(np.float32)


def maxpool_forward(x, size=2, stride=2):
    """x: (N,H,W,C) -> (N,OH,OW,C)  通道数不变"""
    N, H, W, C = x.shape
    OH = (H - size) // stride + 1
    OW = (W - size) // stride + 1
    out = np.zeros((N, OH, OW, C), dtype=np.float32)
    for i in range(OH):
        for j in range(OW):
            hs, ws = i * stride, j * stride
            out[:, i, j, :] = x[:, hs:hs + size, ws:ws + size, :].max(axis=(1, 2))
    return out


def relu(Z):                                    # ← 新增
    """ReLU 激活：负数归零。和训练脚本同名同义"""
    return np.maximum(0, Z)


def forward_all(x, W):
    """
    x: (B, 64, 64, 3) -> (B, K) 概率
    形状链：64 →64→ 32 →32→ 16 →16→ 8，GAP 后 flat 维度 = 128
    """
    o1 = conv_forward(x,  W['conv1_w'], W['conv1_b'], 1, 1)   # (B,64,64, 32)
    p1 = maxpool_forward(relu(o1), 2, 2)                      # ← 加 relu
    o2 = conv_forward(p1, W['conv2_w'], W['conv2_b'], 1, 1)   # (B,32,32, 64)
    p2 = maxpool_forward(relu(o2), 2, 2)                      # ← 加 relu
    o3 = conv_forward(p2, W['conv3_w'], W['conv3_b'], 1, 1)   # (B,16,16,128)
    p3 = maxpool_forward(relu(o3), 2, 2)                      # ← 加 relu

    gap = p3.mean(axis=(1, 2))                                # ← GAP 代替 reshape

    z1 = gap @ W['W1'] + W['b1']
    a1 = relu(z1)                                             # ← 统一用 relu
    z2 = a1 @ W['W2'] + W['b2']

    z2 = z2 - z2.max(axis=1, keepdims=True)
    e = np.exp(z2)
    return e / e.sum(axis=1, keepdims=True)


# ==============================================================
#  二、类别与测试集扫描
# ==============================================================
def load_classes():
    if not os.path.isdir(TRAIN_ROOT):
        raise FileNotFoundError(f"找不到训练集目录: {TRAIN_ROOT}")
    return sorted(d for d in os.listdir(TRAIN_ROOT)
                  if os.path.isdir(os.path.join(TRAIN_ROOT, d)))


def scan_test(classes):
    """
    自动识别两种布局：
      A. test/类别名/图片.jpg        -> 返回 'folder'
      B. test/类别名_001.jpg（平铺） -> 返回 'name'
    """
    if not os.path.isdir(TEST_ROOT):
        raise FileNotFoundError(f"找不到测试集目录: {TEST_ROOT}")

    cls2idx = {c: i for i, c in enumerate(classes)}
    items = os.listdir(TEST_ROOT)
    subdirs = [d for d in items if os.path.isdir(os.path.join(TEST_ROOT, d))]

    paths, y_true = [], []

    # ---------- 布局 A：按类别分文件夹 ----------
    if subdirs:
        unknown = [d for d in subdirs if d not in cls2idx]
        if unknown:
            raise ValueError(f"test 里出现训练时没有的类别: {unknown[:5]}")
        for cname in classes:
            folder = os.path.join(TEST_ROOT, cname)
            if not os.path.isdir(folder):
                continue
            for fn in sorted(os.listdir(folder)):
                if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                    paths.append(os.path.join(folder, fn))
                    y_true.append(cls2idx[cname])
        return paths, np.array(y_true, dtype=np.int64), "folder"

    # ---------- 布局 B：平铺，文件名以类别名开头 ----------
    for fn in sorted(items):
        if os.path.splitext(fn)[1].lower() not in IMG_EXTS:
            continue
        stem = os.path.splitext(fn)[0]
        hit = next((c for c in classes if stem.startswith(c)), None)
        if hit is None:
            print(f"  [跳过] 无法从文件名判断类别: {fn}")
            continue
        paths.append(os.path.join(TEST_ROOT, fn))
        y_true.append(cls2idx[hit])

    return paths, np.array(y_true, dtype=np.int64), "name"


# ==============================================================
#  三、混淆矩阵打印
# ==============================================================
def print_confusion_matrix(cm, classes):
    K = len(classes)
    print("\n" + "=" * 78)
    print("混淆矩阵（行 = 真实类别，列 = 预测类别，数字 = 图片张数）")
    print("=" * 78)

    print("类别编号对照：")
    for i, c in enumerate(classes):
        print(f"  {i:3d}  {c}")

    print("\n列号：" + "".join(f"{j:4d}" for j in range(K)))
    print("      " + "-" * (4 * K))
    for i in range(K):
        print(f"{i:3d} | " + "".join(f"{v:4d}" for v in cm[i]) + f"   {classes[i]}")

    print("\n对角线（每类正确张数 / 该类总张数）：")
    for i, c in enumerate(classes):
        total = int(cm[i].sum())
        right = int(cm[i, i])
        acc = right / total if total else 0.0
        bar = "█" * int(acc * 24)
        print(f"  {i:3d}  {c:26s} {right:4d}/{total:<4d} = {acc:6.2%}  {bar}")


# ==============================================================
#  四、模型加载（评测和演示共用）
# ==============================================================
_MODEL   = None
_CLASSES = None


def load_model():
    """加载权重和类别（带缓存，只读一次磁盘）"""
    global _MODEL, _CLASSES
    if _MODEL is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(f"找不到模型文件: {MODEL_PATH}")
        d = np.load(MODEL_PATH)
        W = {k: d[k].astype(np.float32) for k in d.files}

        # ---- 检查 1：必须有三层卷积 ----
        if 'conv3_w' not in W:
            raise KeyError(
                "模型里没有 conv3_w —— 这是「两层」的旧模型，"
                "请用三层版本的训练脚本重新训练后再评测/演示"
            )

        # ---- 检查 2：必须是 GAP 版（W1 的首维 = 128）----
        if W['W1'].shape[0] != FC_IN:                      # ← 新增
            raise ValueError(
                f"W1 形状是 {W['W1'].shape}，期望首维 {FC_IN}。\n"
                "这是旧的「展平(flatten)」模型，前向会用 8192 维，\n"
                "请用 GAP 版本的训练脚本重新训练后再评测/演示"
            )

        _MODEL = W
        _CLASSES = load_classes()
    return _MODEL, _CLASSES


# ==============================================================
#  五、主流程：评测（第 7 条）
# ==============================================================
def main():
    t_start = time.time()

    print("=" * 78)
    print("独立评测脚本 —— 加载已训练参数，不重新训练")
    print("=" * 78)

    # ---------- ① 加载权重 ----------
    W, classes = load_model()
    print(f"模型: {MODEL_PATH}")
    for k in sorted(W):
        print(f"  {k:10s} {str(W[k].shape):22s} std = {W[k].std():.4f}")

    # ---------- ② 类别 ----------
    K = len(classes)
    print(f"\n类别数: {K}")

    # ---------- ③ 扫描 test ----------
    paths, y_true, layout = scan_test(classes)
    n = len(paths)
    if n == 0:
        raise RuntimeError(f"{TEST_ROOT} 里没找到可评测的图片")
    print(f"测试图片: {n} 张    布局: {layout}")

    # ---------- ④ 分批推理 ----------
    print("\n开始推理……")
    probs = []
    for s in range(0, n, BATCH):
        batch = paths[s:s + BATCH]
        xb = np.zeros((len(batch), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        for i, p in enumerate(batch):
            with Image.open(p) as im:
                im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                xb[i] = np.asarray(im, dtype=np.float32) / 255.0
        probs.append(forward_all(xb, W))
        print(f"  已处理 {min(s + BATCH, n)}/{n}")

    prob = np.concatenate(probs, axis=0)
    y_pred = prob.argmax(axis=1)

    # ---------- ⑤ 逐张输出预测类别 ----------
    print("\n" + "=" * 78)
    print(f"逐张预测结果（共 {n} 张）")
    print("=" * 78)
    for i in range(n):
        mark = "✓" if y_pred[i] == y_true[i] else "✗"
        print(f"[{i + 1:4d}/{n}] {mark}  {os.path.basename(paths[i]):34s} "
              f"预测 = {classes[y_pred[i]]:26s} "
              f"置信度 = {prob[i, y_pred[i]]:.4f}   "
              f"真实 = {classes[y_true[i]]}")

    # ---------- ⑥ 准确率 ----------
    top1 = (y_pred == y_true).mean()
    k = min(3, K)
    topk_idx = np.argsort(prob, axis=1)[:, -k:]
    topk = np.mean([y_true[i] in topk_idx[i] for i in range(n)])

    print("\n" + "=" * 78)
    print("测试集准确率")
    print(f"  Top-1 = {top1:.4f}   ({int(round(top1 * n))}/{n})")
    print(f"  Top-{k} = {topk:.4f}   ({int(round(topk * n))}/{n})")
    print("=" * 78)

    # ---------- ⑦ 混淆矩阵 ----------
    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    print_confusion_matrix(cm, classes)

    # ---------- ⑧ 最容易被混淆的类别对 ----------
    print("\n最容易混淆的 10 对（真实 → 被误判为）：")
    pairs = [(cm[i, j], classes[i], classes[j])
             for i in range(K) for j in range(K) if i != j and cm[i, j] > 0]
    for cnt, a, b in sorted(pairs, reverse=True)[:10]:
        print(f"  {a:26s} → {b:26s}  {cnt} 次")

    # ---------- ⑨ 保存结果 ----------
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(OUT_DIR, "confusion_matrix.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w_ = csv.writer(f)
        w_.writerow(["真实\\预测"] + classes)
        for i, c in enumerate(classes):
            w_.writerow([c] + cm[i].tolist())

    with open(os.path.join(OUT_DIR, "predictions.csv"), "w",
              newline="", encoding="utf-8-sig") as f:
        w_ = csv.writer(f)
        w_.writerow(["序号", "图片", "真实类别", "预测类别", "置信度", "是否正确",
                     "第2名", "第2名置信度", "第3名", "第3名置信度"])
        for i in range(n):
            order = np.argsort(prob[i])[::-1]
            w_.writerow([
                i + 1,
                os.path.basename(paths[i]),
                classes[y_true[i]],
                classes[y_pred[i]],
                f"{prob[i, y_pred[i]]:.4f}",
                "是" if y_pred[i] == y_true[i] else "否",
                classes[order[1]] if K > 1 else "",
                f"{prob[i, order[1]]:.4f}" if K > 1 else "",
                classes[order[2]] if K > 2 else "",
                f"{prob[i, order[2]]:.4f}" if K > 2 else "",
            ])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import rcParams
        rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(f"混淆矩阵   Top-1 = {top1:.2%}   Top-{k} = {topk:.2%}")
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        png = os.path.join(OUT_DIR, "confusion_matrix.png")
        plt.savefig(png, dpi=140)
        plt.close(fig)
        print(f"\n混淆矩阵图已保存: {png}")
    except Exception as e:
        print(f"\n（热力图跳过：{e}）")

    print(f"\n输出目录: {OUT_DIR}")
    print("  predictions.csv          逐张预测明细（含前 3 名）")
    print("  confusion_matrix.csv     K×K 混淆矩阵")
    print("  confusion_matrix.png     混淆矩阵热力图")
    print(f"\n总耗时: {time.time() - t_start:.1f} 秒")
    print("\n评测完成 ✅   （test 只推理这一次，不要再据此调参）")


# ==============================================================
#  六、演示界面（第 6 条）
# ==============================================================
def demo_predict(img):
    """gradio 回调：一张 PIL 图片 -> 前 3 名 {类别: 置信度}"""
    if img is None:
        return {}

    W, classes = load_model()

    # 预处理必须和训练逐字一致
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = x[None, ...]                       # (1, 64, 64, 3)

    prob = forward_all(x, W)[0]            # (K,)

    top3 = np.argsort(prob)[::-1][:3]
    return {classes[i]: float(prob[i]) for i in top3}


def launch_demo():
    """启动 gradio 界面"""
    import gradio as gr

    print("=" * 78)
    print("蝴蝶种类识别 · 演示界面")
    print("=" * 78)

    W, classes = load_model()
    print(f"模型: {MODEL_PATH}")
    print(f"类别数: {len(classes)}")

    demo = gr.Interface(
        fn=demo_predict,
        inputs=gr.Image(type="pil", label="上传蝴蝶图片"),
        outputs=gr.Label(num_top_classes=3, label="预测结果（前 3 名及置信度）"),
        title="蝴蝶种类识别",
        description="上传一张蝴蝶照片，模型会给出最可能的 3 个种类及对应置信度",
    )
    demo.launch()


# ==============================================================
#  入口
# ==============================================================
if __name__ == "__main__":
    if "--demo" in sys.argv:
        launch_demo()
    else:
        main()