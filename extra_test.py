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


BN_EPS = 1e-5        # 必须和训练脚本里的 BN_EPS 一致


def bn_apply(z, W):
    """推理模式的 BatchNorm：用训练中累积的滑动平均，不用当前批的统计量。
    ⚠️ 老模型没有 BN 参数（g1/be1/rm1/rv1），此时直接返回 z，保持向后兼容。"""
    if 'g1' not in W:
        return z
    return (z - W['rm1']) / np.sqrt(W['rv1'] + BN_EPS) * W['g1'] + W['be1']


def conv_features(x, W):
    """只跑到第三层池化为止，返回三层的特征图（给鲁棒性分析用）"""
    o1 = conv_forward(x,  W['conv1_w'], W['conv1_b'], 1, 1)
    p1 = maxpool_forward(relu(o1), 2, 2)
    o2 = conv_forward(p1, W['conv2_w'], W['conv2_b'], 1, 1)
    p2 = maxpool_forward(relu(o2), 2, 2)
    o3 = conv_forward(p2, W['conv3_w'], W['conv3_b'], 1, 1)
    p3 = maxpool_forward(relu(o3), 2, 2)
    return p1, p2, p3


def forward_all(x, W):
    """
    x: (B, 64, 64, 3) -> (B, K) 概率
    形状链：64 →64→ 32 →32→ 16 →16→ 8，GAP 后 flat 维度 = 128
    """
    _, _, p3 = conv_features(x, W)

    gap = p3.mean(axis=(1, 2))                                # ← GAP 代替 reshape

    z1 = gap @ W['W1'] + W['b1']
    z1 = bn_apply(z1, W)                                      # ← 新增：BatchNorm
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
#  七、鲁棒性测试（进阶第 2 条）
# ==============================================================
# ⚠️ 为什么用验证集而不是 test：
#   规则第 4 条「test 只允许推理一次」。这里要对 11 种扰动各推理一遍，
#   如果都用 test，就等于对 test 推理了 11 次，违反规则。
#   验证集本来就是用来调参和分析的，用在这里完全合规。

def build_index():
    """按和训练脚本完全相同的顺序列出所有训练图片（不解码，只列路径）
    训练脚本里是 for fn in os.listdir(folder)，不排序 —— 这里必须保持一致，
    否则验证集划分会和训练时对不上。"""
    classes = load_classes()
    paths, labels = [], []
    for ci, name in enumerate(classes):
        folder = os.path.join(TRAIN_ROOT, name)
        for fn in os.listdir(folder):
            paths.append(os.path.join(folder, fn))
            labels.append(ci)
    return classes, paths, np.array(labels, dtype=np.int64)


def load_val_split():
    """复现训练时的验证集：同一份路径列表 + 同一个 seed=42 + 同样的 20%"""
    classes, paths, labels = build_index()
    rng = np.random.RandomState(42)                 # 必须和训练脚本一致
    idx = rng.permutation(len(paths))
    n_val = int(len(paths) * 0.2)
    val_idx = idx[:n_val]

    print(f"  全部训练图片: {len(paths)} 张，验证集占 20% = {n_val} 张")
    print(f"  正在解码验证集图片 …")
    X = np.empty((n_val, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    for k, i in enumerate(val_idx):
        img = Image.open(paths[i]).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        X[k] = np.asarray(img, dtype=np.float32) / 255.0
        if (k + 1) % 500 == 0:
            print(f"    {k + 1}/{n_val}")
    y = labels[val_idx]
    return X, y


# ---------- 四种扰动（全部自己实现，不依赖 scipy）----------
def pert_noise(x, sigma):
    """高斯噪声：模拟传感器噪声 / 弱光拍摄"""
    noise = np.random.randn(*x.shape).astype(np.float32) * sigma
    return np.clip(x + noise, 0.0, 1.0)


def pert_blur(x, k):
    """均值模糊：把每个像素换成它 k×k 邻域的平均。
    实现方式是 9 次平移相加再除 9 —— 不用任何现成的卷积函数。"""
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")   # 边缘复制填充
    acc = np.zeros_like(x)
    for dy in range(k):
        for dx in range(k):
            acc += xp[:, dy:dy + x.shape[1], dx:dx + x.shape[2], :]
    return acc / float(k * k)


def pert_bright(x, factor):
    """亮度缩放：模拟过曝 / 欠曝"""
    return np.clip(x * factor, 0.0, 1.0)


def pert_gray(x):
    """转灰度：用 ITU-R BT.601 亮度公式，再复制成 3 通道（网络输入必须是 3 通道）"""
    g = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])
    return np.repeat(g[..., None], 3, axis=3).astype(np.float32)


def predict_with_features(x, W):
    """一次前向，同时返回概率和三层特征图（鲁棒性分析要对比特征）"""
    p1, p2, p3 = conv_features(x, W)
    gap = p3.mean(axis=(1, 2))
    z1 = gap @ W['W1'] + W['b1']
    z1 = bn_apply(z1, W)
    a1 = relu(z1)
    z2 = a1 @ W['W2'] + W['b2']
    z2 = z2 - z2.max(axis=1, keepdims=True)
    e = np.exp(z2)
    prob = e / e.sum(axis=1, keepdims=True)
    return prob, (p1, p2, p3)


def _cos_and_rel(f_clean, f_pert):
    """逐图计算：余弦相似度 + 相对 L2 变化率。两个数组形状 (B, ...)"""
    a = f_clean.reshape(len(f_clean), -1)
    b = f_pert.reshape(len(f_pert), -1)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    cos = (a * b).sum(axis=1) / (na * nb + 1e-12)
    rel = np.linalg.norm(b - a, axis=1) / (na + 1e-12)
    return cos, rel


def run_robustness():
    """进阶第 2 条：对验证集加噪/模糊/改亮度/转灰度，记录准确率变化，
    并用逐层特征变化说明「哪一层对哪种扰动最敏感」"""
    t0 = time.time()
    W, classes = load_model()

    print("=" * 82)
    print("鲁棒性测试（进阶第 2 条）  ——  数据集：验证集（不占用 test）")
    print("=" * 82)
    X_val, y_val = load_val_split()
    N = len(y_val)
    print(f"  验证集: {N} 张\n")

    # 干净数据先跑一遍，作为「特征基准」
    print("  正在计算干净数据的基线特征 …")
    clean_prob, clean_feats = [], [[], [], []]
    for s in range(0, N, BATCH):
        prob, feats = predict_with_features(X_val[s:s + BATCH], W)
        clean_prob.append(prob)
        for L in range(3):
            clean_feats[L].append(feats[L].reshape(len(feats[L]), -1))
    clean_prob = np.concatenate(clean_prob, axis=0)
    clean_feats = [np.concatenate(f, axis=0) for f in clean_feats]
    acc_clean = float((clean_prob.argmax(axis=1) == y_val).mean())

    # 11 种情况：1 个基线 + 10 个扰动
    cases = [
        ("干净（基线）      ", lambda x: x),
        ("噪声 σ=0.05       ", lambda x: pert_noise(x, 0.05)),
        ("噪声 σ=0.10       ", lambda x: pert_noise(x, 0.10)),
        ("噪声 σ=0.20       ", lambda x: pert_noise(x, 0.20)),
        ("模糊 k=3          ", lambda x: pert_blur(x, 3)),
        ("模糊 k=5          ", lambda x: pert_blur(x, 5)),
        ("亮度 ×0.5（欠曝） ", lambda x: pert_bright(x, 0.5)),
        ("亮度 ×0.7         ", lambda x: pert_bright(x, 0.7)),
        ("亮度 ×1.3         ", lambda x: pert_bright(x, 1.3)),
        ("亮度 ×1.5（过曝） ", lambda x: pert_bright(x, 1.5)),
        ("转灰度            ", lambda x: pert_gray(x)),
    ]

    results = []
    for name, fn in cases:
        is_clean = name.startswith("干净")
        prob_all, cos_acc, rel_acc = [], np.zeros(3), np.zeros(3)
        for s in range(0, N, BATCH):
            xb = fn(X_val[s:s + BATCH])
            prob, feats = predict_with_features(xb, W)
            prob_all.append(prob)
            if is_clean:
                cos_acc += len(xb)                  # 自己和自己比，余弦必然是 1
                continue
            for L in range(3):
                f = feats[L].reshape(len(feats[L]), -1)
                c = clean_feats[L][s:s + BATCH]
                cos, rel = _cos_and_rel(c, f)
                cos_acc[L] += cos.sum()
                rel_acc[L] += rel.sum()
        prob_all = np.concatenate(prob_all, axis=0)
        acc = float((prob_all.argmax(axis=1) == y_val).mean())
        results.append((name, acc, cos_acc / N, rel_acc / N))
        print(f"  {name} 准确率 {acc:.4f}  ({acc - acc_clean:+.4f})")

    # ---------- 表格 1：准确率 ----------
    print("\n" + "=" * 82)
    print("表 1  准确率变化")
    print("=" * 82)
    print(f"  {'扰动':<22}{'准确率':>9}{'相对基线':>12}{'相对下降':>12}")
    print("  " + "-" * 76)
    for name, acc, _, _ in results:
        drop = (acc - acc_clean) / max(acc_clean, 1e-9) * 100
        print(f"  {name:<22}{acc:>9.4f}{acc - acc_clean:>+12.4f}{drop:>+11.1f}%")

    # ---------- 表格 2：逐层特征变化 ----------
    print("\n" + "=" * 82)
    print("表 2  各层特征图相对变化（余弦相似度，越接近 1 说明特征越稳）")
    print("=" * 82)
    print(f"  {'扰动':<22}{'conv1':>10}{'conv2':>10}{'conv3':>10}{'最敏感层':>12}")
    print("  " + "-" * 76)
    for name, _, cos, _ in results:
        worst = int(np.argmin(cos)) + 1
        tag = "" if name.startswith("干净") else f"conv{worst}"
        print(f"  {name:<22}{cos[0]:>10.4f}{cos[1]:>10.4f}{cos[2]:>10.4f}{tag:>12}")

    print("\n" + "=" * 82)
    print("表 3  各层特征图相对 L2 变化率（越大说明特征被破坏得越厉害）")
    print("=" * 82)
    print(f"  {'扰动':<22}{'conv1':>10}{'conv2':>10}{'conv3':>10}")
    print("  " + "-" * 76)
    for name, _, _, rel in results:
        print(f"  {name:<22}{rel[0]:>10.4f}{rel[1]:>10.4f}{rel[2]:>10.4f}")

    # ---------- 自动分析 ----------
    print("\n" + "=" * 82)
    print("自动分析")
    print("=" * 82)
    per_layer = np.zeros(3)
    for name, _, cos, _ in results:
        if name.startswith("干净"):
            continue
        per_layer += (1.0 - cos)
    per_layer /= (len(results) - 1)
    order = np.argsort(-per_layer) + 1
    print(f"  平均被打乱的程度（1 - 余弦）：conv1={per_layer[0]:.4f}  "
          f"conv2={per_layer[1]:.4f}  conv3={per_layer[2]:.4f}")
    print(f"  → 最敏感的是 conv{order[0]}，最稳的是 conv{order[2]}")

    # 每种扰动各自打到哪层
    print()
    for name, acc, cos, rel in results:
        if name.startswith("干净"):
            continue
        worst = int(np.argmax(rel)) + 1
        print(f"  {name.strip():<18} 影响最大的是 conv{worst}（相对 L2 变化 {rel[worst-1]:.4f}）")

    # ---------- 存 CSV ----------
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "robustness.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["扰动", "准确率", "相对基线变化", "cos_conv1", "cos_conv2", "cos_conv3",
                    "relL2_conv1", "relL2_conv2", "relL2_conv3"])
        for name, acc, cos, rel in results:
            w.writerow([name.strip(), f"{acc:.4f}", f"{acc - acc_clean:+.4f}",
                        f"{cos[0]:.4f}", f"{cos[1]:.4f}", f"{cos[2]:.4f}",
                        f"{rel[0]:.4f}", f"{rel[1]:.4f}", f"{rel[2]:.4f}"])
    print(f"\n结果已保存: {csv_path}")

    # ---------- 画图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # 中文字体（Windows 自带雅黑/黑体，否则中文会变成方块）
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        names = [r[0].strip() for r in results]
        accs = [r[1] for r in results]
        axes[0].barh(range(len(names)), accs, color="#4C78A8")
        axes[0].set_yticks(range(len(names)))
        axes[0].set_yticklabels(names, fontsize=9)
        axes[0].axvline(acc_clean, color="red", linestyle="--", linewidth=1)
        axes[0].set_xlabel("准确率")
        axes[0].set_title("各扰动下的准确率")

        cos_mat = np.array([r[2] for r in results]).T
        im = axes[1].imshow(cos_mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        axes[1].set_yticks([0, 1, 2])
        axes[1].set_yticklabels(["conv1", "conv2", "conv3"])
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=60, ha="right", fontsize=8)
        axes[1].set_title("各层特征图余弦相似度")
        plt.colorbar(im, ax=axes[1], fraction=0.046)

        plt.tight_layout()
        png = os.path.join(OUT_DIR, "robustness.png")
        plt.savefig(png, dpi=140)
        plt.close(fig)
        print(f"结果图已保存: {png}")
    except Exception as e:
        print(f"（画图跳过：{e}）")

    print(f"\n鲁棒性测试耗时: {time.time() - t0:.1f} 秒")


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
def apply_argv_model():
    """支持 --model 指定模型文件，避免每次都改 MODEL_PATH
    用法: python extra_test.py --robust --model D:\\Pythoncode\\butterfly_modelbeifen.npz"""
    global MODEL_PATH
    if "--model" in sys.argv:
        i = sys.argv.index("--model")
        if i + 1 < len(sys.argv):
            MODEL_PATH = sys.argv[i + 1]
            print(f"※ 使用命令行指定的模型: {MODEL_PATH}")


if __name__ == "__main__":
    apply_argv_model()
    if "--demo" in sys.argv:
        launch_demo()
    elif "--robust" in sys.argv:
        run_robustness()
    elif "--all" in sys.argv:
        # 一次跑：正常评测 + 鲁棒性
        main()
        print("\n" + "#" * 82)
        run_robustness()
    else:
        print("用法：")
        print("  python extra_test.py            评测 test 集（第 7 条，只跑一次）")
        print("  python extra_test.py --robust   鲁棒性测试（进阶第 2 条，用验证集）")
        print("  python extra_test.py --all      评测 + 鲁棒性 一起跑")
        print("  python extra_test.py --demo     启动 gradio 演示界面（第 6 条）")
        print()
        print("  通用选项：--model <路径>   指定模型文件（默认用 MODEL_PATH）")
        print()
        print("PIL / OpenCV 读图对比是独立脚本：")
        print("  python pil_vs_cv2.py            进阶第 5 条")
        print()
        main()