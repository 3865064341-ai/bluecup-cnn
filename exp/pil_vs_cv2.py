# -*- coding: utf-8 -*-
"""PIL vs OpenCV 读图对比（进阶第 5 条）

python pil_vs_cv2.py
python pil_vs_cv2.py 500     指定图片张数

依赖：pip install opencv-python-headless

方法：逐张配对测量 —— 对同一张图连续测 PIL 和 OpenCV 各一次，算出比值再取中位数。
      这样系统的温度/负载漂移会同时作用在分子和分母上，比值不受影响。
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
import csv
import time
import ctypes
from ctypes import wintypes
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 父目录（模块都在根目录）
import extra_test as E


class _PMC(ctypes.Structure):
    """Windows PROCESS_MEMORY_COUNTERS 结构体"""
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def rss_mb():
    """当前进程物理内存（MB）。tracemalloc 看不到解码器的原生缓冲区，所以直接读系统值。
    ⚠️ restype/argtypes 必须声明，否则 64 位句柄被截成 32 位会报 OverflowError"""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC),
                                           wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 1e6


def collect_paths(limit):
    paths = []
    for name in E.load_classes():
        folder = os.path.join(E.TRAIN_ROOT, name)
        for fn in sorted(os.listdir(folder)):
            if os.path.splitext(fn)[1].lower() in E.IMG_EXTS:
                paths.append(os.path.join(folder, fn))
    if len(paths) > limit:
        sel = np.random.RandomState(0).choice(len(paths), limit, replace=False)
        paths = [paths[i] for i in sel]
    return paths


def run(n_files=300):
    try:
        import cv2
    except ImportError:
        print("未安装 OpenCV：pip install opencv-python-headless")
        sys.exit(1)

    t_start = time.time()
    paths = collect_paths(n_files)
    n = len(paths)
    total_mb = sum(os.path.getsize(p) for p in paths) / 1e6
    print("=" * 74)
    print("PIL vs OpenCV 读图对比（进阶第 5 条）")
    print("=" * 74)
    print(f"  {n} 张图，磁盘共 {total_mb:.1f} MB")
    print(f"  OpenCV {cv2.__version__}，Pillow {Image.__version__ if hasattr(Image, '__version__') else '?'}")

    def load_pil(p):
        with Image.open(p) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def load_cv2(p):
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None

    # ---------- 预热：让文件进系统缓存、解码器完成初始化 ----------
    print("\n  --- 预热 ---")
    for p in paths:
        load_pil(p)
        load_cv2(p)

    # ---------- 逐张配对测量 ----------
    print("  --- 逐张配对测量（同一张图连续测两种方式）---")
    t_pil, t_cv2 = [], []
    for i, p in enumerate(paths):
        a = time.perf_counter()
        arr_pil = load_pil(p)
        b = time.perf_counter()
        arr_cv2 = load_cv2(p)
        c = time.perf_counter()
        t_pil.append(b - a)
        t_cv2.append(c - b)
        if (i + 1) % 100 == 0:
            print(f"    已测 {i + 1}/{n}")

    t_pil = np.array(t_pil)
    t_cv2 = np.array(t_cv2)
    ratio = np.median(t_cv2 / t_pil)                     # 逐张比值的**中位数**

    print("\n" + "=" * 74)
    print("表 1  单张图片的读取耗时（配对测量）")
    print("=" * 74)
    print(f"  {'方式':<10}{'中位数':>12}{'平均值':>12}{'P90':>12}{'最快':>12}")
    print("  " + "-" * 66)
    for tag, arr in [("PIL", t_pil), ("OpenCV", t_cv2)]:
        print(f"  {tag:<10}{np.median(arr) * 1000:>10.2f}ms"
              f"{arr.mean() * 1000:>10.2f}ms"
              f"{np.percentile(arr, 90) * 1000:>10.2f}ms"
              f"{arr.min() * 1000:>10.2f}ms")
    print()
    print(f"  逐张比值 t(OpenCV)/t(PIL)：中位数 = {ratio:.3f}")
    print(f"    → OpenCV 耗时是 PIL 的 {ratio:.3f} 倍，"
          f"即 {'更快' if ratio < 1 else '更慢'} {abs(1 - ratio) * 100:.1f}%")
    print(f"  比值分布：P10={np.percentile(t_cv2 / t_pil, 10):.3f}  "
          f"P50={ratio:.3f}  P90={np.percentile(t_cv2 / t_pil, 90):.3f}")
    if 0.95 < ratio < 1.05:
        print("    → 两者速度基本相同（差异 < 5%）")

    # ---------- 内存 ----------
    import gc
    gc.collect()
    r0 = rss_mb()
    arrs_pil = [load_pil(p) for p in paths]
    m_pil = rss_mb() - r0
    del arrs_pil
    gc.collect()
    r0 = rss_mb()
    arrs_cv2 = [load_cv2(p) for p in paths]
    m_cv2 = rss_mb() - r0

    print("\n" + "=" * 74)
    print("表 2  内存占用（一次性读完全部图片）")
    print("=" * 74)
    print(f"  PIL     : 物理内存 +{m_pil:.1f} MB   "
          f"解码数组合计 {sum(a.nbytes for a in arrs_cv2) / 1e6:.1f} MB")
    print(f"  OpenCV  : 物理内存 +{m_cv2:.1f} MB   "
          f"解码数组合计 {sum(a.nbytes for a in arrs_cv2) / 1e6:.1f} MB")
    print(f"  → 差值 {abs(m_pil - m_cv2):.1f} MB（{(abs(m_pil - m_cv2) / max(m_pil, 1) * 100):.1f}%）")
    del arrs_cv2

    # ---------- 解码结果一致性 ----------
    print("\n" + "=" * 74)
    print("表 3  解码结果是否一致")
    print("=" * 74)
    diffs, same = [], 0
    for p in paths:
        a = load_pil(p)
        b = load_cv2(p)
        d = 255 if (b is None or a.shape != b.shape) else \
            int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
        diffs.append(d)
        same += (d == 0)
    print(f"  逐像素最大差异的最大值: {max(diffs)}")
    print(f"  完全相同的图片: {same}/{n} 张")
    print("  → 两种方式解码结果一致，可互换使用" if max(diffs) == 0
          else "  → 存在差异，不要混用")

    # ---------- 保存 ----------
    os.makedirs(E.OUT_DIR, exist_ok=True)
    path = os.path.join(E.OUT_DIR, "pil_vs_cv2.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["方式", "图片数", "单张中位(ms)", "单张均值(ms)", "单张P90(ms)", "内存增长(MB)"])
        for tag, arr, m in [("PIL", t_pil, m_pil), ("OpenCV", t_cv2, m_cv2)]:
            w.writerow([tag, n, f"{np.median(arr) * 1000:.3f}",
                        f"{arr.mean() * 1000:.3f}",
                        f"{np.percentile(arr, 90) * 1000:.3f}", f"{m:.1f}"])
        w.writerow([])
        w.writerow(["逐张比值 t(OpenCV)/t(PIL) 中位数", f"{ratio:.4f}"])
        w.writerow(["解码结果完全一致的图片数", f"{same}/{n}"])
    print(f"\nCSV: {path}")
    print(f"总耗时: {time.time() - t_start:.1f} 秒")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 300
    run(n)
