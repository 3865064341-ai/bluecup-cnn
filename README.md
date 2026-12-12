# 蝴蝶种类识别 —— 从零手写卷积神经网络（无深度学习框架）

2026 深度学习绘蓝杯 B 组赛题。100 类蝴蝶图像分类。

整个项目**没有使用 PyTorch / TensorFlow / Paddle / MindSpore**，也没有用
numpy / scipy 里现成的卷积和池化函数。卷积、池化、BatchNorm、反向传播、
Adam 优化器全部手写，并在自己写的 CUDA kernel 上运行。

---

## 一、成绩

| 代 | 网络 | 参数量 | 验证集 | 测试集 |
|---|---|---|---|---|
| 一代 | 4 层卷积 @128×128 | 270,244 | 82.05% | 87.00% |
| 二代 | ResNet-14 @128×128 | **180,916** | 82.84% | 89.60% |
| **二代 + TTA** | 同上 | 180,916 | 84.23% | **91.80%** ⭐ |

> 二代的参数量比一代**少 33%**，提升来自结构（残差连接 + BatchNorm + 学习率衰减），
> 不是靠堆参数。

测试集 500 张（100 类 × 5 张），混淆矩阵见 `eval_out/`。

---

## 二、目录结构

```
D:\Pythoncode\
│
├── ★ Bluetraining.py         一代：4 层卷积，纯 numpy，笔记本上就能跑
├── ★ Bluetraining_cuda.py    一代的 CUDA 版，和上面逐行对应
├── ★ train_resnet.py         二代：ResNet-14（残差 + BatchNorm），全 GPU
├── ★ test.py                 独立评测脚本（顶部改两行就能换模型/数据）
├── ★ demo.py                 可视化演示界面（gradio，显示前 3 名及置信度）
│
├── resnet14.py               二代的 numpy 参考实现（能跑但很慢，用于对拍验证）
├── cuda_accel.py             Python 用 ctypes 调用 CUDA kernel 的桥梁
│
├── cuda/
│   └── cnn_kernels.cu        20 个手写 CUDA kernel（卷积/池化/BN/Adam/增强）
│
├── models/                   训练好的模型权重
│   └── resnet14_s128.npz     ← 最终模型（测试集 91.80%）
│
├── tests/                    正确性验证（737 行对拍代码）
│   ├── test_cuda.py          32 项：每个 CUDA kernel 单独和 numpy 对比
│   ├── test_bn.py            11 项：BatchNorm 前向/反向/滑动平均
│   └── test_resnet14.py      27 项：ResNet-14 整个网络的前向 + 43 个梯度
│
├── exp/                      实验脚本
│   ├── robust_test.py        鲁棒性测试（噪声/模糊/亮度/灰度）
│   ├── pil_vs_cv2.py         PIL vs OpenCV 读图速度和内存对比
│   ├── eval_tta.py           测试时增强的对比实验
│   └── extra_test.py         早期评测脚本（实验脚本共用它）
│
├── eval_out/                 评测输出（混淆矩阵、逐图预测、曲线图）
├── logs/                     训练日志（报告里每个数字的出处）
└── butterfly/                数据集（train 12594 张 + test 500 张）
```

★ = 投屏讲解的主线文件，其余为支撑和归档。

---

## 三、怎么运行

### 1. 评测（最常用，纯 numpy，不需要 GPU）

```bash
cd D:\Pythoncode
python test.py
```

改模型或数据，只要改 `test.py` 顶部这几行：

```python
MODEL_PATH = os.path.join(_HERE, "models", "resnet14_s128.npz")
TEST_DIR   = os.path.join(_HERE, "butterfly", "test")
SIZE       = 128        # 必须和训练时一致
USE_TTA    = True
```

### 2. 演示界面

```bash
pip install gradio
python demo.py
```

浏览器打开后上传一张蝴蝶照片，会显示最可能的 3 个种类和置信度。

### 3. 训练一代（纯 numpy，任何电脑都能跑）

```bash
python Bluetraining.py                     # 全量，约 200 秒/轮
python Bluetraining.py --demo-per-class 5  # 每类只用 5 张，几秒一轮（演示用）
```

### 4. 训练二代（需要 NVIDIA 显卡 + CUDA 工具链）

先编译 CUDA 后端：

```bash
nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 \
     -o libcnn.so cuda/cnn_kernels.cu -L/usr/local/cuda/lib64 -lcublas
```

再训练：

```bash
python train_resnet.py                      # 全量 60 轮，约 12 分钟
python train_resnet.py --demo-per-class 5   # 演示用
```

`train_resnet.py` 和 `Bluetraining_cuda.py` 需要 `libcnn.so`。
如果没有显卡，`resnet14.py` 是纯 numpy 的参考实现，可以在任何电脑上运行（很慢）。

---

## 四、CUDA 加速效果

同一个网络、同一份数据、同一分辨率（64×64）、同一个训练轮次：

| | 笔记本 CPU（numpy） | 服务器 GPU（自写 kernel） | 加速比 |
|---|---|---|---|
| 4 层卷积，一轮 | **200.9 秒** | **1.6 秒** | **126 倍** |
| 4 层卷积 @128×128，一轮 | 约 12 分钟 | 5.8 秒 | — |
| ResNet-14 @128×128，一轮 | 跑不动 | 12.3 秒 | — |

环境：笔记本 Python 3.11 + numpy（OpenBLAS）；
服务器 RTX 3090 + CUDA 11.8 + 15 核 CPU。两侧都设 `OMP_NUM_THREADS=4`。

加速来源：卷积和池化的计算量占 95% 以上，这部分从「CPU 上逐个 numpy 运算」
搬到「显卡上几千个核心并行」，且中间结果（激活值、梯度）始终留在显存里不来回搬运。

---

## 五、怎么保证 GPU 代码算对了

GPU 编程最危险的地方是**算错了不报错**。所以写了三重对拍：

| 脚本 | 检查项 | 结果 |
|---|---|---|
| `tests/test_cuda.py` | 32 项：每个 kernel 单独和 numpy 实现比 | 32/32 通过 |
| `tests/test_bn.py` | 11 项：BN 的训练/推理前向、滑动平均、反向 | 11/11 通过 |
| `tests/test_resnet14.py` | 27 项：整网前向 + 43 个参数张量的梯度 | 27/27 通过，梯度最差 2.7e-06 |

所有差异都在 float32 精度极限附近（1e-7 ~ 1e-6）。

---

## 六、数据

- 100 个类别，**12,594 张训练图**，**500 张测试图**（每类 5 张）
- 原始尺寸 224×224，训练时缩放到 128×128
- 从训练集里自己切 20% 作为验证集（固定随机种子 42），**测试集只用于最终评测**
- 数据增强：只用水平翻转（无损）。随机裁剪/亮度/对比度抖动实现过，但实验证明
  有害（准确率从 70.57% 降到 64.85%），原因是裁剪引入了模糊，而这个模型对模糊
  极其敏感（模糊下准确率仅 14.22%）。详见 `exp/robust_test.py` 和 `logs/`。

---

## 七、环境

```
Python      3.10+（服务器 3.10.8，本地 3.11）
numpy       1.24+（服务器）/ 2.4+（本地）
Pillow      9.4+（服务器）/ 13.0（本地）
matplotlib  3.6+（服务器）/ 3.11（本地）
gradio      6.x（仅演示界面需要）
CUDA        11.8 + nvcc（仅二代训练需要）
GPU         RTX 3090 24GB（二代训练约需 2 GB 显存）
```
