# CUDA 部分阅读清单（30 分钟版）

**目标：搞懂「Python 怎么让 GPU 干活」。不需要能默写，只要能讲清楚。**

学会 5 个概念 + 1 条完整链路（ReLU）就够了，其余都是同一套模式的重复。

---

## 一、5 个必须懂的概念

| # | 概念 | 一句话 |
|---|---|---|
| 1 | `__global__` | 标在函数前，告诉 nvcc「这个函数要在 GPU 上跑」 |
| 2 | `blockIdx.x * blockDim.x + threadIdx.x` | **我是第几号线程**，每个线程算自己的编号，只处理一个元素 |
| 3 | `<<<grid, block>>>` | 启动语法：「用 grid 个块、每块 block 个线程」 |
| 4 | `extern "C"` | 「别改我的函数名」，ctypes 才能按名字找到它 |
| 5 | `ctypes` | Python 标准库，用来加载 `.so` 并按名字调 C 函数 |

---

## 二、最短的一条路：ReLU

### 文件 `cuda/cnn_kernels.cu` 第 250~266 行

```cuda
// ============================================================================
//  Kernel 4: ReLU 前向（就地）
// ============================================================================
__global__ void relu_fwd_kernel(float *x, long total) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (x[idx] < 0.0f) x[idx] = 0.0f;
}

extern "C" int launch_relu_fwd(float *x, long total) {
    int block = 256;
    long grid = (total + block - 1) / block;
    relu_fwd_kernel<<<(unsigned)grid, block>>>(x, total);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("relu_fwd_kernel", e); return -1; }
    return 0;
}
```

### 逐行注释

```cuda
__global__ void relu_fwd_kernel(float *x, long total) {
//  ^^^^^^^^ 标记：这个函数在 GPU 上跑，由 __global__ 说明
//                    ^^^^^^ 显存里的指针（不是内存地址，是显卡地址）
//                            ^^^^^ 一共有多少个元素

    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    //  ★ 核心一行：每个线程算出自己的全局编号
    //    blockIdx.x  = 我属于第几个「块」
    //    blockDim.x  = 每块有多少个线程（这里启动时给了 256）
    //    threadIdx.x = 我在这个块里是第几号
    //    块号 × 块大小 + 块内号 = 全局唯一编号

    if (idx >= total) return;
    //  网格大小是向上取整的，所以最后一组线程可能越界，直接退出

    if (x[idx] < 0.0f) x[idx] = 0.0f;
    //  ★ ReLU 就这一行：负数改 0，正数不动
}

extern "C" int launch_relu_fwd(float *x, long total) {
//  ^^^^^^  C 语言的导出格式，函数名不做 C++ 修饰
//          （这样 ctypes 才能按名字直接找到它）

    int block = 256;                                  // 每块 256 线程
    long grid = (total + block - 1) / block;          // 需要多少块（向上取整）
    relu_fwd_kernel<<<(unsigned)grid, block>>>(x, total);
    //              ^^^^^^^^^^^^^^^^^^^^^ CUDA 的启动语法
    //  意思是：启动 grid×block 个线程，每个线程跑一遍这个函数
    cudaError_t e = cudaGetLastError();               // 检查启动有没有失败
    if (e != cudaSuccess) { set_error("relu_fwd_kernel", e); return -1; }
    return 0;                                          // 0 = 成功
}
```

### 对应 Python 包装（`cuda_accel.py`）

```python
def relu_(d):
    """就地 ReLU"""
    _chk(_load().launch_relu_fwd(d.ptr, d.size), "relu_fwd")
    return d
```

| 部分 | 作用 |
|---|---|
| `_load()` | 拿到已加载的 `libcnn.so`（`ctypes.CDLL` 对象） |
| `.launch_relu_fwd` | 按名字取那个 C 函数 |
| `d.ptr` | 显存指针（一个 Python 整数） |
| `d.size` | 元素个数 |
| `_chk(...)` | 检查返回值，非 0 就抛异常 |

**整条链路就是这三句：「Python 说一句 → C 函数排队 → GPU 上几千个线程各自处理一个元素」。**

---

## 三、第二个：加偏置（更简单，验证同一套路）

### `cnn_kernels.cu` 第 234~248 行

```cuda
__global__ void add_bias_kernel(float *y, const float *b, int F, long total) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    y[idx] += b[idx % F];        // ★ 第 idx 个元素属于哪一列？取余就得到了
}

extern "C" int launch_add_bias(float *y, const float *b, int F, long rows) {
    long total = rows * F;
    int block = 256;
    long grid = (total + block - 1) / block;
    add_bias_kernel<<<(unsigned)grid, block>>>(y, b, F, total);
    ...
}
```

**和 ReLU 对比：只差最后一行 `y[idx] += b[idx % F]`。其余完全一样。**

---

## 四、第三个：softmax（稍难，看结构就够）

### `cnn_kernels.cu` 第 441~489 行

```cuda
__global__ void softmax_kernel(float *x, int rows, int K) {
    int r = blockIdx.x;                  // 一个块负责一行
    if (r >= rows) return;
    float *row = x + (long)r * K;        // 这一行的首地址

    extern __shared__ float sh[];        // 共享内存（同一块的所有线程可见）
    float *smx  = sh;
    float *ssum = sh + blockDim.x;

    // ---- 第一轮：求这一行的最大值（数值稳定，防止 exp 溢出）----
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < K; i += blockDim.x)
        mx = fmaxf(mx, row[i]);          // 每个线程隔 blockDim.x 取一个元素
    smx[threadIdx.x] = mx;
    __syncthreads();                     // ★ 等所有线程写完再继续
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {          // 树形归约
        if (threadIdx.x < s) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]);
        __syncthreads();
    }
    mx = smx[0];

    // ---- 取指数并求和 ----
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = expf(row[i] - mx);
        row[i] = v;
        acc += v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {          // 同样的树形归约
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }

    float inv = 1.0f / ssum[0];
    for (int i = threadIdx.x; i < K; i += blockDim.x) row[i] *= inv;
}
```

**新出现的两个概念，记住就够了：**

| 概念 | 作用 |
|---|---|
| `__shared__` | **共享内存** —— 同一个块内的线程都能读写的快速内存 |
| `__syncthreads()` | **同步屏障** —— 等这个块里的所有线程都到达这里再继续 |

**为什么需要它们：**softmax 要「一整行的和」，但这一行被 128 个线程分开算。所以必须先把各线程的部分结果放进共享内存，再树形归约求总和。

---

## 五、第四个：im2col（卷积用的，知道它干什么就行）

### `cnn_kernels.cu` 第 149~186 行

```cuda
__global__ void im2col_kernel(const float *x, float *cols, ...) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // 把一维下标 idx 拆成 6 个维度的下标
    int c  = (int)(idx % C);
    long t = idx / C;
    int kw = (int)(t % KW);   t /= KW;
    int kh = (int)(t % KH);   t /= KH;
    int ow = (int)(t % OW);   t /= OW;
    int oh = (int)(t % OH);   t /= OH;
    int n  = (int)t;

    // 换算成原图的坐标（pad 在边界判断里完成，不预先补零）
    int ih = oh * stride + kh - pad;
    int iw = ow * stride + kw - pad;

    float v = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        v = x[(((long)n * H + ih) * W + iw) * C + c];   // 越界则保持 0（等价于补零）
    }
    cols[idx] = v;
}
```

**⚠️ 注意这段代码里**没有任何「乘加」** —— 它只做一件事：**把卷积的每个窗口摊平成一列**。真正的矩阵乘交给 cuBLAS（`gemm_nn`）。**

**⚠️ 这就是 numpy 版 `cols @ wmat` 的 GPU 版本。算法完全相同，只是换成了一万多个线程各自搬一个数字。**

---

## 六、`cuda_accel.py` 里只要看两处

### 1) 加载库 + 声明类型（文件开头）

```python
L = ctypes.CDLL(path)                         # 打开 .so

L.launch_relu_fwd.restype = ctypes.c_int      # 返回 int
L.launch_relu_fwd.argtypes = [ctypes.c_void_p, ctypes.c_long]   # 参数：指针, long
```

**不写 `argtypes` 会把 64 位地址截成 32 位 → 段错误。这两行是必须的。**

### 2) 数据过桥：`to_dev` / `to_host`

```python
def to_dev(arr, shape=None):
    a = np.ascontiguousarray(arr, dtype=F32)          # 保证连续、float32
    d = _alloc(shape if shape is not None else a.shape)  # 在显存申请一块
    _chk(L.cnn_h2d(d.ptr, a.ctypes.data_as(ctypes.c_void_p), a.nbytes), "h2d")
    return d
```

**关键那一行：`a.ctypes.data_as(ctypes.c_void_p)` 拿到 numpy 数组的**内存首地址**。**

**⚠️ 两边只交换「**地址 + 字节数**」，真正搬字节的是 `cudaMemcpy`。**

**⚠️ `Dev` 类只是一个「形状 + 显存指针」的包装 —— 显存指针在 Python 里就是个整数。**

---

## 七、30 分钟的口述练习

对着空气说一遍，能说完就过关：

> 「Python 调 `relu_(x)`。
> `_load()` 拿到已经加载的 `libcnn.so`，ctypes 按名字找到 `extern "C"` 的 `launch_relu_fwd`。
> 传进去两个参数：显存指针 `x.ptr`、元素总数 `x.size`。
> C 那边算出 grid 和 block —— 每块 256 线程，块数向上取整。
> 然后 `relu_fwd_kernel<<<grid, block>>>` 启动，一共几千个线程。
> 每个线程用 `blockIdx.x * blockDim.x + threadIdx.x` 算出自己的编号，只处理 `x[idx]` 这一个元素：负数改成 0。
> 跑完 C 函数返回 0，ctypes 把它转回 Python 的 int。」

---

## 八、哪些可以坦然说「我没细看」

| 部分 | 理由 |
|---|---|
| `im2col_kernel` 的坐标推导 | 算法和 numpy 版一致，且有数值对拍 |
| BN 反向 kernel | 公式和 numpy 版一致，且有数值对拍 |
| 显存池 `_pool` | 纯性能优化（避免反复 malloc/free），不是正确性的一部分 |
| `cuda_accel.py` 里那 40 个包装函数 | 高度重复的同一模式，懂一个就懂全部 |

**遇到就回答：**

> 「这块是实现细节。算法和 numpy 版一致 —— 我有三组对拍：32 项 kernel、11 项 BN、27 项整网，梯度最差 2.7e-06。需要的话我可以现场翻给您看。」
