// ============================================================================
//  cnn_kernels.cu  ——  纯 numpy CNN 的 CUDA 加速后端
//
//  编译：
//    /usr/local/cuda/bin/nvcc -O3 -shared -Xcompiler -fPIC \
//        -arch=sm_86 -o libcnn.so cnn_kernels.cu -lcublas
//
//  设计原则：
//    1. 所有数组都是 float32、NHWC 布局（和 numpy 版完全一致）
//    2. 导出 extern "C" 函数，Python 用 ctypes 直接调，不依赖任何第三方包
//    3. 每个操作都有错误检查，出错时把信息写进 last_error
// ============================================================================
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <math.h>

// ---------------------------- 错误处理 ----------------------------
static char g_last_error[512] = {0};
static cublasHandle_t g_cublas = NULL;

static void set_error(const char *where, cudaError_t e) {
    snprintf(g_last_error, sizeof(g_last_error), "%s: %s", where, cudaGetErrorString(e));
}
static void set_error_str(const char *where, const char *msg) {
    snprintf(g_last_error, sizeof(g_last_error), "%s: %s", where, msg);
}

extern "C" const char* cnn_last_error() {
    return g_last_error[0] ? g_last_error : "no error";
}
extern "C" void cnn_clear_error() { g_last_error[0] = 0; }

// ---------------------------- 初始化 / 显存 ----------------------------
extern "C" int cnn_init() {
    if (g_cublas) return 0;
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) { set_error("cudaGetDevice", e); return -1; }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, dev);
    if (e != cudaSuccess) { set_error("cudaGetDeviceProperties", e); return -1; }
    if (prop.major < 7) {
        set_error_str("cnn_init", "GPU 计算能力太低（需要 7.0 以上）");
        return -1;
    }
    cublasStatus_t s = cublasCreate(&g_cublas);
    if (s != CUBLAS_STATUS_SUCCESS) {
        set_error_str("cublasCreate", "创建 cuBLAS 句柄失败");
        return -1;
    }
    // 单精度矩阵乘用 tensor core 之外的常规 path，保证数值和 CPU 一致
    cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH);
    return 0;
}

extern "C" void cnn_shutdown() {
    if (g_cublas) { cublasDestroy(g_cublas); g_cublas = NULL; }
}

extern "C" void* cnn_alloc(long nbytes) {
    void *p = NULL;
    cudaError_t e = cudaMalloc(&p, (size_t)nbytes);
    if (e != cudaSuccess) { set_error("cudaMalloc", e); return NULL; }
    return p;
}

extern "C" int cnn_free(void *p) {
    if (!p) return 0;
    cudaError_t e = cudaFree(p);
    if (e != cudaSuccess) { set_error("cudaFree", e); return -1; }
    return 0;
}

extern "C" int cnn_h2d(void *dst, const void *src, long nbytes) {
    cudaError_t e = cudaMemcpy(dst, src, (size_t)nbytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { set_error("cudaMemcpy H2D", e); return -1; }
    return 0;
}

extern "C" int cnn_d2h(void *dst, const void *src, long nbytes) {
    cudaError_t e = cudaMemcpy(dst, src, (size_t)nbytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { set_error("cudaMemcpy D2H", e); return -1; }
    return 0;
}

extern "C" int cnn_memset0(void *dst, long nbytes) {
    cudaError_t e = cudaMemset(dst, 0, (size_t)nbytes);
    if (e != cudaSuccess) { set_error("cudaMemset", e); return -1; }
    return 0;
}

extern "C" int cnn_sync() {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { set_error("cudaDeviceSynchronize", e); return -1; }
    return 0;
}

// ============================================================================
//  cuBLAS 矩阵乘封装
//
//  ⚠️ 关键：numpy 是行主序，cuBLAS 是列主序。
//     行主序的 C(m,n) = A@B  等价于  列主序的 C'(n,m) = B'@A'
//     所以调用时必须「交换 A/B、交换 m/n」。
//     这里封装了三个常用形式，Python 侧不用关心主序问题。
// ============================================================================
static int gemm_call(char opA, char opB, int m, int n, int k,
                     const float *A, int lda, const float *B, int ldb,
                     float *C, int ldc) {
    if (!g_cublas) { set_error_str("gemm", "未调用 cnn_init"); return -1; }
    cublasOperation_t oa = (opA == 'T') ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t ob = (opB == 'T') ? CUBLAS_OP_T : CUBLAS_OP_N;
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t s = cublasSgemm(g_cublas, oa, ob, m, n, k,
                                   &alpha, A, lda, B, ldb, &beta, C, ldc);
    if (s != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_last_error, sizeof(g_last_error), "cublasSgemm 失败 code=%d", (int)s);
        return -1;
    }
    return 0;
}

// C(m,n) = A(m,k) @ B(k,n)      全行主序
extern "C" int gemm_nn(const float *A, const float *B, float *C, int m, int k, int n) {
    // 列主序视角：C'(n,m) = B'(n,k) @ A'(k,m)
    return gemm_call('N', 'N', n, m, k, B, n, A, k, C, n);
}

// C(m,n) = A(k,m)^T @ B(k,n)    全行主序
extern "C" int gemm_tn(const float *A, const float *B, float *C, int m, int k, int n) {
    // C'(n,m) = B'(n,k) @ A'(m,k)^T  ->  B 用 N，A 用 T
    return gemm_call('N', 'T', n, m, k, B, n, A, m, C, n);
}

// C(m,n) = A(m,k) @ B(n,k)^T    全行主序
extern "C" int gemm_nt(const float *A, const float *B, float *C, int m, int k, int n) {
    // C'(n,m) = B'(k,n)^T @ A'(k,m)  ->  B 用 T，A 用 N
    return gemm_call('T', 'N', n, m, k, B, k, A, k, C, n);
}

// ============================================================================
//  Kernel 1: im2col
//    x   : (N, H, W, C)          —— 未补零的原始输入
//    cols: (N*OH*OW, KH*KW*C)    —— 每行是一个卷积窗口拉平后的向量
//    补零在 kernel 内部用边界判断完成，不用事先 pad
// ============================================================================
__global__ void im2col_kernel(const float *x, float *cols,
                              int N, int H, int W, int C,
                              int KH, int KW, int OH, int OW,
                              int stride, int pad, long total) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c  = (int)(idx % C);
    long t = idx / C;
    int kw = (int)(t % KW);   t /= KW;
    int kh = (int)(t % KH);   t /= KH;
    int ow = (int)(t % OW);   t /= OW;
    int oh = (int)(t % OH);   t /= OH;
    int n  = (int)t;

    int ih = oh * stride + kh - pad;
    int iw = ow * stride + kw - pad;

    float v = 0.0f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        v = x[(((long)n * H + ih) * W + iw) * C + c];
    }
    cols[idx] = v;
}

extern "C" int launch_im2col(const float *x, float *cols,
                             int N, int H, int W, int C,
                             int KH, int KW, int OH, int OW,
                             int stride, int pad) {
    long total = (long)N * OH * OW * KH * KW * C;
    int block = 256;
    long grid = (total + block - 1) / block;
    im2col_kernel<<<(unsigned)grid, block>>>(x, cols, N, H, W, C,
                                             KH, KW, OH, OW, stride, pad, total);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("im2col_kernel", e); return -1; }
    return 0;
}

// ============================================================================
//  Kernel 2: col2im（im2col 的反向）
//    dcols: (N*OH*OW, KH*KW*C)
//    dx   : (N, H, W, C)  —— 必须先清零
//    窗口之间有重叠，所以必须用 atomicAdd
// ============================================================================
__global__ void col2im_kernel(const float *dcols, float *dx,
                              int N, int H, int W, int C,
                              int KH, int KW, int OH, int OW,
                              int stride, int pad, long total) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c  = (int)(idx % C);
    long t = idx / C;
    int kw = (int)(t % KW);   t /= KW;
    int kh = (int)(t % KH);   t /= KH;
    int ow = (int)(t % OW);   t /= OW;
    int oh = (int)(t % OH);   t /= OH;
    int n  = (int)t;

    int ih = oh * stride + kh - pad;
    int iw = ow * stride + kw - pad;
    if (ih < 0 || ih >= H || iw < 0 || iw >= W) return;

    atomicAdd(&dx[(((long)n * H + ih) * W + iw) * C + c], dcols[idx]);
}

extern "C" int launch_col2im(const float *dcols, float *dx,
                             int N, int H, int W, int C,
                             int KH, int KW, int OH, int OW,
                             int stride, int pad) {
    long total = (long)N * OH * OW * KH * KW * C;
    int block = 256;
    long grid = (total + block - 1) / block;
    col2im_kernel<<<(unsigned)grid, block>>>(dcols, dx, N, H, W, C,
                                             KH, KW, OH, OW, stride, pad, total);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("col2im_kernel", e); return -1; }
    return 0;
}

// ============================================================================
//  Kernel 3: 加偏置（就地累加）
//    y: (R, F) 行主序，b: (F,)
// ============================================================================
__global__ void add_bias_kernel(float *y, const float *b, int F, long total) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    y[idx] += b[idx % F];
}

extern "C" int launch_add_bias(float *y, const float *b, int F, long rows) {
    long total = rows * F;
    int block = 256;
    long grid = (total + block - 1) / block;
    add_bias_kernel<<<(unsigned)grid, block>>>(y, b, F, total);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("add_bias_kernel", e); return -1; }
    return 0;
}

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

// ============================================================================
//  Kernel 5: ReLU 反向（就地）  dout *= (o > 0)
//    ⚠️ 梯度用的判据是「未激活的 o」，和 numpy 版 relu_derivative(o) 一致
// ============================================================================
__global__ void relu_bwd_kernel(float *dout, const float *o, long total) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (o[idx] <= 0.0f) dout[idx] = 0.0f;
}

extern "C" int launch_relu_bwd(float *dout, const float *o, long total) {
    int block = 256;
    long grid = (total + block - 1) / block;
    relu_bwd_kernel<<<(unsigned)grid, block>>>(dout, o, total);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("relu_bwd_kernel", e); return -1; }
    return 0;
}

// ============================================================================
//  Kernel 6: 最大池化前向（窗口不重叠）
//    x   : (N, H, W, C)
//    out : (N, OH, OW, C)
//    mask: (N, H, W, C) uint8   —— 1 表示该位置是窗口最大值
//    ⚠️ 和 numpy 版一致：并列最大值全部标 1
// ============================================================================
__global__ void maxpool_fwd_kernel(const float *x, float *out, unsigned char *mask,
                                   int N, int H, int W, int C, int size,
                                   int OH, int OW) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * OH * OW * C;
    if (idx >= total) return;

    int c  = (int)(idx % C);
    long t = idx / C;
    int ow = (int)(t % OW);   t /= OW;
    int oh = (int)(t % OH);   t /= OH;
    int n  = (int)t;

    int h0 = oh * size, w0 = ow * size;

    // 先扫一遍找最大值
    float mx = -INFINITY;
    for (int dh = 0; dh < size; ++dh) {
        for (int dw = 0; dw < size; ++dw) {
            float v = x[(((long)n * H + h0 + dh) * W + (w0 + dw)) * C + c];
            if (v > mx) mx = v;
        }
    }
    out[idx] = mx;

    // 再扫一遍标 mask（并列的全部标 1）
    for (int dh = 0; dh < size; ++dh) {
        for (int dw = 0; dw < size; ++dw) {
            long pos = (((long)n * H + h0 + dh) * W + (w0 + dw)) * C + c;
            mask[pos] = (x[pos] == mx) ? 1 : 0;
        }
    }
}

extern "C" int launch_maxpool_fwd(const float *x, float *out, unsigned char *mask,
                                  int N, int H, int W, int C, int size, int stride) {
    if (size != stride) {
        set_error_str("maxpool_fwd", "本实现只支持窗口不重叠（size == stride）");
        return -1;
    }
    int OH = (H - size) / stride + 1;
    int OW = (W - size) / stride + 1;
    long total = (long)N * OH * OW * C;
    int block = 256;
    long grid = (total + block - 1) / block;
    maxpool_fwd_kernel<<<(unsigned)grid, block>>>(x, out, mask, N, H, W, C, size, OH, OW);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("maxpool_fwd_kernel", e); return -1; }
    return 0;
}

// ============================================================================
//  Kernel 7: 最大池化反向
//    dx[n,h,w,c] = mask[n,h,w,c] ? dout[n, h/size, w/size, c] : 0
//    窗口不重叠 -> 每个输入位置只属于一个窗口 -> 不需要 atomicAdd
// ============================================================================
__global__ void maxpool_bwd_kernel(const float *dout, const unsigned char *mask,
                                   float *dx, int N, int H, int W, int C, int size) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H * W * C;
    if (idx >= total) return;
    if (!mask[idx]) { dx[idx] = 0.0f; return; }

    int c  = (int)(idx % C);
    long t = idx / C;
    int w  = (int)(t % W);   t /= W;
    int h  = (int)(t % H);   t /= H;
    int n  = (int)t;

    int OW = W / size;
    int oh = h / size, ow = w / size;
    dx[idx] = dout[(((long)n * (H / size) + oh) * OW + ow) * C + c];
}

extern "C" int launch_maxpool_bwd(const float *dout, const unsigned char *mask,
                                  float *dx, int N, int H, int W, int C, int size) {
    if (H % size != 0 || W % size != 0) {
        set_error_str("maxpool_bwd", "H/W 必须能被 size 整除");
        return -1;
    }
    long total = (long)N * H * W * C;
    int block = 256;
    long grid = (total + block - 1) / block;
    maxpool_bwd_kernel<<<(unsigned)grid, block>>>(dout, mask, dx, N, H, W, C, size);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("maxpool_bwd_kernel", e); return -1; }
    return 0;
}

// ============================================================================
//  Kernel 8: 全局平均池化前向
//    x: (N, H, W, C)  ->  out: (N, C)
// ============================================================================
__global__ void gap_fwd_kernel(const float *x, float *out, int N, int H, int W, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)N * C) return;
    int n = (int)(idx / C);
    int c = (int)(idx % C);
    float s = 0.0f;
    int hw = H * W;
    long base = (long)n * hw * C + c;
    for (int i = 0; i < hw; ++i) s += x[base + (long)i * C];
    out[idx] = s / (float)hw;
}

extern "C" int launch_gap_fwd(const float *x, float *out, int N, int H, int W, int C) {
    long total = (long)N * C;
    int block = 128;
    long grid = (total + block - 1) / block;
    gap_fwd_kernel<<<(unsigned)grid, block>>>(x, out, N, H, W, C);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("gap_fwd_kernel", e); return -1; }
    return 0;
}

// ============================================================================
//  Kernel 9: 全局平均池化反向
//    dout: (N, C)  ->  dx: (N, H, W, C)，每个位置都填 dout/(H*W)
// ============================================================================
__global__ void gap_bwd_kernel(const float *dout, float *dx, int N, int H, int W, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H * W * C;
    if (idx >= total) return;
    int n = (int)(idx / ((long)H * W * C));
    int c = (int)(idx % C);
    dx[idx] = dout[(long)n * C + c] / (float)(H * W);
}

extern "C" int launch_gap_bwd(const float *dout, float *dx, int N, int H, int W, int C) {
    long total = (long)N * H * W * C;
    int block = 256;
    long grid = (total + block - 1) / block;
    gap_bwd_kernel<<<(unsigned)grid, block>>>(dout, dx, N, H, W, C);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("gap_bwd_kernel", e); return -1; }
    return 0;
}


// ============================================================================
//  ======  以下是「全流程上 GPU」新增的 6 个 kernel  ======
// ============================================================================

// ----------------------------------------------------------------------------
//  Kernel 10: 行内 softmax（就地）
//    x: (rows, K) 行主序。一个 block 处理一行，用共享内存做两次归约。
// ----------------------------------------------------------------------------
__global__ void softmax_kernel(float *x, int rows, int K) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float *row = x + (long)r * K;

    extern __shared__ float sh[];          // 2 * blockDim.x 个 float
    float *smx  = sh;
    float *ssum = sh + blockDim.x;

    // ---- 第一次归约：求最大值（数值稳定）----
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < K; i += blockDim.x)
        mx = fmaxf(mx, row[i]);
    smx[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + s]);
        __syncthreads();
    }
    mx = smx[0];
    __syncthreads();

    // ---- 取指数并求和 ----
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = expf(row[i] - mx);
        row[i] = v;
        acc += v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    float inv = 1.0f / ssum[0];

    for (int i = threadIdx.x; i < K; i += blockDim.x) row[i] *= inv;
}

extern "C" int launch_softmax(float *x, int rows, int K) {
    int block = 128;
    if (block > K) block = (K < 32) ? 32 : 128;
    size_t smem = 2 * block * sizeof(float);
    softmax_kernel<<<rows, block, smem>>>(x, rows, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("softmax_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 11: 就地减法+缩放   a = (a - b) * scale
//    全连接反向第一步：dZ2 = (A2 - y_onehot) / m
// ----------------------------------------------------------------------------
__global__ void sub_scale_kernel(float *a, const float *b, float scale, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = (a[i] - b[i]) * scale;
}

extern "C" int launch_sub_scale(float *a, const float *b, float scale, long n) {
    int block = 256;
    long grid = (n + block - 1) / block;
    sub_scale_kernel<<<(unsigned)grid, block>>>(a, b, scale, n);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("sub_scale_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 12: 逐图求均值
//    x: (N, H, W, C)  ->  out: (N,)   每个 block 处理一张图
// ----------------------------------------------------------------------------
__global__ void image_mean_kernel(const float *x, float *out, int N, long per_img) {
    int n = blockIdx.x;
    if (n >= N) return;

    extern __shared__ float sh[];
    const float *base = x + (long)n * per_img;

    float acc = 0.0f;
    for (long i = threadIdx.x; i < per_img; i += blockDim.x) acc += base[i];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[n] = sh[0] / (float)per_img;
}

extern "C" int launch_image_mean(const float *x, float *out, int N, long per_img) {
    int block = 256;
    size_t smem = block * sizeof(float);
    image_mean_kernel<<<N, block, smem>>>(x, out, N, per_img);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("image_mean_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 13: 在线数据增强
//    把「亮度抖动 + 对比度抖动 + 随机裁剪 + 双线性放大 + 裁剪到[0,1]」一次做完。
//
//    数学上的化简（重要）：
//      原作者的分三步是
//        v1 = x * k                      亮度
//        mu = mean(v1) = k * mean(x)      注意 mu 只是 mean(x) 乘 k
//        v2 = (v1 - mu) * c + mu  =  k*((x - m)*c + m)     其中 m = mean(x)
//      而双线性插值是四个角点的**凸组合**，仿射变换与凸组合可交换，
//      所以可以把 k*((v-m)*c+m) 先作用到四个角点，再插值 —— 结果完全一样。
//      好处：不需要先把 v2 整张图算出来存一遍，省一次全图读写。
// ----------------------------------------------------------------------------
__global__ void augment_kernel(const float *x, float *out,
                               const float *mubuf,      // (N,)  每张图的 mean(x)
                               const float *parambuf,   // (N,4) [k, c, h0, w0]
                               const int *ty0, const int *ty1, const float *twy,
                               const int *tx0, const int *tx1, const float *twx,
                               int N, int H, int W, int C, int s) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)N * H * W * C;
    if (idx >= total) return;

    int c  = (int)(idx % C);
    long t = idx / C;
    int ow = (int)(t % W);   t /= W;
    int oh = (int)(t % H);   t /= H;
    int n  = (int)t;

    const float k  = parambuf[n * 4 + 0];
    const float cc = parambuf[n * 4 + 1];
    const int   h0 = (int)parambuf[n * 4 + 2];
    const int   w0 = (int)parambuf[n * 4 + 3];
    const float mu = mubuf[n];

    const int   ya = ty0[oh], yb = ty1[oh];
    const float wy = twy[oh];
    const int   xa = tx0[ow], xb = tx1[ow];
    const float wx = twx[ow];

    // 四个角点在原图中的位置（裁剪框内偏移 + 裁剪起点）
    const long rowstride = (long)W * C;
    const long base = (long)n * H * rowstride;
    const long p00 = base + (long)(h0 + ya) * rowstride + (long)(w0 + xa) * C + c;
    const long p01 = base + (long)(h0 + ya) * rowstride + (long)(w0 + xb) * C + c;
    const long p10 = base + (long)(h0 + yb) * rowstride + (long)(w0 + xa) * C + c;
    const long p11 = base + (long)(h0 + yb) * rowstride + (long)(w0 + xb) * C + c;

    // 仿射：v -> k*((v - mu)*cc + mu)
    const float km = k * mu;
    const float kc = k * cc;
    float v00 = kc * (x[p00] - mu) + km;
    float v01 = kc * (x[p01] - mu) + km;
    float v10 = kc * (x[p10] - mu) + km;
    float v11 = kc * (x[p11] - mu) + km;

    float top = v00 * (1.0f - wx) + v01 * wx;
    float bot = v10 * (1.0f - wx) + v11 * wx;
    float r   = top * (1.0f - wy) + bot * wy;

    out[idx] = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
}

extern "C" int launch_augment(const float *x, float *out,
                              const float *mubuf, const float *parambuf,
                              const int *ty0, const int *ty1, const float *twy,
                              const int *tx0, const int *tx1, const float *twx,
                              int N, int H, int W, int C, int s) {
    long total = (long)N * H * W * C;
    int block = 256;
    long grid = (total + block - 1) / block;
    augment_kernel<<<(unsigned)grid, block>>>(x, out, mubuf, parambuf,
                                              ty0, ty1, twy, tx0, tx1, twx,
                                              N, H, W, C, s);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("augment_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 14: Adam 更新（融合成一个 kernel）
//    m = 0.9m + 0.1g ;  v = 0.999v + 0.001g^2
//    p -= lr * (m/bc1) / (sqrt(v/bc2) + 1e-8)
//    bc1 = 1-0.9^t，bc2 = 1-0.999^t 在主机端算好传进来
// ----------------------------------------------------------------------------
__global__ void adam_kernel(float *p, const float *g, float *m, float *v,
                            float lr, float bc1, float bc2, float wd, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mh = mi / bc1;
    float vh = vi / bc2;
    // 解耦权重衰减（AdamW）：只看参数本身，不看梯度
    p[i] -= lr * (mh / (sqrtf(vh) + 1e-8f) + wd * p[i]);
}

extern "C" int launch_adam(float *p, const float *g, float *m, float *v,
                           float lr, float bc1, float bc2, float wd, long n) {
    int block = 256;
    long grid = (n + block - 1) / block;
    adam_kernel<<<(unsigned)grid, block>>>(p, g, m, v, lr, bc1, bc2, wd, n);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("adam_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 15: 按列求和（算 bias 的梯度）
//    x: (rows, cols)  ->  out: (cols,)
// ----------------------------------------------------------------------------
__global__ void colsum_kernel(const float *x, float *out, int rows, int cols) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    float s = 0.0f;
    for (int i = 0; i < rows; ++i) s += x[(long)i * cols + j];
    out[j] = s;
}

extern "C" int launch_colsum(const float *x, float *out, int rows, int cols) {
    int block = 128;
    int grid = (cols + block - 1) / block;
    colsum_kernel<<<grid, block>>>(x, out, rows, cols);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("colsum_kernel", e); return -1; }
    return 0;
}


// ============================================================================
//  ======  Residual / BatchNorm 需要的 5 个 kernel  ======
// ============================================================================

// ----------------------------------------------------------------------------
//  Kernel 16: 逐通道求 sum(x) 和 sum(x^2)
//    x: (N,H,W,C) 压平成 (total, C)。out1[c]=Σx, out2[c]=Σx²
//    ⚠️ out1/out2 必须先清零（外层用 cnn_memset0）
//    做法：每个 block 用共享内存累加自己负责的元素，最后一次原子加进全局
// ----------------------------------------------------------------------------
__global__ void chan_sums_kernel(const float *x, float *out1, float *out2,
                                 long total, int C) {
    extern __shared__ float sh[];              // 2*C 个 float
    for (int i = threadIdx.x; i < 2 * C; i += blockDim.x) sh[i] = 0.0f;
    __syncthreads();

    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total;
         i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i % C);
        float v = x[i];
        atomicAdd(&sh[c], v);
        atomicAdd(&sh[C + c], v * v);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        if (sh[i] != 0.0f)      atomicAdd(&out1[i], sh[i]);
        if (sh[C + i] != 0.0f)  atomicAdd(&out2[i], sh[C + i]);
    }
}

extern "C" int launch_chan_sums(const float *x, float *out1, float *out2,
                                long total, int C) {
    int block = 256;
    int grid = 512;
    if (grid * block > total) grid = (int)((total + block - 1) / block);
    if (grid < 1) grid = 1;
    size_t smem = 2 * C * sizeof(float);
    chan_sums_kernel<<<grid, block, smem>>>(x, out1, out2, total, C);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("chan_sums_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 17: BN 归一化
//    xhat = (x - mean[c]) / sqrt(var[c] + eps)
//    out  = gamma[c] * xhat + beta[c]
//    同时把 xhat 写出来（反向要用）
// ----------------------------------------------------------------------------
__global__ void bn_apply_kernel(const float *x, float *out, float *xhat_out,
                                const float *mean, const float *var,
                                const float *gamma, const float *beta,
                                long total, int C, float eps) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = (int)(i % C);
    float xh = (x[i] - mean[c]) * rsqrtf(var[c] + eps);
    xhat_out[i] = xh;
    out[i] = gamma[c] * xh + beta[c];
}

extern "C" int launch_bn_apply(const float *x, float *out, float *xhat,
                               const float *mean, const float *var,
                               const float *gamma, const float *beta,
                               long total, int C, float eps) {
    int block = 256;
    long grid = (total + block - 1) / block;
    bn_apply_kernel<<<(unsigned)grid, block>>>(x, out, xhat, mean, var,
                                               gamma, beta, total, C, eps);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("bn_apply_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 18: BN 反向的逐通道求和
//    s1[c]     = Σ (dy * gamma)
//    s2[c]     = Σ (dy * gamma * xhat)
//    dgamma[c] = Σ (dy * xhat)
//    dbeta[c]  = Σ dy
//    四个输出都必须先清零
// ----------------------------------------------------------------------------
__global__ void bn_bwd_sums_kernel(const float *dy, const float *xhat,
                                   const float *gamma,
                                   float *s1, float *s2, float *dgamma, float *dbeta,
                                   long total, int C) {
    extern __shared__ float sh[];              // 4*C
    for (int i = threadIdx.x; i < 4 * C; i += blockDim.x) sh[i] = 0.0f;
    __syncthreads();

    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total;
         i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i % C);
        float d = dy[i];
        float xh = xhat[i];
        float dg = d * gamma[c];
        atomicAdd(&sh[c],           dg);
        atomicAdd(&sh[C + c],       dg * xh);
        atomicAdd(&sh[2 * C + c],   d * xh);
        atomicAdd(&sh[3 * C + c],   d);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        if (sh[i] != 0.0f)          atomicAdd(&s1[i],     sh[i]);
        if (sh[C + i] != 0.0f)      atomicAdd(&s2[i],     sh[C + i]);
        if (sh[2 * C + i] != 0.0f)  atomicAdd(&dgamma[i], sh[2 * C + i]);
        if (sh[3 * C + i] != 0.0f)  atomicAdd(&dbeta[i],  sh[3 * C + i]);
    }
}

extern "C" int launch_bn_bwd_sums(const float *dy, const float *xhat,
                                  const float *gamma,
                                  float *s1, float *s2, float *dgamma, float *dbeta,
                                  long total, int C) {
    int block = 256;
    int grid = 512;
    if (grid * block > total) grid = (int)((total + block - 1) / block);
    if (grid < 1) grid = 1;
    size_t smem = 4 * C * sizeof(float);
    bn_bwd_sums_kernel<<<grid, block, smem>>>(dy, xhat, gamma, s1, s2,
                                              dgamma, dbeta, total, C);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("bn_bwd_sums_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 19: BN 反向的 dx
//    dx = invstd/m * (m*dxhat - s1 - xhat*s2),  dxhat = dy*gamma
//    m = 每个通道参与归约的元素个数（N*H*W）
// ----------------------------------------------------------------------------
__global__ void bn_bwd_dx_kernel(const float *dy, const float *xhat,
                                 const float *gamma, const float *var,
                                 const float *s1, const float *s2,
                                 float *dx, long total, int C, float m, float eps) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = (int)(i % C);
    float inv = rsqrtf(var[c] + eps);
    float dxhat = dy[i] * gamma[c];
    dx[i] = inv / m * (m * dxhat - s1[c] - xhat[i] * s2[c]);
}

extern "C" int launch_bn_bwd_dx(const float *dy, const float *xhat,
                                const float *gamma, const float *var,
                                const float *s1, const float *s2,
                                float *dx, long total, int C, float m, float eps) {
    int block = 256;
    long grid = (total + block - 1) / block;
    bn_bwd_dx_kernel<<<(unsigned)grid, block>>>(dy, xhat, gamma, var, s1, s2,
                                                dx, total, C, m, eps);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("bn_bwd_dx_kernel", e); return -1; }
    return 0;
}

// ----------------------------------------------------------------------------
//  Kernel 20: 就地相加  y += x （残差连接用）
// ----------------------------------------------------------------------------
__global__ void add_inplace_kernel(float *y, const float *x, long total) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    y[i] += x[i];
}

extern "C" int launch_add_inplace(float *y, const float *x, long total) {
    int block = 256;
    long grid = (total + block - 1) / block;
    add_inplace_kernel<<<(unsigned)grid, block>>>(y, x, total);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { set_error("add_inplace_kernel", e); return -1; }
    return 0;
}
