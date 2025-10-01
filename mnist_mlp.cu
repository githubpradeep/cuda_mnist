// Minimal scaffold for MNIST MLP (CUDA-only kernels to be added next)
// Build: nvcc -O2 -std=c++17 -arch=sm_70 -o mnist_mlp mnist/mnist_mlp.cu

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static inline void cudaCheck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << msg << ": " << cudaGetErrorString(err) << std::endl;
        std::exit(1);
    }
}

static int32_t read_be_i32(std::ifstream& in) {
    unsigned char b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    if (!in) throw std::runtime_error("Unexpected EOF when reading int32");
    return (int32_t(b[0]) << 24) | (int32_t(b[1]) << 16) | (int32_t(b[2]) << 8) | int32_t(b[3]);
}

struct MnistImages {
    int32_t count = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    // Row-major: [count, rows*cols], normalized to [0,1]
    std::vector<float> data;
};

struct MnistLabels {
    int32_t count = 0;
    std::vector<uint8_t> labels; // values 0..9
};

static MnistImages load_idx_images(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Could not open images file: " + path);
    int32_t magic = read_be_i32(f);
    if (magic != 2051) throw std::runtime_error("Bad images magic: " + std::to_string(magic));
    MnistImages im;
    im.count = read_be_i32(f);
    im.rows = read_be_i32(f);
    im.cols = read_be_i32(f);
    const size_t n = static_cast<size_t>(im.count) * im.rows * im.cols;
    std::vector<unsigned char> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), n);
    if (!f) throw std::runtime_error("Unexpected EOF when reading image bytes");
    im.data.resize(n);
    for (size_t i = 0; i < n; ++i) im.data[i] = float(buf[i]) / 255.0f;
    return im;
}

static MnistLabels load_idx_labels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Could not open labels file: " + path);
    int32_t magic = read_be_i32(f);
    if (magic != 2049) throw std::runtime_error("Bad labels magic: " + std::to_string(magic));
    MnistLabels lb;
    lb.count = read_be_i32(f);
    lb.labels.resize(lb.count);
    f.read(reinterpret_cast<char*>(lb.labels.data()), lb.count);
    if (!f) throw std::runtime_error("Unexpected EOF when reading label bytes");
    return lb;
}

static void require_same_count(const MnistImages& im, const MnistLabels& lb, const char* split) {
    if (im.count != lb.count) {
        throw std::runtime_error(std::string("Image/label count mismatch for ") + split +
                                 ": images=" + std::to_string(im.count) +
                                 ", labels=" + std::to_string(lb.count));
    }
}

struct Args {
    std::string data_dir = "mnist";
    bool check_only = false;
    bool forward_only = false; // run one forward pass and report loss/acc
    int batch = 256;
    int hidden = 128;
    int epochs = 3;
    float lr = 0.1f;
    uint64_t seed = 0xC0FFEEULL ^ 0x12345678ULL;
    bool download = false; // auto-download MNIST if missing
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if ((s == "--data_dir" || s == "-d") && i + 1 < argc) {
            a.data_dir = argv[++i];
        } else if (s == "--check") {
            a.check_only = true;
        } else if (s == "--forward") {
            a.forward_only = true;
        } else if ((s == "--batch" || s == "-b") && i + 1 < argc) {
            a.batch = std::max(1, std::atoi(argv[++i]));
        } else if ((s == "--hidden" || s == "-H") && i + 1 < argc) {
            a.hidden = std::max(1, std::atoi(argv[++i]));
        } else if ((s == "--epochs" || s == "-e") && i + 1 < argc) {
            a.epochs = std::max(1, std::atoi(argv[++i]));
        } else if (s == "--lr" && i + 1 < argc) {
            a.lr = std::max(1e-6f, static_cast<float>(std::atof(argv[++i])));
        } else if (s == "--seed" && i + 1 < argc) {
            a.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (s == "--download") {
            a.download = true;
        } else if (s == "-h" || s == "--help") {
            std::cout << "Usage: ./mnist_mlp [--data_dir DIR] [--check] [--forward] [--batch N] [--hidden H] [--epochs E] [--lr LR] [--seed S] [--download]\n";
            std::exit(0);
        }
    }
    return a;
}

static bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return bool(f);
}

static void ensure_mnist_files(const std::string& dir, bool allow_download) {
    const std::string f_tr_img = dir + "/train-images-idx3-ubyte";
    const std::string f_tr_lbl = dir + "/train-labels-idx1-ubyte";
    const std::string f_te_img = dir + "/t10k-images-idx3-ubyte";
    const std::string f_te_lbl = dir + "/t10k-labels-idx1-ubyte";
    bool ok = file_exists(f_tr_img) && file_exists(f_tr_lbl) && file_exists(f_te_img) && file_exists(f_te_lbl);
    if (ok) return;
    if (!allow_download) {
        throw std::runtime_error("MNIST files missing in '" + dir + "'. Re-run with --download to fetch them.");
    }
    std::cout << "MNIST data not found in '" << dir << "'. Attempting download...\n";
    // Try bundled script first
    int rc = std::system(("sh mnist/download_mnist.sh '" + dir + "'").c_str());
    if (rc != 0) {
        std::cerr << "download_mnist.sh failed (rc=" << rc << "). Trying direct curl/wget...\n";
        // Minimal inline downloader: try curl, then wget, then gunzip
        auto run = [](const std::string& cmd){ return std::system(cmd.c_str()); };
        run("mkdir -p '" + dir + "'");
        const char* base1 = "https://storage.googleapis.com/cvdf-datasets/mnist";
        const char* base2 = "http://yann.lecun.com/exdb/mnist";
        const char* files[] = {
            "train-images-idx3-ubyte.gz",
            "train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz",
            "t10k-labels-idx1-ubyte.gz"
        };
        auto dl_one = [&](const char* base, const char* name){
            std::string url = std::string(base) + "/" + name;
            std::string out = dir + "/" + name;
            int r = run("curl -L --fail -o '" + out + "' '" + url + "'");
            if (r != 0) r = run("wget -O '" + out + "' '" + url + "'");
            return r;
        };
        for (const char* fname : files) {
            int r = dl_one(base1, fname);
            if (r != 0) {
                std::cerr << "curl/wget from GCS failed for " << fname << ", trying Yann LeCun site...\n";
                r = dl_one(base2, fname);
                if (r != 0) throw std::runtime_error(std::string("Failed to download ") + fname);
            }
            // decompress
            int gz = run("gunzip -f '" + dir + "/" + fname + "'");
            if (gz != 0) throw std::runtime_error(std::string("Failed to gunzip ") + fname + ". Ensure 'gunzip' is installed.");
        }
    }
    // Verify again
    bool ok2 = file_exists(f_tr_img) && file_exists(f_tr_lbl) && file_exists(f_te_img) && file_exists(f_te_lbl);
    if (!ok2) throw std::runtime_error("MNIST files still missing after download attempt.");
}

// ---------------------------
// CUDA kernels (forward-only)
// ---------------------------

__global__ void matmul_naive(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

__global__ void add_bias_rowwise(float* __restrict__ Y, const float* __restrict__ b,
                                 int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        Y[row * N + col] += b[col];
    }
}

__global__ void relu_inplace(float* __restrict__ X, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = fmaxf(X[i], 0.0f);
}

__global__ void softmax_stable_rows(const float* __restrict__ Z, float* __restrict__ P,
                                    int M, int C) {
    int row = blockIdx.x; // one block per row
    if (row >= M) return;
    int tid = threadIdx.x;
    extern __shared__ float sbuf[];

    // 1) reduce max
    float max_val = -FLT_MAX;
    for (int j = tid; j < C; j += blockDim.x) {
        float v = Z[row * C + j];
        if (v > max_val) max_val = v;
    }
    sbuf[tid] = max_val;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] = fmaxf(sbuf[tid], sbuf[tid + s]);
        __syncthreads();
    }
    float m = sbuf[0];

    // 2) compute exp and sum
    float sum = 0.0f;
    for (int j = tid; j < C; j += blockDim.x) {
        float e = expf(Z[row * C + j] - m);
        P[row * C + j] = e;
        sum += e;
    }
    sbuf[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] += sbuf[tid + s];
        __syncthreads();
    }
    float ssum = sbuf[0];

    // 3) normalize
    for (int j = tid; j < C; j += blockDim.x) {
        P[row * C + j] = P[row * C + j] / ssum;
    }
}

__global__ void ce_loss_and_acc(const float* __restrict__ P, const uint8_t* __restrict__ y,
                                int M, int C, float* loss_sum, int* correct) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        int label = static_cast<int>(y[i]);
        float p = P[i * C + label];
        p = fmaxf(p, 1e-12f); // avoid log(0)
        float l = -logf(p);
        atomicAdd(loss_sum, l);
        // argmax for prediction
        float best = -1.0f;
        int pred = 0;
        for (int j = 0; j < C; ++j) {
            float v = P[i * C + j];
            if (v > best) { best = v; pred = j; }
        }
        if (pred == label) atomicAdd(correct, 1);
    }
}

// Also compute dZ = P - one_hot(y), while accumulating loss/acc
__global__ void ce_backward_and_metrics(float* __restrict__ P, // overwritten to dZ
                                        const uint8_t* __restrict__ y,
                                        int M, int C, float* loss_sum, int* correct) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        int label = static_cast<int>(y[i]);
        float p = P[i * C + label];
        p = fmaxf(p, 1e-12f);
        float l = -logf(p);
        atomicAdd(loss_sum, l);
        // argmax
        float best = -1.0f;
        int pred = 0;
        for (int j = 0; j < C; ++j) {
            float v = P[i * C + j];
            if (v > best) { best = v; pred = j; }
        }
        if (pred == label) atomicAdd(correct, 1);
        // write dZ = P - one_hot
        for (int j = 0; j < C; ++j) {
            float v = P[i * C + j];
            if (j == label) v -= 1.0f;
            P[i * C + j] = v;
        }
    }
}

// C = A^T @ B, where A is [M,K], B is [M,N], result C is [K,N]
__global__ void matmul_AT_B(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int M, int K, int N) {
    int i = blockIdx.y * blockDim.y + threadIdx.y; // 0..K-1
    int j = blockIdx.x * blockDim.x + threadIdx.x; // 0..N-1
    if (i < K && j < N) {
        float acc = 0.0f;
        for (int m = 0; m < M; ++m) {
            acc += A[m * K + i] * B[m * N + j];
        }
        C[i * N + j] = acc;
    }
}

// C = A @ B^T, where A is [M,K], B is [N,K], result C is [M,N]
__global__ void matmul_A_BT(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int M, int K, int N) {
    int i = blockIdx.y * blockDim.y + threadIdx.y; // 0..M-1
    int j = blockIdx.x * blockDim.x + threadIdx.x; // 0..N-1
    if (i < M && j < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[i * K + k] * B[j * K + k];
        }
        C[i * N + j] = acc;
    }
}

// out[j] = sum_i X[i, j]  for j in [0, N)
__global__ void reduce_rows_sum(const float* __restrict__ X, float* __restrict__ out,
                                int M, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < N) {
        float s = 0.0f;
        for (int i = 0; i < M; ++i) s += X[i * N + j];
        out[j] = s;
    }
}

__global__ void relu_backward_inplace(float* __restrict__ dX, const float* __restrict__ Y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dX[i] = (Y[i] > 0.0f) ? dX[i] : 0.0f;
}

__global__ void sgd_update(float* __restrict__ param, const float* __restrict__ grad, float lr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) param[i] -= lr * grad[i];
}

// -------------
// Host helpers
// -------------

static void xavier_uniform(std::vector<float>& w, int fan_in, int fan_out, uint64_t& rng) {
    const float a = std::sqrt(6.0f / float(fan_in + fan_out));
    auto next_f = [&rng]() -> float {
        // simple LCG (not cryptographically strong)
        rng = rng * 2862933555777941757ULL + 3037000493ULL;
        // map to (0,1)
        const double u = ((rng >> 11) * (1.0/9007199254740992.0));
        return static_cast<float>(u);
    };
    for (auto& v : w) {
        float u = next_f();
        v = (2.0f * u - 1.0f) * a; // in [-a, a]
    }
}

static void launch_matmul(const float* A, const float* B, float* C, int M, int K, int N) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_naive<<<grid, block>>>(A, B, C, M, K, N);
    cudaCheck(cudaPeekAtLastError(), "matmul_naive launch");
}

static void launch_bias_add(float* Y, const float* b, int M, int N) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    add_bias_rowwise<<<grid, block>>>(Y, b, M, N);
    cudaCheck(cudaPeekAtLastError(), "bias add launch");
}

static void launch_relu(float* X, int n) {
    int block = 256;
    int grid = (n + block - 1) / block;
    relu_inplace<<<grid, block>>>(X, n);
    cudaCheck(cudaPeekAtLastError(), "relu launch");
}

static void launch_softmax(const float* Z, float* P, int M, int C) {
    int threads = 128;
    int blocks = M;
    size_t shmem = threads * sizeof(float);
    softmax_stable_rows<<<blocks, threads, shmem>>>(Z, P, M, C);
    cudaCheck(cudaPeekAtLastError(), "softmax launch");
}

static void launch_ce_metrics(const float* P, const uint8_t* y, int M, int C,
                              float* d_loss_sum, int* d_correct) {
    int block = 256;
    int grid = (M + block - 1) / block;
    ce_loss_and_acc<<<grid, block>>>(P, y, M, C, d_loss_sum, d_correct);
    cudaCheck(cudaPeekAtLastError(), "ce metrics launch");
}

static void launch_ce_backward_metrics(float* P /*overwritten to dZ*/, const uint8_t* y,
                                       int M, int C, float* d_loss_sum, int* d_correct) {
    int block = 256;
    int grid = (M + block - 1) / block;
    ce_backward_and_metrics<<<grid, block>>>(P, y, M, C, d_loss_sum, d_correct);
    cudaCheck(cudaPeekAtLastError(), "ce backward metrics launch");
}

static void launch_matmul_AT_B(const float* A, const float* B, float* C, int M, int K, int N) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (K + block.y - 1) / block.y);
    matmul_AT_B<<<grid, block>>>(A, B, C, M, K, N);
    cudaCheck(cudaPeekAtLastError(), "matmul_AT_B launch");
}

static void launch_matmul_A_BT(const float* A, const float* B, float* C, int M, int K, int N) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_A_BT<<<grid, block>>>(A, B, C, M, K, N);
    cudaCheck(cudaPeekAtLastError(), "matmul_A_BT launch");
}

static void launch_reduce_rows_sum(const float* X, float* out, int M, int N) {
    int block = 256;
    int grid = (N + block - 1) / block;
    reduce_rows_sum<<<grid, block>>>(X, out, M, N);
    cudaCheck(cudaPeekAtLastError(), "reduce rows launch");
}

static void launch_relu_backward(float* dX, const float* Y, int n) {
    int block = 256;
    int grid = (n + block - 1) / block;
    relu_backward_inplace<<<grid, block>>>(dX, Y, n);
    cudaCheck(cudaPeekAtLastError(), "relu backward launch");
}

static void launch_sgd_update(float* param, const float* grad, float lr, int n) {
    int block = 256;
    int grid = (n + block - 1) / block;
    sgd_update<<<grid, block>>>(param, grad, lr, n);
    cudaCheck(cudaPeekAtLastError(), "sgd update launch");
}

static void fill_batch_contiguous(const MnistImages& im, const MnistLabels& lb,
                                  int offset, int B, std::vector<float>& Xb,
                                  std::vector<uint8_t>& yb) {
    const int C = im.rows * im.cols;
    Xb.resize(size_t(B) * C);
    yb.resize(B);
    for (int i = 0; i < B; ++i) {
        int idx = offset + i;
        idx = std::min(idx, im.count - 1);
        const float* src = &im.data[size_t(idx) * C];
        std::copy(src, src + C, &Xb[size_t(i) * C]);
        yb[i] = lb.labels[idx];
    }
}

static uint32_t lcg32(uint64_t& s) {
    s = s * 2862933555777941757ULL + 3037000493ULL;
    return static_cast<uint32_t>(s >> 32);
}

static void shuffle_indices(std::vector<int>& idx, uint64_t& rng) {
    for (int i = static_cast<int>(idx.size()) - 1; i > 0; --i) {
        uint32_t r = lcg32(rng);
        int j = r % (i + 1);
        std::swap(idx[i], idx[j]);
    }
}

static void fill_batch_indices(const MnistImages& im, const MnistLabels& lb,
                               const std::vector<int>& idx, int start, int B,
                               std::vector<float>& Xb, std::vector<uint8_t>& yb) {
    const int C = im.rows * im.cols;
    Xb.resize(size_t(B) * C);
    yb.resize(B);
    for (int i = 0; i < B; ++i) {
        int id = idx[start + i];
        const float* src = &im.data[size_t(id) * C];
        std::copy(src, src + C, &Xb[size_t(i) * C]);
        yb[i] = lb.labels[id];
    }
}

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);
        const std::string train_images = args.data_dir + "/train-images-idx3-ubyte";
        const std::string train_labels = args.data_dir + "/train-labels-idx1-ubyte";
        const std::string test_images  = args.data_dir + "/t10k-images-idx3-ubyte";
        const std::string test_labels  = args.data_dir + "/t10k-labels-idx1-ubyte";

        // Ensure data exists (optionally auto-download)
        ensure_mnist_files(args.data_dir, args.download);

        std::cout << "Loading MNIST from: " << args.data_dir << std::endl;
        auto tr_im = load_idx_images(train_images);
        auto tr_lb = load_idx_labels(train_labels);
        auto te_im = load_idx_images(test_images);
        auto te_lb = load_idx_labels(test_labels);
        require_same_count(tr_im, tr_lb, "train");
        require_same_count(te_im, te_lb, "test");

        std::cout << "Train: " << tr_im.count << " images, "
                  << tr_im.rows << "x" << tr_im.cols << "; Labels: " << tr_lb.count << "\n";
        std::cout << "Test : " << te_im.count << " images, "
                  << te_im.rows << "x" << te_im.cols << "; Labels: " << te_lb.count << "\n";

        if (args.check_only) {
            std::cout << "Data check complete.\n";
            return 0;
        }

        // Forward-only run on a single batch
        if (args.forward_only) {
            const int B = std::min(args.batch, tr_im.count);
            const int C = tr_im.rows * tr_im.cols; // 784
            const int H = args.hidden;
            const int O = 10;

            // Host params
            std::vector<float> W1(size_t(C) * H);
            std::vector<float> b1(H, 0.0f);
            std::vector<float> W2(size_t(H) * O);
            std::vector<float> b2(O, 0.0f);
            uint64_t rng = 0xC0FFEEULL ^ 0x12345678ULL;
            xavier_uniform(W1, C, H, rng);
            xavier_uniform(W2, H, O, rng);

            // Batch
            std::vector<float> Xb;
            std::vector<uint8_t> yb;
            fill_batch_contiguous(tr_im, tr_lb, /*offset=*/0, B, Xb, yb);

            // Device buffers
            float *d_X=nullptr, *d_W1=nullptr, *d_b1=nullptr, *d_H=nullptr;
            float *d_W2=nullptr, *d_b2=nullptr, *d_Z=nullptr, *d_P=nullptr;
            uint8_t *d_y=nullptr;
            float *d_loss_sum=nullptr; int *d_correct=nullptr;

            cudaCheck(cudaMalloc(&d_X, sizeof(float) * size_t(B) * C), "cudaMalloc d_X");
            cudaCheck(cudaMalloc(&d_W1, sizeof(float) * size_t(C) * H), "cudaMalloc d_W1");
            cudaCheck(cudaMalloc(&d_b1, sizeof(float) * H), "cudaMalloc d_b1");
            cudaCheck(cudaMalloc(&d_H, sizeof(float) * size_t(B) * H), "cudaMalloc d_H");
            cudaCheck(cudaMalloc(&d_W2, sizeof(float) * size_t(H) * O), "cudaMalloc d_W2");
            cudaCheck(cudaMalloc(&d_b2, sizeof(float) * O), "cudaMalloc d_b2");
            cudaCheck(cudaMalloc(&d_Z, sizeof(float) * size_t(B) * O), "cudaMalloc d_Z");
            cudaCheck(cudaMalloc(&d_P, sizeof(float) * size_t(B) * O), "cudaMalloc d_P");
            cudaCheck(cudaMalloc(&d_y, sizeof(uint8_t) * B), "cudaMalloc d_y");
            cudaCheck(cudaMalloc(&d_loss_sum, sizeof(float)), "cudaMalloc d_loss_sum");
            cudaCheck(cudaMalloc(&d_correct, sizeof(int)), "cudaMalloc d_correct");

            cudaCheck(cudaMemcpy(d_X, Xb.data(), sizeof(float) * size_t(B) * C, cudaMemcpyHostToDevice), "H2D X");
            cudaCheck(cudaMemcpy(d_W1, W1.data(), sizeof(float) * size_t(C) * H, cudaMemcpyHostToDevice), "H2D W1");
            cudaCheck(cudaMemcpy(d_b1, b1.data(), sizeof(float) * H, cudaMemcpyHostToDevice), "H2D b1");
            cudaCheck(cudaMemcpy(d_W2, W2.data(), sizeof(float) * size_t(H) * O, cudaMemcpyHostToDevice), "H2D W2");
            cudaCheck(cudaMemcpy(d_b2, b2.data(), sizeof(float) * O, cudaMemcpyHostToDevice), "H2D b2");
            cudaCheck(cudaMemcpy(d_y, yb.data(), sizeof(uint8_t) * B, cudaMemcpyHostToDevice), "H2D y");
            cudaCheck(cudaMemset(d_loss_sum, 0, sizeof(float)), "memset loss");
            cudaCheck(cudaMemset(d_correct, 0, sizeof(int)), "memset correct");

            // Forward: H = ReLU(X W1 + b1)
            launch_matmul(d_X, d_W1, d_H, B, C, H);
            launch_bias_add(d_H, d_b1, B, H);
            launch_relu(d_H, B * H);
            // Z = H W2 + b2
            launch_matmul(d_H, d_W2, d_Z, B, H, O);
            launch_bias_add(d_Z, d_b2, B, O);
            // P = softmax(Z)
            launch_softmax(d_Z, d_P, B, O);
            // loss + accuracy
            launch_ce_metrics(d_P, d_y, B, O, d_loss_sum, d_correct);

            cudaCheck(cudaDeviceSynchronize(), "sync after forward");

            float h_loss_sum = 0.0f; int h_correct = 0;
            cudaCheck(cudaMemcpy(&h_loss_sum, d_loss_sum, sizeof(float), cudaMemcpyDeviceToHost), "D2H loss");
            cudaCheck(cudaMemcpy(&h_correct, d_correct, sizeof(int), cudaMemcpyDeviceToHost), "D2H correct");
            float loss = h_loss_sum / float(B);
            float acc = float(h_correct) / float(B);
            std::cout << "Forward-only: batch=" << B << ", hidden=" << H
                      << ", loss=" << loss << ", acc=" << acc << "\n";

            cudaFree(d_X); cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_H);
            cudaFree(d_W2); cudaFree(d_b2); cudaFree(d_Z); cudaFree(d_P);
            cudaFree(d_y); cudaFree(d_loss_sum); cudaFree(d_correct);
            return 0;
        }

        // Full training loop (SGD)
        const int I = tr_im.rows * tr_im.cols; // 784
        const int H = args.hidden;
        const int O = 10;
        const int B = std::min(args.batch, tr_im.count);

        // Host parameters
        std::vector<float> W1(size_t(I) * H);
        std::vector<float> b1(H, 0.0f);
        std::vector<float> W2(size_t(H) * O);
        std::vector<float> b2(O, 0.0f);
        uint64_t rng = args.seed;
        xavier_uniform(W1, I, H, rng);
        xavier_uniform(W2, H, O, rng);

        // Device buffers (params)
        float *d_W1=nullptr, *d_b1=nullptr, *d_W2=nullptr, *d_b2=nullptr;
        cudaCheck(cudaMalloc(&d_W1, sizeof(float) * size_t(I) * H), "cudaMalloc d_W1");
        cudaCheck(cudaMalloc(&d_b1, sizeof(float) * H), "cudaMalloc d_b1");
        cudaCheck(cudaMalloc(&d_W2, sizeof(float) * size_t(H) * O), "cudaMalloc d_W2");
        cudaCheck(cudaMalloc(&d_b2, sizeof(float) * O), "cudaMalloc d_b2");
        cudaCheck(cudaMemcpy(d_W1, W1.data(), sizeof(float) * size_t(I) * H, cudaMemcpyHostToDevice), "H2D W1");
        cudaCheck(cudaMemcpy(d_b1, b1.data(), sizeof(float) * H, cudaMemcpyHostToDevice), "H2D b1");
        cudaCheck(cudaMemcpy(d_W2, W2.data(), sizeof(float) * size_t(H) * O, cudaMemcpyHostToDevice), "H2D W2");
        cudaCheck(cudaMemcpy(d_b2, b2.data(), sizeof(float) * O, cudaMemcpyHostToDevice), "H2D b2");

        // Device buffers (intermediate + grads)
        float *d_X=nullptr, *d_H=nullptr, *d_Z=nullptr, *d_P=nullptr;
        float *d_dZ=nullptr, *d_dH=nullptr;
        float *d_dW1=nullptr, *d_db1=nullptr, *d_dW2=nullptr, *d_db2=nullptr;
        uint8_t *d_y=nullptr;
        float *d_loss_sum=nullptr; int *d_correct=nullptr;

        cudaCheck(cudaMalloc(&d_X, sizeof(float) * size_t(B) * I), "cudaMalloc d_X");
        cudaCheck(cudaMalloc(&d_H, sizeof(float) * size_t(B) * H), "cudaMalloc d_H");
        cudaCheck(cudaMalloc(&d_Z, sizeof(float) * size_t(B) * O), "cudaMalloc d_Z");
        cudaCheck(cudaMalloc(&d_P, sizeof(float) * size_t(B) * O), "cudaMalloc d_P");
        cudaCheck(cudaMalloc(&d_dZ, sizeof(float) * size_t(B) * O), "cudaMalloc d_dZ");
        cudaCheck(cudaMalloc(&d_dH, sizeof(float) * size_t(B) * H), "cudaMalloc d_dH");
        cudaCheck(cudaMalloc(&d_dW1, sizeof(float) * size_t(I) * H), "cudaMalloc d_dW1");
        cudaCheck(cudaMalloc(&d_db1, sizeof(float) * H), "cudaMalloc d_db1");
        cudaCheck(cudaMalloc(&d_dW2, sizeof(float) * size_t(H) * O), "cudaMalloc d_dW2");
        cudaCheck(cudaMalloc(&d_db2, sizeof(float) * O), "cudaMalloc d_db2");
        cudaCheck(cudaMalloc(&d_y, sizeof(uint8_t) * B), "cudaMalloc d_y");
        cudaCheck(cudaMalloc(&d_loss_sum, sizeof(float)), "cudaMalloc d_loss_sum");
        cudaCheck(cudaMalloc(&d_correct, sizeof(int)), "cudaMalloc d_correct");

        // Host batch buffers
        std::vector<float> Xb; std::vector<uint8_t> yb;
        std::vector<int> indices(tr_im.count);
        for (int i = 0; i < tr_im.count; ++i) indices[i] = i;

        const int steps_per_epoch = (tr_im.count + B - 1) / B;
        for (int epoch = 0; epoch < args.epochs; ++epoch) {
            shuffle_indices(indices, rng);
            double epoch_loss = 0.0;
            int epoch_correct = 0;
            int epoch_size = 0;

            for (int step = 0; step < steps_per_epoch; ++step) {
                int start = step * B;
                int bsz = std::min(B, tr_im.count - start);
                fill_batch_indices(tr_im, tr_lb, indices, start, bsz, Xb, yb);

                // H2D
                cudaCheck(cudaMemcpy(d_X, Xb.data(), sizeof(float) * size_t(bsz) * I, cudaMemcpyHostToDevice), "H2D X");
                cudaCheck(cudaMemcpy(d_y, yb.data(), sizeof(uint8_t) * bsz, cudaMemcpyHostToDevice), "H2D y");
                cudaCheck(cudaMemset(d_loss_sum, 0, sizeof(float)), "memset loss");
                cudaCheck(cudaMemset(d_correct, 0, sizeof(int)), "memset correct");

                // Forward
                launch_matmul(d_X, d_W1, d_H, bsz, I, H);
                launch_bias_add(d_H, d_b1, bsz, H);
                launch_relu(d_H, bsz * H);
                launch_matmul(d_H, d_W2, d_Z, bsz, H, O);
                launch_bias_add(d_Z, d_b2, bsz, O);
                launch_softmax(d_Z, d_P, bsz, O);

                // Backward: dZ in-place into d_P buffer, accumulate loss & acc
                cudaCheck(cudaMemcpy(d_dZ, d_P, sizeof(float) * size_t(bsz) * O, cudaMemcpyDeviceToDevice), "copy P->dZ");
                launch_ce_backward_metrics(d_dZ, d_y, bsz, O, d_loss_sum, d_correct);

                // dW2 = H^T @ dZ ; db2 = sum_rows(dZ)
                launch_matmul_AT_B(d_H, d_dZ, d_dW2, bsz, H, O);
                launch_reduce_rows_sum(d_dZ, d_db2, bsz, O);
                // dH = dZ @ W2^T
                launch_matmul_A_BT(d_dZ, d_W2, d_dH, bsz, O, H);
                // ReLU backward
                launch_relu_backward(d_dH, d_H, bsz * H);
                // dW1 = X^T @ dH ; db1 = sum_rows(dH)
                launch_matmul_AT_B(d_X, d_dH, d_dW1, bsz, I, H);
                launch_reduce_rows_sum(d_dH, d_db1, bsz, H);

                // SGD update (scale by batch size for mean gradients)
                float scale_lr = args.lr / float(bsz);
                launch_sgd_update(d_W2, d_dW2, scale_lr, H * O);
                launch_sgd_update(d_b2, d_db2, scale_lr, O);
                launch_sgd_update(d_W1, d_dW1, scale_lr, I * H);
                launch_sgd_update(d_b1, d_db1, scale_lr, H);

                // Read metrics
                cudaCheck(cudaDeviceSynchronize(), "sync batch end");
                float h_loss = 0.0f; int h_corr = 0;
                cudaCheck(cudaMemcpy(&h_loss, d_loss_sum, sizeof(float), cudaMemcpyDeviceToHost), "D2H loss");
                cudaCheck(cudaMemcpy(&h_corr, d_correct, sizeof(int), cudaMemcpyDeviceToHost), "D2H correct");
                epoch_loss += double(h_loss);
                epoch_correct += h_corr;
                epoch_size += bsz;

                if ((step + 1) % 100 == 0 || step + 1 == steps_per_epoch) {
                    double avg_loss = epoch_loss / double(epoch_size);
                    double acc = double(epoch_correct) / double(epoch_size);
                    std::cout << "Epoch " << (epoch + 1) << "/" << args.epochs
                              << " step " << (step + 1) << "/" << steps_per_epoch
                              << ": loss=" << avg_loss << ", acc=" << acc << "\n";
                }
            }

            // Evaluate on test set
            double test_loss = 0.0; int test_correct = 0; int test_size = 0;
            const int test_steps = (te_im.count + B - 1) / B;
            for (int step = 0; step < test_steps; ++step) {
                int start = step * B;
                int bsz = std::min(B, te_im.count - start);
                fill_batch_contiguous(te_im, te_lb, start, bsz, Xb, yb);

                cudaCheck(cudaMemcpy(d_X, Xb.data(), sizeof(float) * size_t(bsz) * I, cudaMemcpyHostToDevice), "H2D X test");
                cudaCheck(cudaMemcpy(d_y, yb.data(), sizeof(uint8_t) * bsz, cudaMemcpyHostToDevice), "H2D y test");
                cudaCheck(cudaMemset(d_loss_sum, 0, sizeof(float)), "memset loss test");
                cudaCheck(cudaMemset(d_correct, 0, sizeof(int)), "memset correct test");

                launch_matmul(d_X, d_W1, d_H, bsz, I, H);
                launch_bias_add(d_H, d_b1, bsz, H);
                launch_relu(d_H, bsz * H);
                launch_matmul(d_H, d_W2, d_Z, bsz, H, O);
                launch_bias_add(d_Z, d_b2, bsz, O);
                launch_softmax(d_Z, d_P, bsz, O);
                launch_ce_metrics(d_P, d_y, bsz, O, d_loss_sum, d_correct);

                cudaCheck(cudaDeviceSynchronize(), "sync test batch");
                float h_loss = 0.0f; int h_corr = 0;
                cudaCheck(cudaMemcpy(&h_loss, d_loss_sum, sizeof(float), cudaMemcpyDeviceToHost), "D2H loss test");
                cudaCheck(cudaMemcpy(&h_corr, d_correct, sizeof(int), cudaMemcpyDeviceToHost), "D2H correct test");
                test_loss += double(h_loss);
                test_correct += h_corr;
                test_size += bsz;
            }
            std::cout << "Epoch " << (epoch + 1) << " done. Train loss=" << (epoch_loss / epoch_size)
                      << ", Train acc=" << (double(epoch_correct) / epoch_size)
                      << ", Test loss=" << (test_loss / test_size)
                      << ", Test acc=" << (double(test_correct) / test_size) << "\n";
        }

        // Cleanup
        cudaFree(d_X); cudaFree(d_H); cudaFree(d_Z); cudaFree(d_P);
        cudaFree(d_dZ); cudaFree(d_dH);
        cudaFree(d_dW1); cudaFree(d_db1); cudaFree(d_dW2); cudaFree(d_db2);
        cudaFree(d_y); cudaFree(d_loss_sum); cudaFree(d_correct);
        cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_W2); cudaFree(d_b2);
        std::cout << "Training complete.\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
