From-Scratch MNIST MLP on CUDA: Math, Code, and Training

Why write a neural net in raw CUDA? Because it forces you to own the fundamentals: data layout, kernel launch configuration, memory throughput, numerical stability, and the math of backprop. This post walks through a complete, minimal-yet-solid MNIST multilayer perceptron (MLP) implemented with custom CUDA kernels — no cuBLAS/cuDNN — all in the repo’s `mnist/` folder.

What we build
- Model: 784 → 128 → 10 MLP
- Activations: ReLU; Output: Softmax + Cross-Entropy
- Optimizer: SGD
- Precision: float32
- Data: IDX-format MNIST, auto-downloaded on demand

Where the code lives
- Main program and kernels: `mnist/mnist_mlp.cu`
- Data download helper: `mnist/download_mnist.sh`
- Usage and quickstart: `mnist/README.md`

File references below point to exact start lines (e.g., `mnist/mnist_mlp.cu:211`).


Math And Algorithm (Step-by-Step)
---------------------------------

Notation and shapes
- Batch size `B`, input dims `I = 784`, hidden `H`, classes `O = 10`.
- `X ∈ R^{B×I}`, `W1 ∈ R^{I×H}`, `b1 ∈ R^{H}`, `Hid ∈ R^{B×H}`
- `W2 ∈ R^{H×O}`, `b2 ∈ R^{O}`, `Z ∈ R^{B×O}`, `P ∈ R^{B×O}`
- One-hot labels `Y_onehot ∈ R^{B×O}` from integer labels `y ∈ {0..9}^B`.

Forward
1) Linear 1: `H_lin = X @ W1 + b1`
2) ReLU: `Hid = max(H_lin, 0)` (elementwise)
3) Linear 2: `Z = Hid @ W2 + b2`
4) Softmax (row-wise): `P[i,j] = exp(Z[i,j] - m_i) / Σ_k exp(Z[i,k] - m_i)`, with `m_i = max_j Z[i,j]` for stability
5) Cross-entropy loss: `L = (1/B) Σ_i -log P[i, y_i]`

Backward
1) Softmax + CE: `dZ = P - Y_onehot` (fused simplification)
2) `dW2 = Hid^T @ dZ`, `db2 = row_sum(dZ)`
3) `dH = dZ @ W2^T`
4) ReLU back: `dH = dH * (Hid > 0)` (use forward output as mask)
5) `dW1 = X^T @ dH`, `db1 = row_sum(dH)`
6) SGD: `W1 -= lr * dW1/B`, `b1 -= lr * db1/B`, `W2 -= lr * dW2/B`, `b2 -= lr * db2/B`

Pseudocode (one training step)
```
Hid = relu(X @ W1 + b1)
Z   = Hid @ W2 + b2
P   = softmax(Z)
dZ  = P; dZ[range(B), y] -= 1
dW2 = Hid^T @ dZ; db2 = row_sum(dZ)
dH  = dZ @ W2^T
dH *= (Hid > 0)
dW1 = X^T @ dH; db1 = row_sum(dH)
SGD update params (scale by 1/B)
```


1) Dataset: IDX, loader, and auto-download
------------------------------------------

MNIST ships as four files in the IDX binary format: images and labels for train and test splits. The loader reads these files, verifies headers, normalizes images to [0,1], and keeps labels as uint8 class IDs.

- Loader helpers: `mnist/mnist_mlp.cu:44` (images), `mnist/mnist_mlp.cu:62` (labels)
- Count sanity check: `mnist/mnist_mlp.cu:75`

Auto-download
- CLI flag `--download` triggers a check-and-fetch routine that ensures all four files are present.
- Entry: `mnist/mnist_mlp.cu:130` `ensure_mnist_files(...)`
- Script: `mnist/download_mnist.sh`

Why normalize on CPU?
- The dataset fits easily in host memory, and normalization is bandwidth-bound; the result (float32 in [0,1]) is convenient to copy by batch to the GPU.


2) Memory layout and shapes
---------------------------

All tensors are row-major:
- Batch inputs: `X[B, 784]`
- First layer: `W1[784, H]`, `b1[H]`, hidden `H[B, H]`
- Second layer: `W2[H, 10]`, `b2[10]`, logits `Z[B, 10]`, probs `P[B, 10]`

We allocate and reuse device buffers for all intermediates and gradients within the training loop to avoid repeated `cudaMalloc`.


3) Forward pass kernels
-----------------------

Linear 1/2 (GEMM)
- Math: `C = A @ B` with `A[M,K]`, `B[K,N]`, `C[M,N]`.
- Code: `mnist/mnist_mlp.cu:184` `matmul_naive(A,B,C,M,K,N)` maps one thread to one `C[row,col]`:
  - `row = blockIdx.y*blockDim.y + threadIdx.y`
  - `col = blockIdx.x*blockDim.x + threadIdx.x`
  - Accumulate `acc += A[row*K + k] * B[k*N + col]` for `k=0..K-1`
  - Store `C[row*N + col] = acc`
- Launcher: `mnist/mnist_mlp.cu:369` `launch_matmul(...)` uses 16×16 blocks.

GEMM (naive)
- `C = A @ B` with `A[M,K]`, `B[K,N]`, `C[M,N]`
- Kernel: `mnist/mnist_mlp.cu:184` `matmul_naive(...)`
- Launcher: `mnist/mnist_mlp.cu:369` `launch_matmul(...)`

Bias add (row-wise)
- `Y[i, j] += b[j]`
- Kernel: `mnist/mnist_mlp.cu:197` `add_bias_rowwise(...)`
- Launcher: `mnist/mnist_mlp.cu:376` `launch_bias_add(...)`

ReLU
- Forward: `Y = max(X, 0)` in-place
- Kernel: `mnist/mnist_mlp.cu:206` `relu_inplace(...)`
- Launcher: `mnist/mnist_mlp.cu:386` `launch_relu(...)`

Softmax (stable, row-wise)
- Computes per-row: subtract max, exponentiate, sum, normalize
- Kernel: `mnist/mnist_mlp.cu:211` `softmax_stable_rows(...)`
- Launcher: `mnist/mnist_mlp.cu:392` `launch_softmax(...)`
  - One block per row; 128 threads cooperate:
    1) Reduce max across the row into shared memory
    2) Compute `exp(z - max)` and reduce sum across the row
    3) Normalize each element by the row sum

Cross-entropy metrics (forward-only mode)
- Accumulates loss and accuracy from probabilities
- Kernel: `mnist/mnist_mlp.cu:253` `ce_loss_and_acc(...)`
- Launcher: `mnist/mnist_mlp.cu:399` `launch_ce_metrics(...)`

Numerical stability notes
- Always subtract the per-row max before exponentiation.
- Clamp probabilities before `log` with a small epsilon (e.g., `1e-12`).


4) Backward pass and gradients
------------------------------

Softmax + Cross-Entropy fusion
- For a row, with softmax probs `p` and true class `y`, the gradient w.r.t. logits `z` is simply `dZ = p - one_hot(y)`.
- Fused kernel (also accumulates loss/acc): `mnist/mnist_mlp.cu:273` `ce_backward_and_metrics(...)`
- Launcher: `mnist/mnist_mlp.cu:405` `launch_ce_backward_metrics(...)`
- Call site in training loop: `mnist/mnist_mlp.cu:674`–`mnist/mnist_mlp.cu:677`

Code details
- `ce_backward_and_metrics` loops over classes for each sample, subtracts 1 at the true label, and overwrites `P` with `dZ`. It also does stability clamp before `log` and computes predicted argmax to accumulate accuracy.

GEMM variants for backprop
- `dW2 = H^T @ dZ` where `H[B,H]`, `dZ[B,O]`
  - Kernel: `mnist/mnist_mlp.cu:302` `matmul_AT_B(...)`
  - Launcher: `mnist/mnist_mlp.cu:411` `launch_matmul_AT_B(...)`
- `dH = dZ @ W2^T` where `dZ[B,O]`, `W2[H,O]`
  - Kernel: `mnist/mnist_mlp.cu:316` `matmul_A_BT(...)`
  - Launcher: `mnist/mnist_mlp.cu:417` `launch_matmul_A_BT(...)`
- `db` reductions (sum over batch)
  - Kernel: `mnist/mnist_mlp.cu:330` `reduce_rows_sum(...)`
  - Launcher: `mnist/mnist_mlp.cu:423` `launch_reduce_rows_sum(...)`

ReLU backward
- Uses forward output (post-activation) as the mask: if `H > 0`, pass gradient, else zero.
- Kernel: `mnist/mnist_mlp.cu:340` `relu_backward_inplace(...)`
- Launcher: `mnist/mnist_mlp.cu:429` `launch_relu_backward(...)`

SGD update
- Math: `param -= lr * grad`
- Kernel: `mnist/mnist_mlp.cu:345` `sgd_update(...)`
- Launcher: `mnist/mnist_mlp.cu:435` `launch_sgd_update(...)`

First layer grads
- `dW1 = X^T @ dH`
- `db1 = sum_rows(dH)`

Parameter updates
- SGD update: `param -= lr * grad`
- Kernel: `mnist/mnist_mlp.cu:345` `sgd_update(...)`
- Launcher: `mnist/mnist_mlp.cu:435` `launch_sgd_update(...)`


5) Host orchestration and training loop
---------------------------------------

Argument parsing and flags
- Struct: `mnist/mnist_mlp.cu:83`
- Parser: `mnist/mnist_mlp.cu:95`
- Useful flags: `--data_dir`, `--download`, `--batch`, `--hidden`, `--epochs`, `--lr`, `--seed`, `--forward`, `--check`

Batching and shuffling
- Contiguous batch copy for evaluation: `mnist/mnist_mlp.cu:260` `fill_batch_contiguous(...)`
- Shuffle indices (LCG RNG) and gather for training: `mnist/mnist_mlp.cu:452` `shuffle_indices(...)`, `mnist/mnist_mlp.cu:459` `fill_batch_indices(...)`

Forward-only mode
- Quick sanity check with random weights, prints loss/accuracy for a single batch.
- Branch: `mnist/mnist_mlp.cu:596` (forward-only path begins earlier at 560; see `Forward-only: ...` log and early return)

Full training loop
- Training phase: `mnist/mnist_mlp.cu:596` onward
- Each step does:
  1) Copy batch `X` and `y` to device
  2) Forward: `X W1 + b1 → ReLU → (H W2 + b2) → softmax`
  3) Backward: `dZ = P - one_hot(y)`; compute `dW2, db2, dH`; ReLU backward; compute `dW1, db1`
  4) SGD updates on `W1, b1, W2, b2`
  5) Accumulate loss/acc for logging
- Evaluation loop mirrors the forward pass and metrics accumulation over the test set.

CLI and reproducibility
- Arguments struct: `mnist/mnist_mlp.cu:83` with defaults (batch, hidden, epochs, lr, seed, download)
- Parser: `mnist/mnist_mlp.cu:95` handles `--data_dir`, `--download`, `--forward`, `--check`, `--batch`, `--hidden`, `--epochs`, `--lr`, `--seed`
- Shuffling uses a simple LCG for deterministic runs given `--seed`.


6) Launch configuration and memory access
-----------------------------------------

Block sizes
- Matmul and bias: `dim3(16,16)` blocks for clarity (coalesced on rows, modest occupancy)
- Elementwise/reduction kernels: 128–256 threads per block
- Softmax: one block per row, 128 threads, shared memory for max/sum reductions

Coalescing and tiling
- The naive GEMMs are intentionally simple. For performance, replace them with tiled shared-memory GEMMs (see `tiled_matmul.cu` in the repo) or fuse bias+activation where practical.
- The rest of the kernels already read/write linearly across rows for coalesced access.

Shared memory
- Softmax uses a shared buffer to reduce max and sum per row safely and efficiently.

Indexing recap (code ↔ math)
- Matmul forward/backward kernels use 2D blocks where each thread computes one output element, looping over the inner dimension for accumulation.
- Bias add and reductions are 1D/2D grids with coalesced row-major access.
- ReLU kernels are 1D grids that map thread `i` to element `X[i]`.


7) Numerical stability and correctness checks
---------------------------------------------

Stability
- Softmax subtracts per-row max to prevent overflow.
- Cross-entropy clamps probabilities before log to avoid `-inf`.

Sanity checks
- Forward-only mode (`--forward`) should yield ~2.30 loss and ~10% accuracy on random weights for a typical batch.
- Overfit a tiny subset (e.g., 512 examples, a few epochs) to confirm the model can drive the loss down.

Debugging tips
- After each kernel launch, the code checks `cudaPeekAtLastError()`; if you add new kernels, keep this pattern.
- Use `cudaDeviceSynchronize()` strategically to pinpoint failing kernels.
- `cuda-memcheck ./mnist_mlp ...` is invaluable for out-of-bounds and race detection.

Unit sanity tests (easy to add)
- Check that `softmax_stable_rows` rows sum to 1 (up to small epsilon).
- Verify numerical gradient for a few entries in `W1`/`W2` by finite differences on tiny tensors (e.g., B=2, I=4, H=3, O=2).


8) Building and running
-----------------------

Build
- `nvcc -O2 -std=c++17 -arch=sm_70 -o mnist_mlp mnist/mnist_mlp.cu`
- Adjust `-arch` for your GPU (e.g., `sm_75`, `sm_80`).

Get data automatically
- `./mnist_mlp --data_dir mnist --download --check`
- Or run `bash mnist/download_mnist.sh mnist` once, then drop `--download`.

Run
- Forward test: `./mnist_mlp --data_dir mnist --forward --batch 256 --hidden 128`
- Train: `./mnist_mlp --data_dir mnist --batch 256 --hidden 128 --epochs 3 --lr 0.1`


9) Performance roadmap
----------------------

Immediate wins
- Swap naive GEMMs with tiled shared-memory kernels (see `tiled_matmul.cu`).
- Fuse bias add + ReLU into the GEMM epilogue to reduce memory traffic.
- Use pinned host buffers and overlap H2D with compute using CUDA streams.

Further improvements
- Mixed precision (FP16/TF32) with care for accumulation.
- Momentum/Adam optimizers.
- Larger hidden sizes; test batch 512+.

Optional: Swap in tiled matmul
- You can replace `matmul_naive`, `matmul_AT_B`, and `matmul_A_BT` with tiled versions from your `tiled_matmul.cu` and expose a flag `--tiled` to switch at runtime. Keep the same signatures and shapes; only the kernel bodies and launchers change.


10) Why fuse softmax + cross-entropy?
-------------------------------------

The gradient of softmax followed by cross-entropy has a remarkable simplification:

For logits `z`, probabilities `p = softmax(z)`, and one-hot target `y`, the derivative of the loss w.r.t. `z` is

    dL/dz = p − y

This means you don’t need to compute the Jacobian of softmax explicitly. The code leverages this by overwriting the probability buffer with `dZ` in-place.
- Kernel: `mnist/mnist_mlp.cu:273`
- Training loop call: `mnist/mnist_mlp.cu:676`


11) What to read next
---------------------

- CUDA Programming Guide sections on memory coalescing and shared memory reductions
- Matrix tiling strategies and register blocking
- Numerical stability tricks in neural nets (log-sum-exp, Kahan summation)


Appendix: End-to-end pass at a glance
-------------------------------------

Forward
1) `H = ReLU(X @ W1 + b1)`
2) `Z = H @ W2 + b2`
3) `P = softmax(Z)`
4) `loss = mean(-log P[range(B), y])`

Backward
1) `dZ = P - one_hot(y)`
2) `dW2 = H^T @ dZ`; `db2 = row_sum(dZ)`
3) `dH = dZ @ W2^T`
4) `dH *= H > 0` (ReLU mask)
5) `dW1 = X^T @ dH`; `db1 = row_sum(dH)`
6) SGD update on all params

All of the above maps one-to-one to kernels and simple launchers in `mnist/mnist_mlp.cu`. Start with the forward-only mode to sanity check shapes and numerics, then flip to training and watch the accuracy climb.
