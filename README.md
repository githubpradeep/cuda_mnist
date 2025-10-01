MNIST CUDA Project

This folder hosts a from-scratch CUDA implementation to train an MLP on MNIST, using only custom CUDA kernels (no cuBLAS/cuDNN).

Data layout
- Place the original IDX files here (or provide `--data_dir` to another folder):
  - train-images-idx3-ubyte
  - train-labels-idx1-ubyte
  - t10k-images-idx3-ubyte
  - t10k-labels-idx1-ubyte

Build
- Example: `nvcc -O2 -std=c++17 -arch=sm_70 -o mnist_mlp mnist/mnist_mlp.cu`
  - Adjust `sm_70` to your GPU (`sm_75`, `sm_80`, etc.)

Get the data
- One-liner (script): `bash mnist/download_mnist.sh mnist`
- Or let the program download if missing: add `--download` to the commands below.

Run
- Data check: `./mnist_mlp --data_dir mnist --check`
  - Loads the IDX files and prints dataset shapes. No training is performed in this mode.
- Forward-only test: `./mnist_mlp --data_dir mnist --forward --batch 256 --hidden 128`
  - Runs a single forward pass and prints loss/accuracy (randomly initialized weights).
- Train: `./mnist_mlp --data_dir mnist --batch 256 --hidden 128 --epochs 3 --lr 0.1`
  - Trains a 784→128→10 MLP with SGD and reports train/test metrics each epoch.

Auto-download example
- Data check with auto-download: `./mnist_mlp --data_dir mnist --download --check`
- Train with auto-download: `./mnist_mlp --data_dir mnist --download --batch 256 --hidden 128 --epochs 3 --lr 0.1`

Next steps
- The initial commit provides the dataset loader and program scaffold.
- Training, forward/backward kernels, and optimizer will be added next.
