# Multi-Layer Perceptron (Python, C & CUDA)

This project implements a **feedforward neural network** from scratch in **Python**, **C**, and **CUDA** to classify handwritten digits from the **MNIST dataset** (or any MNIST-like dataset).

Given the 784 pixels composing the image, an output between 0-9 is returned.

---

##  Purpose

The goal of this project is to **compare the performance** of a neural network across three computing environments:
- **Python:** High-level implementation using NumPy  
- **C:** execution on CPU
- **CUDA:** parallel execution using a NVIDIA GPU

---

### Deep Learning

All the deep learning knowledge used in this project was acquired from:

- [But what is a neural network? | Deep Learning Chapter 1](https://youtu.be/aircAruvnKk?si=PHU9qHdhoeXiNgWs)
- [Gradient descent, how neural networks learn | Deep Learning Chapter 2](https://youtu.be/IHZwWFHWa-w?si=wNbGbvr1jdYbdIsI)
- [Backpropagation, intuitively | Deep Learning Chapter 3](https://youtu.be/Ilg3gGewQ5U?si=ipjRU5Fj81SatClU)
- [Backpropagation calculus | Deep Learning Chapter 4](https://youtu.be/tIeHLnjs5U8?si=bq2zq2MaKKO03jq_)
- [Hands-On GPU Programming with Python and CUDA - Implementation of a Deep Neural Network](https://learning.oreilly.com/library/view/hands-on-gpu-programming/9781788993913/3562f1e0-a53d-470f-9b4d-94fa41b1b2fa.xhtml)

The topic was chosen because training the network involves an intensive workload and is highly parallelizable by nature.

Beneath I attach some notes about the architecture structure and the math that helped me during the implementation

---

#### Model Architecture

| Layer | Type | Size | Activation |
|-------|------|------|-------------|
| Input | Flattened image | 784 (28×28) | — |
| Hidden | Fully connected | 256 neurons | ReLU |
| Output | Fully connected | 10 neurons | Softmax |

- W1(HIDDENxINPUT)

- W2(OUTPUTxHIDDEN)

- b1 (HIDDENx1)

- b2 (OUTPUTx1)

- Z1 (HIDDENxN_IMAGES)

- Z2 (OUTPUTxN_IMAGES)

- INPUT (INPUT, N_IMAGE)

The network uses **ReLU activation** in the hidden layer and **Softmax** for the output classification layer.  
Loss is computed using **cross-entropy**, and optimization is performed with **gradient descent**.

I chose 256 for the Hidden Layer since I wanted to accentuate the workload and for performance optimization (Multiple of a warp, 32 threads, later explained).

---

#### Computation
##### 1. Forward Propagation

- Z₁ = W₁X + b₁, A₁ = ReLU(Z₁)

- Z₂ = W₂A₁ + b₂, A₂ = softmax(Z₂)

---

##### 2. Loss Function - Cross Entropy

- L = -(1/m) Σᵢ yᵢ log(ŷᵢ)

---

##### 3. Backpropagation

- Z2​=W2​A1​+b2​, A2​=softmax(Z2​)

Partial derivatives:

- dZ2 = A2 − Y

- dW2 = (1/m) · dZ2 · A1ᵀ

- db2 = (1/m) · Σ dZ2

- dA1 = W2ᵀ · dZ2

- dZ1 = dA1 * ReLU′(Z1)

- dW1 = (1/m) · dZ1 · Xᵀ

- db1 = (1/m) · Σ dZ1


Updates:

- W1 = W1 − α · dW1  
- b1 = b1 − α · db1  

- W2 = W2 − α · dW2  
- b2 = b2 − α · db2  

---

### GPU Programming

All the GPU Programming knowledge used in this project was acquired from:

- [An Even Easier Introduction to CUDA](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)
- [CUDA Doc](https://docs.nvidia.com/cuda/index.html)
- [cuBLAS Doc](https://docs.nvidia.com/cuda/cublas/index.html)
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM)
- [CUDA Programming Course – High-Performance Computing with GPUs](https://youtu.be/86FAWCzIe_4?si=xaUnOrmO3fr5HbS2)
- [GPU Glossary](https://modal.com/gpu-glossary)

---

#### Theory Summary

When developing with the GPU, the code can be executed by the host (CPU) or the device (GPU), these two exchange data. 

A function executed by the GPU is called kernel. 

The thread is the smallest unit of execution on the GPU. A warp is a group of threads that are scheduled together and execute in parallel. All threads in a warp (32 threads) are scheduled onto a single Streaming Multiprocessor (SM, the fundamental processing unit of an NVIDIA GPU.).

Blocks are the smallest unit of thread coordination exposed to programmers in the CUDA programming model. A thread block is a level of the CUDA programming model below a grid but above a thread. (If blockDim is a multiple of 32, no threads in the warp are idle).

The collection of threads created by the kernel is called grid. This can be one, two or three dimensional.

---

## Implementation

There are 5 implementations:

1) Python + NumPy
2) C
3) CUDA
4) CUDA optimized
5) CUDA optimized + cuBLAS

--- 

### Python + NumPy
The code is straightforward, easy to understand and all the matrix multiplications are handled by NumPy which is highly efficient. 

Resulting in:

Average forward propagation time: 0.179987s

Average backward propagation time: 0.226053s

(Ran 200 iterations)

---

### C
All the code has been rewritten in C with manual memory management, increasing the lines of code from ~100 (Python) to ~400 (C).
By how much will a more complicated implementation that manually allocates and deallocates memory improve our performance?

If we train our Neural Network, we obtain:

Average forward propagation time: 13.140208s

Average backward propagation time: 6.732860s

(Ran 10 iterations)

This results in our code running ~73x slower on forward and ~31x slower on backward.
Even though the forward step has fewer matrix multiplications than the backward step (two for the forward pass and three for the backward pass), it takes significantly more time because it struggles with the first multiplication:
W1 (256×41000) × X (41000×784).

Why is it so much slower? NumPy is optimized to work with matrices and takes advantage of parallelism.

---

### CUDA

This is the first version that uses the GPU. It was implemented by “translating” the main C functions to run in parallel. This version closely mirrors the C implementation without applying any additional optimizations. It was developed by optimizing the forward and backward steps individually, along with their corresponding functions in isolation.

In each iteration, the program allocates and deallocates GPU memory (cudaMalloc), copies all data between the host and device (cudaMemcpy), and synchronizes after every kernel call (cudaDeviceSynchronize). These operations introduce significant overhead and will be optimized in the next version.

Is this GPU implementation actually faster than a simple Python script?

Average forward propagation time: 0.048093s

Average backward propagation time: 0.078308s

(Ran 200 iterations)

This results in our code running ~3.75x faster on forward and ~2.9x faster on backward compared to Python.

---

### CUDA-optimized
Now the question is how faster can we go.

This version has several improvements:
- The GPU memory is just allocated before the training and deallocated after
- There is no cudaMemcpy from host to device and device to host during forward and backward, since the GPU memory is never deallocated, every iteration works with the same GPU addresses
- The cudaDeviceSynchronize happens only at the end of every step for computing the average times

Average forward propagation time: 0.014491s

Average backward propagation time: 0.037879s

(Ran 200 iterations)

This results in our code running ~12.4x faster on forward and ~6x faster on backward compared to Python and ~3.32x faster on forward and ~2.07x faster on backward compared to the previous version.

---

### CUDA + cuBLAS
Can we go faster? If so, how?

Right now, the matrix multiplications are "naive".

```
__global__ void naive_matmul_kernel(float *A, float *B, float *C, int m, int n, int k)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < k)
    {
        float sum = 0.0;
        for (int l = 0; l < n; l++)
        {
            sum += A[row * n + l] * B[l * k + col];
        }
        C[row * k + col] = sum;
    }
}
```

The main problems are:

1) CUDA’s memory is fastest when threads in a warp access consecutive memory locations. Right now, this is the case for rows but not for columns. If we slightly change our implementation by accessing consecutive columns we achieve a performance boost from 309.0 GFLOPs/s (Giga Floating Point Operations per Second) to 1986.5 GFLOP/s.

```
const int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
const int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);
```

2) Each thread repeatedly reads from A and B in global memory. To solve this we can switch to "tiling", we can load a "tile" (submatrix) of A and B from global memory to shared memory (one per SM), so warps will access data much faster (the benchmarks performed in [this paper](https://arxiv.org/abs/1804.06826) report 750GiB/s of global memory bandwidth, and 12,080GiB/s of shared memory bandwidth).

3) Arithmetic intensity can be increased by computing multiple values of C per thread.


All these optimization and further ones will end up with what cuBLAS implements for matrix multiplications. Going from 309 GFLOPs/s of the naive implementation to 23249.6 GFLOPs/s.


Average forward propagation time: 0.002429s

Average backward propagation time: 0.000328s

(Ran 200 iterations)

This results in our code running ~74.1x faster on forward and ~689.2x faster on backward compared to Python and ~6x faster on forward and ~115.5x faster on backward compared to the previous version.











