# Multi-Layer Perceptron (Python, C & CUDA)

This project implements a **feedforward neural network** from scratch in **Python**, **C**, and **CUDA** to classify handwritten digits from the **MNIST dataset** (or any MNIST-like dataset).

Given the 784 pixels composing the image an output between 0-9 is returned.

---

##  Purpose

The goal of this project is to **compare the performance** of a neural network across three computing environments:
- **Python:** High-level implementation using NumPy  
- **C:** execution on CPU
- **CUDA:** parallel execution using a NVIDIA GPU

---

### Deep Learning

All the deep learning knowledge used in this project was acquired by following:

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

W1(HIDDENxINPUT), W2(OUTPUTxHIDDEN), b1 (HIDDENx1), b2 (OUTPUTx1), Z1 (HIDDENxN_IMAGES), Z2 (OUTPUTxN_IMAGES), INPUT (INPUT, N_IMAGE)

The network uses **ReLU activation** in the hidden layer and **Softmax** for the output classification layer.  
Loss is computed using **cross-entropy**, and optimization is performed with **gradient descent**.

I chose 256 for the Hidden Layer since I wanted to accentuate the workload and for performance optimization (Multiple of a warp, 32 threads, later explained).

---

#### Computation
##### 1. Forward Propagation

Z₁ = W₁X + b₁, A₁ = ReLU(Z₁)

Z₂ = W₂A₁ + b₂, A₂ = softmax(Z₂)

---

##### 2. Loss Function - Cross Entropy

L = -(1/m) Σᵢ yᵢ log(ŷᵢ)

---

##### 3. Backpropagation

Z2​=W2​A1​+b2​, A2​=softmax(Z2​)

Partial derivatives:

dZ2 = A2 − Y

dW2 = (1/m) · dZ2 · A1ᵀ

db2 = (1/m) · Σ dZ2

dA1 = W2ᵀ · dZ2

dZ1 = dA1 * ReLU′(Z1)

dW1 = (1/m) · dZ1 · Xᵀ

db1 = (1/m) · Σ dZ1


Updates:

W1 = W1 − α · dW1  
b1 = b1 − α · db1  

W2 = W2 − α · dW2  
b2 = b2 − α · db2  

---

### GPU Programming

All the GPU Programming knowledge used in this project was acquired by following:

- [An Even Easier Introduction to CUDA](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)
- [CUDA Doc](https://docs.nvidia.com/cuda/index.html)
- [cuBLAS Doc](https://docs.nvidia.com/cuda/cublas/index.html)
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM)
- [CUDA Programming Course – High-Performance Computing with GPUs](https://youtu.be/86FAWCzIe_4?si=xaUnOrmO3fr5HbS2)
- [GPU Glossary](https://modal.com/gpu-glossary)

---

#### Theory Summary

When developing with the GPU, the code can be executed by host (CPU) or device (GPU), these two exchange data. 

A function executed by the GPU is called kernel. 

The thread is the smallest unit of execution on the GPU. A warp is a group of threads that are scheduled together and execute in parallel. All threads in a warp (32 threads) are scheduled onto a single Streaming Multiprocessor (SM, the fundamental processing unit of an NVIDIA GPU.).

Blocks are the smallest unit of thread coordination exposed to programmers in the CUDA programming model. A thread block is a level of the CUDA programming model below a grid but above a thread. (If blockDim is a multiple of 32, no threads in the warp are idle).

The collection of thread created by the kernel is called grid. This can be one two or three dimensional.

---

## Implementation

There are 5 implementations:

1) Python + NumPy
2) C
3) Cuda 
4) Cuda optimized
5) Cuda optimized + cuBLAS


