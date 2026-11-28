\# Experiment 6: Memory Optimization in CUDA



\*\*Course:\*\* Cloud / GPU Computing Laboratory  

\*\*Experiment No.:\*\* 6  

\*\*Experiment Title:\*\* Memory Optimization in CUDA  

\*\*Platform:\*\* Windows 11, CUDA Toolkit 13.4, Visual Studio 2022 Build Tools  

\*\*GPU:\*\* NVIDIA GeForce RTX 5060 Ti



\---



\## 1. Aim



To study and compare GPU memory access patterns by implementing uncoalesced and coalesced matrix transpose operations and to evaluate the performance of naive matrix multiplication using CUDA.



\## 2. Objectives



\- Understand global memory access and memory coalescing.

\- Implement uncoalesced matrix transpose using CUDA.

\- Implement coalesced matrix transpose using shared memory.

\- Understand shared memory and memory bank conflicts.

\- Implement naive matrix multiplication.

\- Measure execution time, memory bandwidth, and GFLOPS.

\- Verify GPU results against CPU reference results.



\## 3. Software and Hardware Requirements



\### Software Requirements

\- Windows 11

\- NVIDIA CUDA Toolkit 13.4

\- Visual Studio 2022 Build Tools

\- Python (for generating graphs)



\### Hardware Requirements

\- NVIDIA GeForce RTX 5060 Ti GPU

\- 16 GB GPU memory

\- Compatible CUDA-enabled system



\## 4. Theory



\### 4.1 Memory Coalescing



Memory coalescing is a technique used in CUDA to combine memory accesses from threads in a warp into fewer global memory transactions.



When adjacent threads access adjacent memory locations, memory access becomes more efficient.



\### 4.2 Uncoalesced Matrix Transpose



In an uncoalesced transpose, threads read data in a row-wise pattern but write data in a column-wise pattern.



This results in scattered global memory accesses and lower memory bandwidth.



\### 4.3 Coalesced Matrix Transpose



The coalesced transpose uses shared memory to improve memory access efficiency.



A shared memory tile is used to rearrange data before writing it back to global memory.



The implementation uses a padded tile of size:



`tile\[32]\[33]`



The extra column helps avoid shared-memory bank conflicts.



\### 4.4 Naive Matrix Multiplication



In naive matrix multiplication, each CUDA thread calculates one output matrix element.



Each output element is calculated by multiplying corresponding row and column elements and accumulating their products.



\## 5. Algorithms



\### Algorithm 1: Uncoalesced Matrix Transpose



1\. Initialize the input matrix.

2\. Allocate memory on the GPU.

3\. Launch the transpose kernel.

4\. Each thread reads one matrix element.

5\. Write the element to the transposed position.

6\. Measure execution time.

7\. Copy the result back and verify it.



\### Algorithm 2: Coalesced Matrix Transpose



1\. Initialize the input matrix.

2\. Allocate GPU global memory and shared memory.

3\. Load matrix elements into a shared memory tile.

4\. Synchronize threads using `\_\_syncthreads()`.

5\. Read the tile with swapped indices.

6\. Write the transposed elements to global memory.

7\. Measure execution time and verify the result.



\### Algorithm 3: Naive Matrix Multiplication



1\. Initialize matrices A and B.

2\. Allocate memory on the GPU.

3\. Launch the matrix multiplication kernel.

4\. Each thread calculates one output element.

5\. Multiply corresponding row and column elements.

6\. Accumulate the products.

7\. Store the result in matrix C.

8\. Verify the GPU result against the CPU reference.



\## 6. CUDA Source Code



The complete implementation is available in:



\[`exp6.cu`](exp6.cu)



The program contains the following CUDA kernels:



\- `transposeNaive()` – Implements uncoalesced matrix transpose.

\- `transposeCoalesced()` – Implements shared-memory-based coalesced transpose.

\- `matMulNaive()` – Implements naive matrix multiplication.



The source code also includes CUDA error checking, event-based execution-time measurement, CPU reference verification, memory bandwidth calculation, and GFLOPS calculation.



\### Important Code Concepts



\*\*Shared Memory Declaration:\*\*



`\_\_shared\_\_ float tile\[TILE]\[TILE + 1];`



\*\*Thread Synchronization:\*\*



`\_\_syncthreads();`



\*\*CUDA Event Timing:\*\*



`cudaEventRecord();`



`cudaEventElapsedTime();`



\## 7. Compilation and Execution



\### Step 1: Open Command Prompt



Navigate to the experiment folder:



```cmd

cd /d "%USERPROFILE%\\Documents\\Experiment6\_CUDA"

```



\### Step 2: Configure Visual Studio Compiler



```cmd

call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\Common7\\Tools\\VsDevCmd.bat" -arch=x64 -host\_arch=x64

```



\### Step 3: Compile the CUDA Program



```cmd

nvcc -O2 -o exp6.exe exp6.cu

```



\### Step 4: Execute with Custom Matrix Sizes



```cmd

exp6.exe 1024 256

```



\### Step 5: Execute with Default Matrix Sizes



```cmd

exp6.exe

```



Default sizes:



\- Matrix transpose: 4096 × 4096

\- Matrix multiplication: 1024 × 1024



\## 8. Execution Screenshots



\### Screenshot 1: Custom-Size Execution



Command: `exp6.exe 1024 256`



!\[Custom-size execution](screenshots/01\_custom\_execution.png)



\### Screenshot 2: Default-Size Execution



Command: `exp6.exe`



!\[Default-size execution](screenshots/02\_default\_execution.png)



\## 9. Graphical Results



The following graphs represent the actual default-size execution results obtained on the NVIDIA GeForce RTX 5060 Ti.



\### Graph 1: Matrix Transpose Execution Time



!\[Transpose execution time](graphs/01\_transpose\_execution\_time.png)



The coalesced transpose takes less execution time than the uncoalesced transpose.



\### Graph 2: Memory Bandwidth Comparison



!\[Memory bandwidth comparison](graphs/02\_transpose\_memory\_bandwidth.png)



The coalesced transpose achieves higher memory bandwidth due to more efficient global memory access.



\### Graph 3: Naive Matrix Multiplication Performance



!\[Naive matrix multiplication performance](graphs/03\_naive\_matmul\_performance.png)



The graph shows the performance of naive matrix multiplication in GFLOPS.



\## 10. Observation Table



\*\*GPU:\*\* NVIDIA GeForce RTX 5060 Ti  

\*\*Compute Capability:\*\* 12.0



\### Part A: Matrix Transpose (N = 4096)



| Parameter | Uncoalesced | Coalesced |

|---|---:|---:|

| Execution Time | 0.789 ms | 0.412 ms |

| Memory Bandwidth | 170.1 GB/s | 325.6 GB/s |

| Validation | PASS | PASS |



\*\*Transpose Speedup:\*\*



1.91×



\### Part B: Naive Matrix Multiplication (N = 1024)



| Parameter | Result |

|---|---:|

| Execution Time | 1.538 ms |

| Performance | 1396.3 GFLOPS |

| Validation | PASS |



\### Custom-Size Execution Results



| Parameter | Result |

|---|---:|

| Transpose Matrix Size | 1024 × 1024 |

| Uncoalesced Execution Time | 0.050 ms |

| Coalesced Execution Time | 0.017 ms |

| Uncoalesced Bandwidth | 169.0 GB/s |

| Coalesced Bandwidth | 481.6 GB/s |

| Transpose Speedup | 2.85× |

| Matrix Multiplication Size | 256 × 256 |

| Naive Matmul Execution Time | 0.030 ms |

| Naive Matmul Performance | 1129.4 GFLOPS |

| Validation | All PASS |



\## 11. Result



The CUDA memory optimization experiment was successfully implemented and executed on the NVIDIA GeForce RTX 5060 Ti GPU.



Both uncoalesced and coalesced matrix transpose implementations produced correct results. The coalesced implementation achieved higher memory bandwidth and lower execution time.



Naive matrix multiplication was also successfully executed and verified against the CPU reference implementation.



\## 12. Conclusion



This experiment demonstrated the importance of efficient memory access patterns in CUDA programming.



The coalesced matrix transpose performed better than the uncoalesced transpose because it improved global memory access efficiency using shared memory.



The experiment also demonstrated how CUDA events can be used to measure GPU execution time and how memory bandwidth and GFLOPS can be used to evaluate GPU performance.



Thus, memory coalescing and shared memory are important techniques for improving CUDA application performance.



\---



\*\*End of Experiment 6\*\*

