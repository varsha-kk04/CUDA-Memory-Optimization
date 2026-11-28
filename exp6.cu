
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define TILE 32
#define BLK 16

// CUDA error checking
#define CHECK(call) do { \
    cudaError_t cudaStatus_ = (call); \
    if (cudaStatus_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n", \
                cudaGetErrorString(cudaStatus_), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)


// ============================================================
// KERNEL 1: UNCOALESCED MATRIX TRANSPOSE
// ============================================================

__global__ void transposeNaive(
    const float *in,
    float *out,
    int N)
{
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < N && y < N)
    {
        out[x * N + y] = in[y * N + x];
    }
}


// ============================================================
// KERNEL 2: COALESCED MATRIX TRANSPOSE
// Uses shared memory and padding
// ============================================================

__global__ void transposeCoalesced(
    const float *in,
    float *out,
    int N)
{
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < N && y < N)
    {
        tile[threadIdx.y][threadIdx.x] =
            in[y * N + x];
    }

    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;

    if (x < N && y < N)
    {
        out[y * N + x] =
            tile[threadIdx.x][threadIdx.y];
    }
}


// ============================================================
// KERNEL 3: NAIVE MATRIX MULTIPLICATION
// C = A x B
// ============================================================

__global__ void matMulNaive(
    const float *A,
    const float *B,
    float *C,
    int N)
{
    int row = blockIdx.y * BLK + threadIdx.y;
    int col = blockIdx.x * BLK + threadIdx.x;

    if (row < N && col < N)
    {
        float sum = 0.0f;

        for (int k = 0; k < N; k++)
        {
            sum += A[row * N + k] * B[k * N + col];
        }

        C[row * N + col] = sum;
    }
}


// ============================================================
// HOST HELPER: CUDA EVENT TIMING FOR TRANSPOSE
// coalesced = false -> Naive transpose
// coalesced = true  -> Coalesced transpose
// ============================================================

float timeTranspose(
    bool coalesced,
    dim3 g,
    dim3 b,
    const float *in,
    float *out,
    int N,
    int reps)
{
    cudaEvent_t s, e;

    CHECK(cudaEventCreate(&s));
    CHECK(cudaEventCreate(&e));

    CHECK(cudaMemset(
        out, 0, (size_t)N * N * sizeof(float)
    ));

    // Warm-up launch
    if (coalesced)
        transposeCoalesced<<<g, b>>>(in, out, N);
    else
        transposeNaive<<<g, b>>>(in, out, N);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // Start timing
    CHECK(cudaEventRecord(s));

    for (int r = 0; r < reps; r++)
    {
        if (coalesced)
            transposeCoalesced<<<g, b>>>(in, out, N);
        else
            transposeNaive<<<g, b>>>(in, out, N);
    }

    CHECK(cudaEventRecord(e));
    CHECK(cudaEventSynchronize(e));

    float ms;

    CHECK(cudaEventElapsedTime(&ms, s, e));

    CHECK(cudaEventDestroy(s));
    CHECK(cudaEventDestroy(e));

    return ms / reps;
}


// ============================================================
// VERIFY TRANSPOSE RESULT
// ============================================================

bool checkTranspose(
    const float *in,
    const float *out,
    int N)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            if (out[j * N + i] != in[i * N + j])
                return false;
        }
    }

    return true;
}


// ============================================================
// VERIFY MATRIX MULTIPLICATION
// Compares 20 random elements with CPU reference
// ============================================================

bool checkMatMul(
    const float *A,
    const float *B,
    const float *C,
    int N)
{
    for (int t = 0; t < 20; t++)
    {
        int i = rand() % N;
        int j = rand() % N;

        double ref = 0.0;

        for (int k = 0; k < N; k++)
        {
            ref += (double)A[i * N + k] *
                   B[k * N + j];
        }

        if (fabs(ref - C[i * N + j]) >
            1e-3 * fabs(ref) + 1e-3)
        {
            return false;
        }
    }

    return true;
}


// ============================================================
// MAIN FUNCTION
// ============================================================

int main(int argc, char **argv)
{
    int NT = 4096;
    int NM = 1024;

    // Optional command-line matrix sizes
    if (argc > 1) NT = atoi(argv[1]);
    if (argc > 2) NM = atoi(argv[2]);

    if (NT <= 0 || NM <= 0)
    {
        printf("Matrix sizes must be positive.\n");
        return 1;
    }

    // Display GPU information
    cudaDeviceProp prop;

    CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("GPU: %s (compute capability %d.%d)\n",
           prop.name, prop.major, prop.minor);


    // ========================================================
    // PART A: MATRIX TRANSPOSE
    // ========================================================

    size_t bytesT = (size_t)NT * NT * sizeof(float);

    float *h_in = (float *)malloc(bytesT);
    float *h_out = (float *)malloc(bytesT);

    if (h_in == NULL || h_out == NULL)
    {
        printf("Host memory allocation failed for transpose.\n");
        return 1;
    }

    // Initialize input matrix
    for (size_t i = 0; i < (size_t)NT * NT; i++)
    {
        h_in[i] = (float)(i % 1000);
    }

    float *d_in, *d_out;

    CHECK(cudaMalloc(&d_in, bytesT));
    CHECK(cudaMalloc(&d_out, bytesT));

    // Copy input matrix from CPU to GPU
    CHECK(cudaMemcpy(
        d_in, h_in, bytesT,
        cudaMemcpyHostToDevice
    ));

    // Configure transpose grid and block
    dim3 blockT(TILE, TILE);

    dim3 gridT(
        (NT + TILE - 1) / TILE,
        (NT + TILE - 1) / TILE
    );

    // Run uncoalesced transpose
    float tN = timeTranspose(
        false, gridT, blockT,
        d_in, d_out, NT, 20
    );

    CHECK(cudaMemcpy(
        h_out, d_out, bytesT,
        cudaMemcpyDeviceToHost
    ));

    bool okN = checkTranspose(h_in, h_out, NT);

    // Run coalesced transpose
    float tC = timeTranspose(
        true, gridT, blockT,
        d_in, d_out, NT, 20
    );

    CHECK(cudaMemcpy(
        h_out, d_out, bytesT,
        cudaMemcpyDeviceToHost
    ));

    bool okC = checkTranspose(h_in, h_out, NT);

    // Calculate effective bandwidth
    double gbN = 2.0 * bytesT / (tN * 1e6);
    double gbC = 2.0 * bytesT / (tC * 1e6);

    // Display transpose results
    printf("\n=== PART A: Matrix transpose (N = %d) ===\n", NT);

    printf("Uncoalesced : %8.3f ms | %7.1f GB/s | %s\n",
           tN, gbN, okN ? "PASS" : "FAIL");

    printf("Coalesced   : %8.3f ms | %7.1f GB/s | %s\n",
           tC, gbC, okC ? "PASS" : "FAIL");

    printf("Speedup (uncoalesced / coalesced) = %.2fx\n",
           tN / tC);


    // ========================================================
    // PART B: NAIVE MATRIX MULTIPLICATION
    // ========================================================

    size_t bytesM = (size_t)NM * NM * sizeof(float);

    float *hA = (float *)malloc(bytesM);
    float *hB = (float *)malloc(bytesM);
    float *hC = (float *)malloc(bytesM);

    if (hA == NULL || hB == NULL || hC == NULL)
    {
        printf("Host memory allocation failed for matmul.\n");
        return 1;
    }

    // Initialize matrices A and B
    for (size_t i = 0; i < (size_t)NM * NM; i++)
    {
        hA[i] = rand() / (float)RAND_MAX;
        hB[i] = rand() / (float)RAND_MAX;
    }

    float *dA, *dB, *dC;

    CHECK(cudaMalloc(&dA, bytesM));
    CHECK(cudaMalloc(&dB, bytesM));
    CHECK(cudaMalloc(&dC, bytesM));

    // Copy input matrices to GPU
    CHECK(cudaMemcpy(
        dA, hA, bytesM,
        cudaMemcpyHostToDevice
    ));

    CHECK(cudaMemcpy(
        dB, hB, bytesM,
        cudaMemcpyHostToDevice
    ));

    // Configure matrix multiplication grid and block
    dim3 block(BLK, BLK);

    dim3 grid(
        (NM + BLK - 1) / BLK,
        (NM + BLK - 1) / BLK
    );

    cudaEvent_t s, e;

    CHECK(cudaEventCreate(&s));
    CHECK(cudaEventCreate(&e));

    // Warm-up launch
    matMulNaive<<<grid, block>>>(dA, dB, dC, NM);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // Repeat matrix multiplication 5 times
    int reps = 5;

    CHECK(cudaEventRecord(s));

    for (int r = 0; r < reps; r++)
    {
        matMulNaive<<<grid, block>>>(dA, dB, dC, NM);
    }

    CHECK(cudaEventRecord(e));
    CHECK(cudaEventSynchronize(e));

    float ms;

    CHECK(cudaEventElapsedTime(&ms, s, e));

    float tM = ms / reps;

    // Copy output matrix back to CPU
    CHECK(cudaMemcpy(
        hC, dC, bytesM,
        cudaMemcpyDeviceToHost
    ));

    // Verify matrix multiplication
    bool okM = checkMatMul(hA, hB, hC, NM);

    // Calculate GFLOPS
    double gflops =
        2.0 * NM * NM * (double)NM / (tM * 1e6);

    // Display matrix multiplication results
    printf("\n=== PART B: Naive matrix multiplication (N = %d) ===\n",
           NM);

    printf("Naive matmul: %8.3f ms | %7.1f GFLOPS | %s\n",
           tM, gflops, okM ? "PASS" : "FAIL");

    CHECK(cudaEventDestroy(s));
    CHECK(cudaEventDestroy(e));


    // ========================================================
    // SUMMARY
    // ========================================================

    printf("\n=== SUMMARY ===\n");

    printf("Transpose uncoalesced : %.3f ms\n", tN);
    printf("Transpose coalesced   : %.3f ms\n", tC);
    printf("Naive matmul          : %.3f ms\n", tM);


    // ========================================================
    // FREE GPU AND CPU MEMORY
    // ========================================================

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));

    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));

    free(h_in);
    free(h_out);

    free(hA);
    free(hB);
    free(hC);

    return 0;
}
