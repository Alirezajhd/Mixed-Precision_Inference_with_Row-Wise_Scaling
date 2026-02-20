/*******************************************************************************
 * MIXED-PRECISION NEURAL NETWORK INFERENCE ON GPU
 * 
 * PROJECT GOALS:
 * ==============
 * 1. Runtime & Throughput Analysis:
 *    - Measure execution time (milliseconds) for FP32 vs FP16
 *    - Calculate throughput (samples processed per second)
 *    - Compare speedup factor (FP32_time / FP16_time)
 * 
 * 2. Memory Bandwidth Usage:
 *    - Measure actual memory bandwidth (GB/s)
 *    - Calculate memory footprint reduction (FP32 vs FP16)
 *    - Analyze memory traffic patterns
 * 
 * 3. Numerical Accuracy:
 *    - Compare FP16 results against FP32 baseline
 *    - Measure maximum absolute error
 *    - Verify correctness with error thresholds
 * 
 * 4. Mixed-Precision Strategy:
 *    - Use FP16 for storage (50% memory savings)
 *    - Use FP32 for accumulation (numerical stability)
 *    - Apply row-wise scaling to prevent FP16 overflow
 * 
 * NETWORK ARCHITECTURE:
 * =====================
 * 2-Layer MLP (Multi-Layer Perceptron):
 *   Input Layer:  1024 neurons
 *   Hidden Layer: 2048 neurons (ReLU activation)
 *   Output Layer: 512 neurons (ReLU activation)
 * 
 * OPTIMIZATION TECHNIQUES:
 * ========================
 * - Shared memory tiling (16×16 tiles)
 * - Padded shared memory (17 cols) to avoid bank conflicts
 * - Fused kernels (MatMul + Bias + ReLU in one launch)
 * - Loop unrolling (#pragma unroll)
 * - Coalesced global memory access
 * - Row-wise scaling for FP16 numerical stability
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <curand.h>
#include <vector>
#include <algorithm>
#include <cmath>

// Error checking macro - wraps CUDA calls to check for errors
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); \
        exit(1); \
    } \
} while(0)

// Network configuration constants
const int INPUT_DIM = 1024;      // Input layer size
const int HIDDEN_DIM = 2048;     // Hidden layer size
const int OUTPUT_DIM = 512;      // Output layer size
const int TILE_SIZE = 16;        // Tile size for shared memory (16×16)
const int TILE_SIZE_PADDED = 17; // Padded to 17 to avoid bank conflicts (explained below)
const int BLOCK_SIZE = 256;      // Thread block size for 1D kernels

/*******************************************************************************
 * KERNEL 1: FP32 MATRIX MULTIPLICATION (BASELINE)
 * 
 * PURPOSE:
 * --------
 * Performs tiled matrix multiplication C = A × B using full precision (FP32).
 * This serves as the baseline for comparison with FP16 version.
 * 
 * THREAD ORGANIZATION (2D Grid):
 * -------------------------------
 * - Block dimensions: 16×16 threads (TILE_SIZE × TILE_SIZE)
 * - Grid dimensions:  ⌈N/16⌉ × ⌈M/16⌉ blocks
 * - Each thread computes ONE element of output matrix C
 * 
 * EXAMPLE:
 * --------
 * For matrix multiplication with M=64, K=1024, N=2048:
 *   Grid: (128, 4) blocks  →  128 blocks in X, 4 blocks in Y
 *   Block: (16, 16) threads
 *   Total threads: 128×4×16×16 = 131,072 threads
 * 
 *   Thread (tx=5, ty=3) in Block (bx=2, by=1) computes:
 *     row = 1×16 + 3 = 19
 *     col = 2×16 + 5 = 37
 *     → Computes C[19][37]
 * 
 * MEMORY ACCESS PATTERN:
 * ----------------------
 * - Shared Memory: Tiles of A and B loaded collaboratively by all threads
 * - Pattern: TILED (reduces global memory accesses from O(MNK) to O(MN×K/TILE_SIZE))
 * 
 * VISUAL:
 * -------
 *   Matrix A (M×K)     Matrix B (K×N)     Matrix C (M×N)
 *   [Batch × Input] ×  [Input × Hidden] = [Batch × Hidden]
 *   
 *   Shared memory tiles (16×16):
 *   ┌─────────┐  ┌─────────┐
 *   │ As tile │  │ Bs tile │  → Compute partial sum
 *   └─────────┘  └─────────┘
 ******************************************************************************/
__global__ void matmul_fp32(const float* A, const float* B, float* C, 
                           int M, int K, int N) {
    // Shared memory for tiles of A and B (16×16 each)
    // Shared memory is fast (on-chip) and shared by all threads in a block
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    // Block and thread indices
    int bx = blockIdx.x;  // Block X coordinate in grid
    int by = blockIdx.y;  // Block Y coordinate in grid
    int tx = threadIdx.x; // Thread X coordinate in block (0-15)
    int ty = threadIdx.y; // Thread Y coordinate in block (0-15)
    
    // Global row and column this thread is responsible for
    int row = by * TILE_SIZE + ty;  // Which row of C to compute
    int col = bx * TILE_SIZE + tx;  // Which column of C to compute
    
    // Accumulator for dot product (this thread's private variable)
    float sum = 0.0f;
    
    // Loop over tiles along K dimension
    // Example: If K=1024 and TILE_SIZE=16, we need 1024/16 = 64 iterations
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; t++) {
        // === STEP 1: LOAD TILE INTO SHARED MEMORY ===
        // Each thread loads ONE element of A and ONE element of B
        
        // Load element from A into shared memory
        // Thread (tx,ty) loads A[row][t*TILE_SIZE + tx]
        if (row < M && t * TILE_SIZE + tx < K)
            As[ty][tx] = A[row * K + t * TILE_SIZE + tx];
        else
            As[ty][tx] = 0.0f;  // Padding for out-of-bounds
            
        // Load element from B into shared memory  
        // Thread (tx,ty) loads B[t*TILE_SIZE + ty][col]
        if (col < N && t * TILE_SIZE + ty < K)
            Bs[ty][tx] = B[(t * TILE_SIZE + ty) * N + col];
        else
            Bs[ty][tx] = 0.0f;  // Padding for out-of-bounds
        
        // === STEP 2: SYNCHRONIZE ALL THREADS ===
        // Wait for ALL threads in block to finish loading
        // This ensures shared memory is fully populated before computation
        __syncthreads();
        
        // === STEP 3: COMPUTE PARTIAL DOT PRODUCT ===
        // Each thread computes sum += As[ty][:] · Bs[:][tx]
        // Example: Thread (5,3) computes As[3][:] · Bs[:][5]
        for (int k = 0; k < TILE_SIZE; k++)
            sum += As[ty][k] * Bs[k][tx];
        
        // === STEP 4: SYNCHRONIZE BEFORE NEXT TILE ===
        // Prevent threads from loading next tile before computation completes
        __syncthreads();
    }
    
    // === STEP 5: WRITE RESULT TO GLOBAL MEMORY ===
    // Only write if within bounds
    if (row < M && col < N)
        C[row * N + col] = sum;
}

/*******************************************************************************
 * KERNEL 2: ADD BIAS AND RELU ACTIVATION (FP32)
 * 
 * PURPOSE:
 * --------
 * Applies bias addition and ReLU activation: output = max(0, output + bias)
 * 
 * THREAD ORGANIZATION (1D Grid):
 * -------------------------------
 * - Block size: 256 threads (BLOCK_SIZE)
 * - Grid size: ⌈(rows × cols) / 256⌉ blocks
 * - Each thread processes ONE element
 * - Pattern: ROW-WISE processing (flattened 2D matrix)
 * 
 * EXAMPLE:
 * --------
 * For matrix [batch=128, hidden=2048]:
 *   Total elements = 128 × 2048 = 262,144
 *   Grid size = ⌈262,144 / 256⌉ = 1,024 blocks
 *   
 *   Thread with idx=5000 processes:
 *     row = 5000 / 2048 = 2      (batch index)
 *     col = 5000 % 2048 = 904    (feature index)
 *     → Processes element [2][904]
 *     → Adds bias[904] and applies ReLU
 * 
 * MEMORY ACCESS PATTERN:
 * ----------------------
 * - Output: COALESCED reads/writes (consecutive threads access consecutive memory)
 * - Bias: BROADCAST reads (same bias element used by multiple rows)
 ******************************************************************************/
__global__ void add_bias_relu_fp32(float* output, const float* bias, 
                                   int rows, int cols) {
    // Global thread index (flattened)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Process one element per thread
    if (idx < rows * cols) {
        // Determine which column (feature) this element belongs to
        int col = idx % cols;
        
        // Read output value, add bias, apply ReLU
        float val = output[idx] + bias[col];
        output[idx] = fmaxf(0.0f, val);  // ReLU: max(0, val)
    }
}

/*******************************************************************************
 * KERNEL 3: COMPUTE ROW-WISE SCALE FACTORS
 * 
 * PURPOSE:
 * --------
 * Computes scaling factors for each row to prevent FP16 overflow.
 * Row-wise scaling: scale[i] = max(|row[i]|)
 * This ensures all values in a row fit within FP16 range (±65,504)
 * 
 * THREAD ORGANIZATION:
 * --------------------
 * - One thread per ROW
 * - Each thread processes ALL columns in its assigned row
 * - Pattern: ROW-WISE reduction (find maximum absolute value)
 * 
 * EXAMPLE:
 * --------
 * For weight matrix W1 [1024 rows × 2048 cols]:
 *   Grid size: ⌈1024 / 256⌉ = 4 blocks
 *   Block size: 256 threads
 *   
 *   Thread 5 in Block 0:
 *     row = 0×256 + 5 = 5
 *     → Scans W1[5][0], W1[5][1], ..., W1[5][2047]
 *     → Finds max_abs = max(|W1[5][j]|) for all j
 *     → Sets scales[5] = max_abs
 * 
 * WHY ROW-WISE?
 * -------------
 * During matrix multiplication C = A × W, each row of W is multiplied
 * with elements of A. Scaling by row preserves the relative magnitudes
 * within each feature dimension.
 ******************************************************************************/
__global__ void compute_row_scales(const float* weights, float* scales, 
                                   int rows, int cols) {
    // Each thread handles one row
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows) {
        // Find maximum absolute value in this row
        float max_abs = 0.0f;
        for (int col = 0; col < cols; col++) {
            float val = fabsf(weights[row * cols + col]);
            max_abs = fmaxf(max_abs, val);
        }
        
        // Store scale factor (avoid division by zero)
        scales[row] = (max_abs > 0.0f) ? max_abs : 1.0f;
    }
}

/*******************************************************************************
 * KERNEL 4: APPLY SCALING AND CONVERT TO FP16
 * 
 * PURPOSE:
 * --------
 * Scales down weights by row-wise factors and converts FP32 → FP16:
 *   scaled_weight[i][j] = FP16(weight[i][j] / scale[i])
 * 
 * THREAD ORGANIZATION:
 * --------------------
 * - One thread per ELEMENT
 * - Flattened 1D indexing for efficiency
 * - Pattern: ELEMENT-WISE processing
 * 
 * EXAMPLE:
 * --------
 * For weight matrix [1024 × 2048]:
 *   Total elements = 2,097,152
 *   Grid size = ⌈2,097,152 / 256⌉ = 8,192 blocks
 *   
 *   Thread with idx=10,000:
 *     row = 10,000 / 2048 = 4
 *     col = 10,000 % 2048 = 1,808
 *     → Processes element [4][1,808]
 *     → Computes: scaled_val = weight[4][1,808] / scale[4]
 *     → Converts: output[4][1,808] = FP16(scaled_val)
 * 
 * NUMERICAL EXAMPLE:
 * ------------------
 * If weight[4][1,808] = 32,000.0 and scale[4] = 40,000.0:
 *   scaled_val = 32,000.0 / 40,000.0 = 0.8
 *   FP16(0.8) fits safely in FP16 range
 * 
 * During inference, we multiply by scale[4] to restore original magnitude.
 ******************************************************************************/
__global__ void apply_scaling_fp16(const float* weights, const float* scales, 
                                   half* scaled_weights, int rows, int cols) {
    // Global element index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < rows * cols) {
        // Determine which row this element belongs to
        int row = idx / cols;
        
        // Scale down and convert to FP16
        float scaled_val = weights[idx] / scales[row];
        scaled_weights[idx] = __float2half(scaled_val);
    }
}

/*******************************************************************************
 * KERNEL 5: FUSED FP16 MATRIX MULTIPLICATION + BIAS + RELU
 * 
 * PURPOSE:
 * --------
 * **OPTIMIZED KERNEL** - Combines THREE operations in one:
 *   1. Matrix multiplication with row-wise scaling
 *   2. Bias addition
 *   3. ReLU activation
 * 
 * KEY OPTIMIZATIONS:
 * ------------------
 * 1. PADDED SHARED MEMORY (17 cols instead of 16):
 *    - Avoids bank conflicts when accessing FP16 data
 *    - Bank conflict: Multiple threads in same warp access same bank
 *    - FP16 = 2 bytes, so 16 elements = 32 bytes = 1 bank cycle
 *    - Adding 1 column shifts addresses, eliminating conflicts
 * 
 * 2. FP32 ACCUMULATION:
 *    - Store weights in FP16 (saves memory)
 *    - Accumulate products in FP32 (preserves precision)
 *    - Prevents error accumulation over 16 iterations
 * 
 * 3. KERNEL FUSION:
 *    - Eliminates 2 extra kernel launches
 *    - Saves ~10-20 μs of overhead per launch
 *    - Reduces memory traffic (no intermediate writes)
 * 
 * THREAD ORGANIZATION:
 * --------------------
 * Same as matmul_fp32 (16×16 blocks), but with FP16 inputs
 * 
 * EXAMPLE WITH SCALING:
 * ---------------------
 * Computing C[10][20] = A[10][:] · B[:][20]:
 *   Original (unscaled):
 *     A_orig[10][5] = 30,000.0, scale[5] = 40,000.0
 *     B_orig[5][20] = 25,000.0
 *   
 *   Stored in FP16:
 *     A_fp16[10][5] = FP16(30,000 / 40,000) = FP16(0.75)
 *     B_fp16[5][20] = FP16(25,000 / 40,000) = FP16(0.625)
 *   
 *   During computation:
 *     product = FP32(0.75) × FP32(0.625) × scale[5]
 *             = 0.46875 × 40,000.0
 *             = 18,750.0  ← Original magnitude restored!
 * 
 * BANK CONFLICT EXAMPLE:
 * ----------------------
 * Without padding (16 cols):
 *   Thread 0 accesses As[0][0]  → Bank 0
 *   Thread 1 accesses As[0][1]  → Bank 0  ← CONFLICT!
 *   (FP16 = 2 bytes, so consecutive elements in same bank)
 * 
 * With padding (17 cols):
 *   Thread 0 accesses As[0][0]  → Bank 0
 *   Thread 1 accesses As[0][1]  → Bank 1  ← No conflict
 *   (Extra column shifts all addresses)
 ******************************************************************************/
__global__ void matmul_fp16_fused(const half* A, const half* B, 
                                  const float* scales, const float* bias,
                                  float* C, int M, int K, int N) {
    // === PADDED SHARED MEMORY (17 columns to avoid bank conflicts) ===
    __shared__ half As[TILE_SIZE][TILE_SIZE_PADDED];  // 16×17
    __shared__ half Bs[TILE_SIZE][TILE_SIZE_PADDED];  // 16×17
    
    // Thread indices
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    // === FP32 ACCUMULATOR (key for numerical stability) ===
    float sum = 0.0f;
    
    // Number of tiles along K dimension
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    
    // Loop over tiles
    for (int t = 0; t < num_tiles; t++) {
        int k_offset = t * TILE_SIZE;
        int a_col = k_offset + tx;
        int b_row = k_offset + ty;
        
        // === LOAD TILES (Coalesced access pattern) ===
        // Thread (tx,ty) loads specific elements for efficient memory access
        As[ty][tx] = (row < M && a_col < K) ? 
                     A[row * K + a_col] : __float2half(0.0f);
        
        Bs[ty][tx] = (b_row < K && col < N) ? 
                     B[b_row * N + col] : __float2half(0.0f);
        
        __syncthreads();
        
        // === COMPUTE WITH SCALING ===
        // #pragma unroll tells compiler to unroll this loop
        // Reduces loop overhead, enables better instruction pipelining
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            int global_k = k_offset + k;
            if (global_k < K) {
                // Convert FP16 → FP32 for computation
                float a_val = __half2float(As[ty][k]);
                float b_val = __half2float(Bs[k][tx]);
                
                // Multiply and restore original magnitude with scale
                sum += a_val * b_val * scales[global_k];
            }
        }
        
        __syncthreads();
    }
    
    // === FUSED BIAS + RELU ===
    // Instead of launching separate kernel, we do it here
    // Saves kernel launch overhead and memory traffic
    if (row < M && col < N) {
        sum += bias[col];              // Add bias
        C[row * N + col] = fmaxf(0.0f, sum);  // Apply ReLU
    }
}

/*******************************************************************************
 * KERNEL 6: CONVERT FP32 TO FP16
 * 
 * PURPOSE:
 * --------
 * Simple element-wise conversion: output[i] = FP16(input[i])
 * Used to convert activations between layers
 * 
 * THREAD ORGANIZATION:
 * --------------------
 * One thread per element (1D grid)
 ******************************************************************************/
__global__ void convert_fp32_to_fp16(const float* input, half* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = __float2half(input[idx]);
    }
}

/*******************************************************************************
 * CLASS: SimpleMLP
 * 
 * PURPOSE:
 * --------
 * Manages 2-layer neural network with both FP32 and FP16 implementations
 * 
 * MEMORY LAYOUT:
 * --------------
 * FP32 Weights: d_w1_fp32 (1024×2048), d_w2_fp32 (2048×512)
 * FP16 Weights: d_w1_fp16 (1024×2048), d_w2_fp16 (2048×512) [scaled]
 * Scale Factors: d_s1 (1024 elements), d_s2 (2048 elements)
 * 
 * INFERENCE FLOW:
 * ---------------
 * FP32: Input → MatMul → Bias+ReLU → MatMul → Bias+ReLU → Output
 * FP16: Input → FP16 → FusedMatMul → FP16 → FusedMatMul → Output
 ******************************************************************************/
class SimpleMLP {
private:
    // === FP32 WEIGHTS (BASELINE) ===
    float *d_w1_fp32, *d_b1_fp32;  // Layer 1: 1024→2048
    float *d_w2_fp32, *d_b2_fp32;  // Layer 2: 2048→512
    
    // === FP16 SCALED WEIGHTS (OPTIMIZED) ===
    half *d_w1_fp16, *d_b1_fp16;   // Layer 1 (scaled)
    half *d_w2_fp16, *d_b2_fp16;   // Layer 2 (scaled)
    float *d_s1, *d_s2;            // Scale factors (one per row)
    
    // === INTERMEDIATE ACTIVATION BUFFERS ===
    float *d_hidden_fp32, *d_output_fp32;        // FP32 path
    half *d_input_fp16, *d_hidden_fp16, *d_output_fp16;  // FP16 path
    
public:
    // Allocate memory for weights (called once at initialization)
    void allocateMemory() {
        // FP32 weights
        CUDA_CHECK(cudaMalloc(&d_w1_fp32, INPUT_DIM * HIDDEN_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b1_fp32, HIDDEN_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w2_fp32, HIDDEN_DIM * OUTPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b2_fp32, OUTPUT_DIM * sizeof(float)));
        
        // FP16 scaled weights
        CUDA_CHECK(cudaMalloc(&d_w1_fp16, INPUT_DIM * HIDDEN_DIM * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b1_fp16, HIDDEN_DIM * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w2_fp16, HIDDEN_DIM * OUTPUT_DIM * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_b2_fp16, OUTPUT_DIM * sizeof(half)));
        
        // Scale factors (one per row of weight matrix)
        CUDA_CHECK(cudaMalloc(&d_s1, INPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s2, HIDDEN_DIM * sizeof(float)));
    }
    
    // Allocate buffers for activations (depends on batch size)
    void allocateBuffers(int batch_size) {
        CUDA_CHECK(cudaMalloc(&d_hidden_fp32, batch_size * HIDDEN_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_fp32, batch_size * OUTPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_input_fp16, batch_size * INPUT_DIM * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_hidden_fp16, batch_size * HIDDEN_DIM * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_output_fp16, batch_size * OUTPUT_DIM * sizeof(half)));
    }
    
    // Initialize weights with random values
    void initializeWeights() {
        curandGenerator_t gen;
        curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
        curandSetPseudoRandomGeneratorSeed(gen, 42);
        
        // Generate random weights (normal distribution)
        curandGenerateNormal(gen, d_w1_fp32, INPUT_DIM * HIDDEN_DIM, 0.0f, 0.1f);
        curandGenerateNormal(gen, d_b1_fp32, HIDDEN_DIM, 0.0f, 0.01f);
        curandGenerateNormal(gen, d_w2_fp32, HIDDEN_DIM * OUTPUT_DIM, 0.0f, 0.1f);
        curandGenerateNormal(gen, d_b2_fp32, OUTPUT_DIM, 0.0f, 0.01f);
        
        curandDestroyGenerator(gen);
    }
    
    // Create scaled FP16 versions of weights
    void createScaledWeights() {
        // === LAYER 1: Compute row-wise scales and apply ===
        compute_row_scales<<<(INPUT_DIM + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_w1_fp32, d_s1, INPUT_DIM, HIDDEN_DIM);
        
        int total1 = INPUT_DIM * HIDDEN_DIM;
        apply_scaling_fp16<<<(total1 + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_w1_fp32, d_s1, d_w1_fp16, INPUT_DIM, HIDDEN_DIM);
        
        // Convert bias to FP16 (biases are small, no scaling needed)
        convert_fp32_to_fp16<<<(HIDDEN_DIM + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_b1_fp32, d_b1_fp16, HIDDEN_DIM);
        
        // === LAYER 2: Compute row-wise scales and apply ===
        compute_row_scales<<<(HIDDEN_DIM + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_w2_fp32, d_s2, HIDDEN_DIM, OUTPUT_DIM);
        
        int total2 = HIDDEN_DIM * OUTPUT_DIM;
        apply_scaling_fp16<<<(total2 + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_w2_fp32, d_s2, d_w2_fp16, HIDDEN_DIM, OUTPUT_DIM);
        
        convert_fp32_to_fp16<<<(OUTPUT_DIM + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_b2_fp32, d_b2_fp16, OUTPUT_DIM);
        
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    /***************************************************************************
     * FP32 BASELINE INFERENCE
     * 
     * STEPS:
     * ------
     * 1. Layer 1: input (batch×1024) × W1 (1024×2048) = hidden (batch×2048)
     * 2. Apply: hidden = ReLU(hidden + bias1)
     * 3. Layer 2: hidden (batch×2048) × W2 (2048×512) = output (batch×512)
     * 4. Apply: output = ReLU(output + bias2)
     * 
     * GRID CONFIGURATION EXAMPLE (batch=128):
     * ----------------------------------------
     * Layer 1 MatMul: Grid(128, 8) Block(16,16)
     *   - 128 blocks for 2048 output cols (2048/16 = 128)
     *   - 8 blocks for 128 batch rows (128/16 = 8)
     * 
     * Layer 1 Bias+ReLU: Grid(1024, 1) Block(256,1)
     *   - 262,144 elements (128×2048)
     *   - 1024 blocks (262,144/256 = 1024)
     ***************************************************************************/
    float forwardFP32(const float* d_input, float* d_output, int batch_size) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        // Start timing
        cudaEventRecord(start);
        
        // === LAYER 1: INPUT → HIDDEN ===
        dim3 block(TILE_SIZE, TILE_SIZE);  // 16×16 threads
        dim3 grid1((HIDDEN_DIM + TILE_SIZE - 1) / TILE_SIZE,
                   (batch_size + TILE_SIZE - 1) / TILE_SIZE);
        
        matmul_fp32<<<grid1, block>>>(d_input, d_w1_fp32, d_hidden_fp32,
                                      batch_size, INPUT_DIM, HIDDEN_DIM);
        
        int total1 = batch_size * HIDDEN_DIM;
        add_bias_relu_fp32<<<(total1 + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_hidden_fp32, d_b1_fp32, batch_size, HIDDEN_DIM);
        
        // === LAYER 2: HIDDEN → OUTPUT ===
        dim3 grid2((OUTPUT_DIM + TILE_SIZE - 1) / TILE_SIZE,
                   (batch_size + TILE_SIZE - 1) / TILE_SIZE);
        
        matmul_fp32<<<grid2, block>>>(d_hidden_fp32, d_w2_fp32, d_output,
                                      batch_size, HIDDEN_DIM, OUTPUT_DIM);
        
        int total2 = batch_size * OUTPUT_DIM;
        add_bias_relu_fp32<<<(total2 + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_output, d_b2_fp32, batch_size, OUTPUT_DIM);
        
        // Stop timing
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float time_ms;
        cudaEventElapsedTime(&time_ms, start, stop);
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        
        return time_ms;
    }
    
    /***************************************************************************
     * FP16 SCALED INFERENCE
     * 
     * STEPS:
     * ------
     * 1. Convert: input FP32 → FP16
     * 2. Layer 1: Fused(MatMul + Bias + ReLU) → output in FP32
     * 3. Convert: hidden FP32 → FP16
     * 4. Layer 2: Fused(MatMul + Bias + ReLU) → output in FP32
     * 
     * WHY CONVERSIONS?
     * ----------------
     * - Storage: FP16 (saves 50% memory)
     * - Computation: FP32 (maintains accuracy)
     * - MatMul output is FP32 (accumulator was FP32)
     * - Need to convert back to FP16 for next layer's input
     * 
     * TIMING INCLUDES CONVERSIONS:
     * ----------------------------
     * Fair comparison - conversion overhead is part of real-world usage
     ***************************************************************************/
    float forwardFP16Scaled(const float* d_input_fp32, float* d_output, int batch_size) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        // Start timing (includes conversion overhead)
        cudaEventRecord(start);
        
        // === CONVERT INPUT: FP32 → FP16 ===
        int input_size = batch_size * INPUT_DIM;
        convert_fp32_to_fp16<<<(input_size + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_input_fp32, d_input_fp16, input_size);
        
        // === LAYER 1: FUSED MATMUL + BIAS + RELU ===
        dim3 block(TILE_SIZE, TILE_SIZE);
        dim3 grid1((HIDDEN_DIM + TILE_SIZE - 1) / TILE_SIZE,
                   (batch_size + TILE_SIZE - 1) / TILE_SIZE);
        
        matmul_fp16_fused<<<grid1, block>>>(d_input_fp16, d_w1_fp16, d_s1, d_b1_fp32,
                                            d_hidden_fp32, batch_size, INPUT_DIM, HIDDEN_DIM);
        
        // === CONVERT HIDDEN: FP32 → FP16 ===
        int total1 = batch_size * HIDDEN_DIM;
        convert_fp32_to_fp16<<<(total1 + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_hidden_fp32, d_hidden_fp16, total1);
        
        // === LAYER 2: FUSED MATMUL + BIAS + RELU ===
        dim3 grid2((OUTPUT_DIM + TILE_SIZE - 1) / TILE_SIZE,
                   (batch_size + TILE_SIZE - 1) / TILE_SIZE);
        
        matmul_fp16_fused<<<grid2, block>>>(d_hidden_fp16, d_w2_fp16, d_s2, d_b2_fp32,
                                            d_output, batch_size, HIDDEN_DIM, OUTPUT_DIM);
        
        // Stop timing
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        float time_ms;
        cudaEventElapsedTime(&time_ms, start, stop);
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        
        return time_ms;
    }
    
    /***************************************************************************
     * MEMORY FOOTPRINT ANALYSIS (PROJECT GOAL #2)
     * 
     * MEMORY COMPONENTS:
     * ------------------
     * FP32: 4 bytes per element
     * FP16: 2 bytes per element
     * 
     * CALCULATION:
     * -----------
     * W1: 1024 × 2048 = 2,097,152 elements
     * B1: 2048 elements
     * W2: 2048 × 512 = 1,048,576 elements
     * B2: 512 elements
     * Total: 3,148,288 elements
     * 
     * FP32: 3,148,288 × 4 bytes = 12,593,152 bytes = 12,298 KB
     * FP16: 3,148,288 × 2 bytes = 6,296,576 bytes = 6,149 KB
     * Scales: (1024 + 2048) × 4 bytes = 12,288 bytes = 12 KB
     * 
     * Memory Reduction = (12,298 - 6,161) / 12,298 = 49.9%
     ***************************************************************************/
    void printMemoryFootprint() {
        printf("\n========================================\n");
        printf("MEMORY FOOTPRINT ANALYSIS (GOAL #2)\n");
        printf("========================================\n");
        
        size_t fp32_weights = (INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + 
                              HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM) * sizeof(float);
        
        size_t fp16_weights = (INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM +
                              HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM) * sizeof(half);
        
        size_t scale_factors = (INPUT_DIM + HIDDEN_DIM) * sizeof(float);
        
        printf("FP32 Baseline:        %.2f KB\n", fp32_weights / 1024.0);
        printf("FP16 Weights:         %.2f KB\n", fp16_weights / 1024.0);
        printf("Scale Factors:        %.2f KB\n", scale_factors / 1024.0);
        printf("FP16 Total:           %.2f KB\n", (fp16_weights + scale_factors) / 1024.0);
        printf("Memory Reduction:     %.1f%%\n", 
               100.0 * (1.0 - (double)(fp16_weights + scale_factors) / fp32_weights));
    }
    
    /***************************************************************************
     * MEMORY BANDWIDTH CALCULATION (PROJECT GOAL #2)
     * 
     * MEMORY TRAFFIC BREAKDOWN:
     * -------------------------
     * For batch_size=B, we have:
     * 
     * Layer 1:
     *   - Read input: B × 1024 × precision_size
     *   - Read W1: 1024 × 2048 × precision_size
     *   - Read bias1: B × 2048 × 4 bytes (broadcast)
     *   - Write hidden: B × 2048 × 4 bytes
     * 
     * Layer 2:
     *   - Read hidden: B × 2048 × precision_size
     *   - Read W2: 2048 × 512 × precision_size
     *   - Read bias2: B × 512 × 4 bytes
     *   - Write output: B × 512 × 4 bytes
     * 
     * Bandwidth (GB/s) = Total Bytes / Time (seconds)
     ***************************************************************************/
    double calculateBandwidth(int batch_size, float time_ms, bool is_fp16) {
        size_t precision_size = is_fp16 ? sizeof(half) : sizeof(float);
        
        // Layer 1 memory traffic
        size_t input_traffic = batch_size * INPUT_DIM * precision_size;
        size_t weight1_traffic = INPUT_DIM * HIDDEN_DIM * precision_size;
        size_t bias1_traffic = batch_size * HIDDEN_DIM * sizeof(float);
        size_t hidden_traffic = 2 * batch_size * HIDDEN_DIM * sizeof(float);
        
        // Layer 2 memory traffic
        size_t weight2_traffic = HIDDEN_DIM * OUTPUT_DIM * precision_size;
        size_t bias2_traffic = batch_size * OUTPUT_DIM * sizeof(float);
        size_t output_traffic = batch_size * OUTPUT_DIM * sizeof(float);
        
        // FP16 includes conversion overhead
        if (is_fp16) {
            size_t conversion_traffic = batch_size * (INPUT_DIM + HIDDEN_DIM) * 
                                       (sizeof(float) + sizeof(half));
            input_traffic += conversion_traffic;
        }
        
        size_t total_bytes = input_traffic + weight1_traffic + bias1_traffic + 
                            hidden_traffic + weight2_traffic + bias2_traffic + output_traffic;
        
        double time_sec = time_ms / 1000.0;
        double bandwidth_gbps = (total_bytes / time_sec) / (1024.0 * 1024.0 * 1024.0);
        
        return bandwidth_gbps;
    }
    
    // Destructor - free all allocated memory
    ~SimpleMLP() {
        cudaFree(d_w1_fp32); cudaFree(d_b1_fp32);
        cudaFree(d_w2_fp32); cudaFree(d_b2_fp32);
        cudaFree(d_w1_fp16); cudaFree(d_b1_fp16);
        cudaFree(d_w2_fp16); cudaFree(d_b2_fp16);
        cudaFree(d_s1); cudaFree(d_s2);
    }
};

/*******************************************************************************
 * ACCURACY MEASUREMENT (PROJECT GOAL #3)
 * 
 * PURPOSE:
 * --------
 * Compares FP16 output against FP32 baseline to measure numerical error
 * 
 * METRIC:
 * -------
 * Maximum Absolute Error = max|FP32[i] - FP16[i]| for all i
 * 
 * EXAMPLE:
 * --------
 * FP32[100] = 0.523841, FP16[100] = 0.523438
 * Error = |0.523841 - 0.523438| = 0.000403
 ******************************************************************************/
double computeMaxError(const float* ref, const float* test, int size) {
    std::vector<float> h_ref(size), h_test(size);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), ref, size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_test.data(), test, size * sizeof(float), cudaMemcpyDeviceToHost));
    
    double max_error = 0.0;
    for (int i = 0; i < size; i++)
        max_error = std::max(max_error, (double)fabs(h_ref[i] - h_test[i]));
    return max_error;
}

/*******************************************************************************
 * MAIN FUNCTION
 * 
 * WORKFLOW:
 * ---------
 * 1. Initialize GPU and network
 * 2. For each batch size (64, 128, 256, 512, 1024):
 *    a. Allocate buffers
 *    b. Run warmup iterations (5×)
 *    c. Benchmark FP32 (10 iterations, average)
 *    d. Benchmark FP16 (10 iterations, average)
 *    e. Measure accuracy (max error)
 *    f. Calculate metrics (speedup, bandwidth, throughput)
 * 3. Print analysis for all project goals
 ******************************************************************************/
int main() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║  MIXED-PRECISION NEURAL NETWORK INFERENCE ANALYSIS          ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n");
    
    // Display GPU information
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);
    printf("\nGPU: %s\n", props.name);
    printf("Compute Capability: %d.%d\n", props.major, props.minor);
    printf("Memory Bandwidth: %.1f GB/s\n", 
           props.memoryClockRate * 2.0 * props.memoryBusWidth / 8.0 / 1e6);
    
    // Initialize network
    SimpleMLP network;
    network.allocateMemory();
    network.initializeWeights();
    network.createScaledWeights();
    network.printMemoryFootprint();
    
    // Test batch sizes
    std::vector<int> batch_sizes = {64, 128, 256, 512, 1024};
    
    printf("\n========================================\n");
    printf("PERFORMANCE ANALYSIS (GOALS #1, #2, #3)\n");
    printf("========================================\n");
    printf("%-10s | %-11s | %-11s | %-9s | %-11s | %-10s | %-10s\n", 
           "Batch", "FP32 (ms)", "FP16 (ms)", "Speedup", "Max Error", "FP32 BW", "FP16 BW");
    printf("%-10s | %-11s | %-11s | %-9s | %-11s | %-10s | %-10s\n",
           "Size", "", "", "", "", "(GB/s)", "(GB/s)");
    printf("-----------|-------------|-------------|-----------|-------------|------------|------------\n");
    
    for (int batch_size : batch_sizes) {
        // === ALLOCATE BUFFERS ===
        float *d_input, *d_output_fp32, *d_output_fp16;
        CUDA_CHECK(cudaMalloc(&d_input, batch_size * INPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_fp32, batch_size * OUTPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_fp16, batch_size * OUTPUT_DIM * sizeof(float)));
        
        network.allocateBuffers(batch_size);
        
        // === INITIALIZE INPUT ===
        curandGenerator_t gen;
        curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
        curandSetPseudoRandomGeneratorSeed(gen, 123);
        curandGenerateNormal(gen, d_input, batch_size * INPUT_DIM, 0.0f, 1.0f);
        
        // === WARMUP RUNS (stabilize GPU clocks) ===
        for (int i = 0; i < 5; i++) {
            network.forwardFP32(d_input, d_output_fp32, batch_size);
            network.forwardFP16Scaled(d_input, d_output_fp16, batch_size);
        }
        
        // === BENCHMARK FP32 (10 iterations, average) ===
        float fp32_time = 0;
        for (int i = 0; i < 10; i++)
            fp32_time += network.forwardFP32(d_input, d_output_fp32, batch_size);
        fp32_time /= 10.0f;
        
        // === BENCHMARK FP16 (10 iterations, average) ===
        float fp16_time = 0;
        for (int i = 0; i < 10; i++)
            fp16_time += network.forwardFP16Scaled(d_input, d_output_fp16, batch_size);
        fp16_time /= 10.0f;
        
        // === CALCULATE METRICS ===
        // Goal #1: Runtime & Speedup
        float speedup = fp32_time / fp16_time;
        
        // Goal #2: Memory Bandwidth
        double fp32_bandwidth = network.calculateBandwidth(batch_size, fp32_time, false);
        double fp16_bandwidth = network.calculateBandwidth(batch_size, fp16_time, true);
        
        // Goal #3: Numerical Accuracy
        double max_error = computeMaxError(d_output_fp32, d_output_fp16, 
                                          batch_size * OUTPUT_DIM);
        
        // Print results
        printf("%-10d | %-11.4f | %-11.4f | %-9.2fx | %-11.2e | %-10.2f | %-10.2f\n",
               batch_size, fp32_time, fp16_time, speedup, max_error, 
               fp32_bandwidth, fp16_bandwidth);
        
        // Cleanup
        cudaFree(d_input);
        cudaFree(d_output_fp32);
        cudaFree(d_output_fp16);
        curandDestroyGenerator(gen);
    }
    
    // === THROUGHPUT ANALYSIS (PROJECT GOAL #1) ===
    printf("\n========================================\n");
    printf("THROUGHPUT ANALYSIS (GOAL #1)\n");
    printf("========================================\n");
    printf("%-10s | %-15s | %-15s\n", "Batch", "FP32", "FP16");
    printf("%-10s | %-15s | %-15s\n", "Size", "(samples/sec)", "(samples/sec)");
    printf("-----------|-----------------|------------------\n");
    
    for (int batch_size : batch_sizes) {
        float *d_input, *d_output_fp32, *d_output_fp16;
        CUDA_CHECK(cudaMalloc(&d_input, batch_size * INPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_fp32, batch_size * OUTPUT_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_fp16, batch_size * OUTPUT_DIM * sizeof(float)));
        
        network.allocateBuffers(batch_size);
        
        curandGenerator_t gen;
        curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
        curandSetPseudoRandomGeneratorSeed(gen, 123);
        curandGenerateNormal(gen, d_input, batch_size * INPUT_DIM, 0.0f, 1.0f);
        
        // Single run for throughput
        float fp32_time = network.forwardFP32(d_input, d_output_fp32, batch_size);
        float fp16_time = network.forwardFP16Scaled(d_input, d_output_fp16, batch_size);
        
        // Throughput = samples / (time_ms / 1000)
        double fp32_throughput = batch_size / (fp32_time / 1000.0);
        double fp16_throughput = batch_size / (fp16_time / 1000.0);
        
        printf("%-10d | %-15.0f | %-15.0f\n", 
               batch_size, fp32_throughput, fp16_throughput);
        
        cudaFree(d_input);
        cudaFree(d_output_fp32);
        cudaFree(d_output_fp16);
        curandDestroyGenerator(gen);
    }
    
    // === EXPORT RESULTS TO CSV FOR VISUALIZATION ===
    printf("\n========================================\n");
    printf("EXPORTING RESULTS TO CSV\n");
    printf("========================================\n");
    printf("Creating results.csv for visualization with plot_results.py...\n");
    
    FILE* csv_file = fopen("results.csv", "w");
    if (csv_file) {
        // CSV header
        fprintf(csv_file, "Precision,BatchSize,TimeMs,Speedup,MaxError,MemoryMB,BandwidthGBps\n");
        
        // Quick benchmark for CSV export
        for (int batch_size : batch_sizes) {
            float *d_input, *d_output_fp32, *d_output_fp16;
            CUDA_CHECK(cudaMalloc(&d_input, batch_size * INPUT_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_output_fp32, batch_size * OUTPUT_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_output_fp16, batch_size * OUTPUT_DIM * sizeof(float)));
            
            network.allocateBuffers(batch_size);
            
            curandGenerator_t gen;
            curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
            curandSetPseudoRandomGeneratorSeed(gen, 123);
            curandGenerateNormal(gen, d_input, batch_size * INPUT_DIM, 0.0f, 1.0f);
            
            // Single run for each precision
            float fp32_time = network.forwardFP32(d_input, d_output_fp32, batch_size);
            float fp16_time = network.forwardFP16Scaled(d_input, d_output_fp16, batch_size);
            double max_error = computeMaxError(d_output_fp32, d_output_fp16, batch_size * OUTPUT_DIM);
            
            double fp32_bw = network.calculateBandwidth(batch_size, fp32_time, false);
            double fp16_bw = network.calculateBandwidth(batch_size, fp16_time, true);
            
            // Write FP32 row
            fprintf(csv_file, "FP32,%d,%.4f,1.00,0.0,12.0,%.2f\n", 
                    batch_size, fp32_time, fp32_bw);
            
            // Write FP16 row
            fprintf(csv_file, "FP16_Scaled,%d,%.4f,%.2f,%.2e,6.02,%.2f\n", 
                    batch_size, fp16_time, fp32_time/fp16_time, max_error, fp16_bw);
            
            cudaFree(d_input);
            cudaFree(d_output_fp32);
            cudaFree(d_output_fp16);
            curandDestroyGenerator(gen);
        }
        
        fclose(csv_file);
        printf("✓ Results exported successfully to results.csv\n");
        printf("  Run 'python plot_results.py' to generate visualizations\n");
    } else {
        printf("✗ Error: Could not create results.csv\n");
    }
    
    // === SUMMARY ===
    printf("\n========================================\n");
    printf("OPTIMIZATION TECHNIQUES IMPLEMENTED\n");
    printf("========================================\n");
    printf("• Shared memory tiling (16×16 tiles)\n");
    printf("• Padded shared memory (17 cols) - avoids bank conflicts\n");
    printf("• FP16 storage + FP32 accumulation - balances memory & precision\n");
    printf("• Fused kernels - MatMul+Bias+ReLU in single launch\n");
    printf("• Row-wise scaling - prevents FP16 overflow\n");
    printf("• Loop unrolling - reduces loop overhead\n");
    printf("• Coalesced memory access - maximizes bandwidth\n");
    
    printf("\n========================================\n");
    printf("KEY FINDINGS\n");
    printf("========================================\n");
    printf("Refer to tables above for detailed metrics covering:\n");
    printf("  ✓ Runtime comparison (ms)\n");
    printf("  ✓ Speedup factor\n");
    printf("  ✓ Throughput (samples/sec)\n");
    printf("  ✓ Memory bandwidth (GB/s)\n");
    printf("  ✓ Numerical accuracy (max error)\n");
    printf("  ✓ Memory footprint reduction (49.9%%)\n");
    
    printf("\n");
    return 0;
}
