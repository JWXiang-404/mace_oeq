#include "ptx_inst.cuh"
#include <cstdio>
#include <torch/extension.h>

#ifndef U
#define U 96
#endif

#ifndef V
#define V 10
#endif

#ifndef W
#define W 96
#endif

// __device__ void WarpATileG2SSwizzleAsync(const double *&smem_ptr0,      // 共享内存基地址
//                                          const double *&A_ptr0,         // 矩阵A基地址
//                                          const uint32_t &t_m0,          // thread level的矩阵A的M方向偏移
//                                          const uint32_t &t_ak0,         // thread level的矩阵A的K方向偏移
//                                          const uint32_t &m_stride,      // M方向步长
//                                          const uint32_t &m_count,       // M方向计数
//                                          const uint32_t &prefix_i_sum,  // 当前path之前的所有path的i总数之和
//                                          const uint32_t &cur_path_size, // 当前的path的大小
//                                          const uint32_t &total_I,       // I的总数
//                                          const uint32_t &tid,           // thread id
//                                          const uint32_t &wid            // warp id
// )
// {
//     // Global offset
//     // [B * total_i, U], 已知 m, path -> [Batch, i]
//     uint32_t t_m = t_m0 + m_count * m_stride;
//     uint32_t t_batch = t_m / path_size;
//     uint32_t t_i = (t_m % path_size) + prefix_i_sum;
//     uint64_t a_offset = t_batch * total_I * U + t_i * U + t_ak0;
//     double *A_ptr = A_ptr0 + a_offset;

//     // SMEM offset
//     // 每两个thread合为一组，占8Bank，4组之间swizzle
//     constexpr uint32_t THREAD_LD_DOUBLES = 2;          // 每个thread每次load 16B，占4个bank
//     constexpr uint32_t DOUBLE_NUMS_PER_SMEM_LINE = 16; // smem每行可存16个double
//     constexpr uint32_t WARP_TAKE_SMEM_LINES = 4;       // 每个warp一次load的数据要占4行SMEM
//     uint32_t group_id = tid >> 1;                      // tid / 2
//     uint32_t in_group_id = tid & 0x1;                  // tid % 2
//     uint32_t smem_swizzle_y0 = tid >> 3;               // tid / 8
//     uint32_t smem_swizzle_x0 = (smem_swizzle_y0 ^ (group_id & 0x3)) + in_group_id;
//     uint32_t smem_y = smem_swizzle_y0 + wid * WARP_TAKE_SMEM_LINES + m_count * 8 * WARP_TAKE_SMEM_LINES;
//     uint32_t smem_x = smem_swizzle_x0 * THREAD_LD_DOUBLES;
//     uint32_t smem_offset = smem_y * DOUBLE_NUMS_PER_SMEM_LINE + smem_x;
//     size_t real_smem_ptr = __cvta_generic_to_shared(reinterpret_cast<void *>(smem_ptr0 + smem_offset));

//     // fetch req
//     asm_cp_async_ca(real_smem_ptr, A_ptr, 16);
// }

__device__ void WarpXYTileG2SAsync(const double *&smem_xptr0, // x共享内存基地址 [B, total_i * U]
                                   const double *&smem_yptr0, // y共享内存基地址 [B, V]
                                   const double *&x_ptr0,     // tensor x基地址
                                   const double *&y_ptr0,     // tensor y基地址
                                   const uint32_t &k_count,   // K方向计数
                                   const uint32_t &m_count,   // M方向计数
                                   //    const uint32_t &t_m0,          // thread level的矩阵A的M方向偏移
                                   //    const uint32_t &t_ak0,         // thread level的矩阵A的K方向偏移
                                   //    const uint32_t &m_stride,      // M方向步长
                                   //    const uint32_t &m_count,       // M方向计数
                                   //    const uint32_t &prefix_i_sum,  // 当前path之前的所有path的i总数之和
                                   //    const uint32_t &cur_path_size, // 当前的path的大小
                                   //    const uint32_t &total_I,       // I的总数
                                   const uint32_t &tid, // thread id
                                   const uint32_t &wid  // warp id
)
{
    // Global offset
    // 我们得到的t_k对应shape：[U/8, V/2, u8, v2], 需要映射到[U, V]坐标
    constexpr uint32_t TILE_V = 2; // TILE_U * TILE_K == TILE_K
    constexpr uint32_t TILE_U = 8;
    constexpr uint32_t TILE_M = 128;
    // uint32_t t_m = t_m0 + m_count * m_stride;
    // uint32_t t_batch = t_m / path_size;
    // uint32_t t_i = (t_m % path_size) + prefix_i_sum;
    // uint64_t a_offset = t_batch * total_I * U + t_i * U + t_ak0;
    // double *A_ptr = A_ptr0 + a_offset;
    // load x offset
    uint32_t t_x_u = (tid % (TILE_U / 2)) * 2 + (k_count * TILE_U);
    uint32_t t_x_bi =
        (tid / (TILE_U / 2)) + wid * (WARP_SIZE * 2 / TILE_U) + m_count * (WARP_PER_BLOCK * WARP_SIZE * 2 / TILE_U);
    uint32_t t_x_

        // SMEM offset
        // 每两个thread合为一组，占8Bank，4组之间swizzle
        constexpr uint32_t THREAD_LD_DOUBLES = 2;      // 每个thread每次load 16B，占4个bank
    constexpr uint32_t DOUBLE_NUMS_PER_SMEM_LINE = 16; // smem每行可存16个double
    constexpr uint32_t WARP_TAKE_SMEM_LINES = 4;       // 每个warp一次load的数据要占4行SMEM
    uint32_t group_id = tid >> 1;                      // tid / 2
    uint32_t in_group_id = tid & 0x1;                  // tid % 2
    uint32_t smem_swizzle_y0 = tid >> 3;               // tid / 8
    uint32_t smem_swizzle_x0 = (smem_swizzle_y0 ^ (group_id & 0x3)) + in_group_id;
    uint32_t smem_y = smem_swizzle_y0 + wid * WARP_TAKE_SMEM_LINES + m_count * 8 * WARP_TAKE_SMEM_LINES;
    uint32_t smem_x = smem_swizzle_x0 * THREAD_LD_DOUBLES;
    uint32_t smem_offset = smem_y * DOUBLE_NUMS_PER_SMEM_LINE + smem_x;
    size_t real_smem_ptr = __cvta_generic_to_shared(reinterpret_cast<void *>(smem_ptr0 + smem_offset));

    // fetch req
    asm_cp_async_ca(real_smem_ptr, A_ptr, 16);
}

__device__ void WarpBTileG2SSwizzleAsync(const double *&smem_ptr0, // 共享内存基地址
                                         const double *&B_ptr0,    // 矩阵B基地址
                                         const uint32_t &t_n0,     // thread level的矩阵B的N方向偏移
                                         const uint32_t &t_bk0,    // thread level的矩阵B的K方向偏移
                                         const uint32_t &k_stride, // K方向步长
                                         const uint32_t &k_count,  // K方向计数
                                         const uint32_t &path_id,  // 当前的 path id
                                         const uint32_t &tid,      // thread id
                                         const uint32_t &wid       // warp id
)
{
    // Global offset
    // 我们得到的t_k对应shape：[U/8, V/2, u8, v2], 需要映射到[U, V]坐标
    constexpr uint32_t TILE_V = 2;
    constexpr uint32_t TILE_U = 8;
    uint32_t t_k = t_bk0 + k_count * k_stride;
    uint32_t t_u_tile = t_k / ((V / TILE_V) * TILE_U * TILE_V);
    uint32_t _res0 = t_k % ((V / TILE_V) * TILE_U * TILE_V);
    uint32_t t_v_tile = _res0 / (TILE_U * TILE_V);
    uint32_t _res1 = _res0 % (TILE_U * TILE_V);
    uint32_t t_TILE_U = _res1 / TILE_V;
    uint32_t t_TILE_V = _res1 % TILE_V;
    uint32_t t_uv = (t_u_tile * TILE_U + t_TILE_U) * V + (t_v_tile * TILE_V + t_TILE_V);
    // 按[num_paths * U * V * W]计算实际物理地址
    uint64_t b_offset = path_id * U * V * W + t_uv * W + t_n0;
    double *B_ptr = B_ptr0 + b_offset;

    // SMEM offset
    // 每两个thread合为一组，占8Bank，4组之间swizzle
    // 每个8x4的mma tile存在连续的两行，沿着N方向放矩阵
    // 每两个矩阵一起swizzle后存放
    constexpr uint32_t THREAD_LD_DOUBLES = 2;          // 每个thread每次load 16B，占4个bank
    constexpr uint32_t DOUBLE_NUMS_PER_SMEM_LINE = 16; // smem每行可存16个double
    constexpr uint32_t N8K4X2_TAKE_SMEM_LINES = 4;     // 每两个矩阵要占4行SMEM
    uint32_t group_id = tid >> 1;                      // tid / 2
    uint32_t in_group_id = tid & 0x1;                  // tid % 2
    uint32_t warp_group_id = wid >> 1;                 // wid / 2
    uint32_t in_warp_group_id = wid & 0x1;             // wid % 2
    uint32_t smem_swizzle_y0 = in_warp_group_id * 2 + ((tid / 8) / 2);
    uint32_t smem_swizzle_x0 = (smem_swizzle_y0 ^ (group_id & 0x3)) + in_group_id;
    uint32_t smem_y = smem_swizzle_y0 + ((tid / 8) % 2) * N8K4X2_TAKE_SMEM_LINES +
                      warp_group_id * 2 * N8K4X2_TAKE_SMEM_LINES + k_count * 8 * N8K4X2_TAKE_SMEM_LINES;
    uint32_t smem_x = smem_swizzle_x0 * THREAD_LD_DOUBLES;
    uint32_t smem_offset = smem_y * DOUBLE_NUMS_PER_SMEM_LINE + smem_x;
    size_t real_smem_ptr = __cvta_generic_to_shared(reinterpret_cast<void *>(smem_ptr0 + smem_offset));

    // fetch req
    asm_cp_async_ca(real_smem_ptr, B_ptr, 16);
}

// 加载一个A矩阵的8*4分块（Subtile）
__device__ void WarpASubtileM8K4S2RSwizzleSync(double &a_reg,            // dst
                                               const double *&smem_ptr0, // 共享内存基地址
                                               const uint32_t &m_count,  // m方向计数
                                               const uint32_t &k_count,  // k方向计数
                                               const uint32_t &tid,      // thread id
                                               const uint32_t &warp_mid  // warp_m id
)
{
    constexpr uint32_t DOUBLE_NUMS_PER_SMEM_LINE = 16; // smem每行可存16个double
    constexpr uint32_t SWIZZLE_GROUP_DOUBLE_NUM = 4;   // 每4个double为一组
    uint32_t smem_swizzle_y0 = tid >> 2;               // tid / 4
    uint32_t smem_swizzle_x0 = (tid & 0x3) + ((k_count ^ (smem_swizzle_y0 & 0x3)) * 4);
    uint32_t smem_y = warp_mid * 4 * 8 + m_count * 8 + smem_swizzle_y0;
    uint32_t smem_x = smem_swizzle_x0;
    uint32_t smem_offset = smem_y * DOUBLE_NUMS_PER_SMEM_LINE + smem_x;
    a_reg = smem_ptr0[smem_offset];
}

// 加载一个B矩阵的8*4分块（Subtile）
__device__ void WarpBSubtileN8K4S2RSwizzleSync(double &b_reg,            // dst
                                               const double *&smem_ptr0, // 共享内存基地址
                                               const uint32_t &n_count,  // n方向计数
                                               const uint32_t &k_count,  // k方向计数
                                               const uint32_t &tid,      // thread id
                                               const uint32_t &warp_nid  // warp_n id
)
{
    constexpr uint32_t DOUBLE_NUMS_PER_SMEM_LINE = 16; // smem每行可存16个double
    constexpr uint32_t SWIZZLE_GROUP_DOUBLE_NUM = 4;   // 每4个double为一组
    uint32_t same_line_ncount_id = (n_count + warp_nid * 8) & 0x1;
    uint32_t cross_line_ncount_id = (n_count + warp_nid * 8) >> 1;
    uint32_t smem_unswizzle_x = same_line_ncount_id * 8 + (tid >> 2);
    uint32_t swizzle_group_id = smem_unswizzle_x >> 2;
    uint32_t in_swizzle_group_id = smem_unswizzle_x & 0x3;

    uint32_t smem_swizzle_y0 = tid & 0x3; // tid % 4
    uint32_t smem_swizzle_x0 = (swizzle_group_id ^ smem_swizzle_y0) * SWIZZLE_GROUP_DOUBLE_NUM + in_swizzle_group_id;
    uint32_t smem_y = k_count * 16 + cross_line_ncount_id * 4 + smem_swizzle_y0;
    uint32_t smem_x = smem_swizzle_x0;
    uint32_t smem_offset = smem_y * DOUBLE_NUMS_PER_SMEM_LINE + smem_x;
    b_reg = smem_ptr0[smem_offset];
}

/* 按path拆分
 * X * W = D
 * M = B*i[path], N = V*W, K = U
 * X为 K方向主序，W为N方向主序
 * 得到Dt后再按batch与y做矩阵向量乘
 * 得到结果out
 */
template <uint32_t M_WARPS = 4,                            // m方向warp数量
          uint32_t N_WARPS = 2,                            // n方向warp数量
          uint32_t W_TILE_M = 32,                          // 每个warp的tile m大小
          uint32_t W_TILE_N = 16,                          // 每个warp的tile n大小
          uint32_t TILE_K = 16>                            // tile k大小
__global__ void fctp_naive(const double *__restrict__ x,   // [B, total_i * U]
                           const double *__restrict__ y,   // [B, V]
                           const double *__restrict__ w,   // [num_paths * U * V * W]
                           double *__restrict__ out,       // [B, total_k * W]
                           const int *__restrict__ i_dims, // [num_paths]
                           const int *__restrict__ k_dims, // [num_paths]
                           uint32_t num_paths,             // path数量
                           uint32_t total_i,               // i的总数
                           uint32_t total_k,               // k的总数
                           uint32_t B,                     // batch size
                           double val                      // val
)
{
    // basic info
    uint32_t tid = threadIdx.x;
    uint32_t w_id = threadIdx.y;
    uint32_t w_mid = w_id / N_WARPS;
    uint32_t w_nid = w_id % N_WARPS;
    uint32_t b_ntile_id = blockIdx.x;
    uint32_t b_mtile_id = blockIdx.y;
    uint32_t b_path_id = blockIdx.z;
    uint32_t b_path_size = i_dims[b_path_id];
    uint32_t b_prefix_i_sum = 0;
    for (uint32_t _n = 0; _n < b_path_id; ++_n)
    {
        b_prefix_i_sum += i_dims[i];
    }

    constexpr uint32_t TILE_M = M_WARPS * W_TILE_M;
    constexpr uint32_t TILE_N = N_WARPS * W_TILE_N;
    constexpr uint32_t WARP_PER_BLOCK = M_WARPS * N_WARPS;
    // 越界Block
    if (b_mtile_id * TILE_M >= b_path_size * B)
    {
        return;
    }
    // 计算分块内各个warp的参数
    uint32_t b_m0 = b_mtile_id * TILE_M;
    uint32_t b_n0 = b_ntile_id * TILE_N;
    // 对于M和N矩阵，一个warp以最大带宽加载数据一次能加载几行(ROWS)、每行需要加载几次(PER_ROW)
    // M矩阵：K方向主序；N矩阵：N方向主序
    constexpr uint32_t W_LD16B_M_ROWS = CEIL_DIV(WARP_SIZE * 2, TILE_K);
    constexpr uint32_t W_LD16B_M_PER_ROW = CEIL_DIV(TILE_K, WARP_SIZE * 2); // 1
    constexpr uint32_t W_LD16B_N_ROWS = CEIL_DIV(WARP_SIZE * 2, TILE_N);
    constexpr uint32_t W_LD16B_N_PER_ROW = CEIL_DIV(TILE_N, WARP_SIZE * 2); // 1
    // MN矩阵需要的总加载次数
    constexpr uint32_t W_LD16B_M_COUNTS = CEIL_DIV(TILE_M * TILE_K, WARP_PER_BLOCK * WARP_SIZE * 2);
    constexpr uint32_t W_LD16B_N_COUNTS = CEIL_DIV(TILE_N * TILE_K, WARP_PER_BLOCK * WARP_SIZE * 2);
    // MN矩阵加载每行需要几个thread
    constexpr uint32_t THREADS_PER_M_ROW_LD = TILE_K / 2;
    constexpr uint32_t THREADS_PER_N_ROW_LD = TILE_N / 2;
    // // 一个warp加载多少行
    // constexpr uint32_t W_LD_M_ROWS = W_LD16B_M_COUNTS / W_LD16B_M_PER_ROW * W_LD16B_M_ROWS;
    // constexpr uint32_t W_LD_N_ROWS = W_LD16B_N_COUNTS / W_LD16B_N_PER_ROW * W_LD16B_N_ROWS;

    // thread m/n/k
    uint32_t t_ld_m0 = b_m0 + wid * W_LD16B_M_ROWS + (tid / THREADS_PER_M_ROW_LD);
    uint32_t t_ld_ak0 = (tid % THREADS_PER_M_ROW_LD) * 2;
    uint32_t t_ld_n0 = b_n0 + (tid % THREADS_PER_N_ROW_LD) * 2;
    uint32_t t_ld_bk0 = wid * W_LD16B_N_ROWS + (tid / THREADS_PER_N_ROW_LD);

    // SMEM
    extern __shared__ double smem[];
    constexpr uint32_t stage = 1; // 流水级
    constexpr uint32_t A_SMEM_SIZE_PER_STAGE = TILE_M * TILE_K;
    constexpr uint32_t B_SMEM_SIZE_PER_STAGE = TILE_N * TILE_K;
    constexpr uint32_t A_SMEM_SIZE = A_SMEM_SIZE_PER_STAGE * stage;
    constexpr uint32_t B_SMEM_SIZE = B_SMEM_SIZE_PER_STAGE * stage;
    double *A_smem = smem;
    double *B_smem = A_smem + A_SMEM_SIZE;

    // MMA指令参数
    constexpr uint32_t MMA_M = 16;
    constexpr uint32_t MMA_N = 8;
    constexpr uint32_t MMA_K = 4;

    // Accumulator定义并置为0
    double accu[W_TILE_M / MMA_M][W_TILE_N / MMA_N][4];
#pragma unroll
    for (uint32_t _m = 0; _m < W_TILE_M / MMA_M; ++_m)
    {
#pragma unroll
        for (uint32_t _n = 0; _n < W_TILE_N / MMA_N; ++n)
        {
#pragma unroll
            for (uint32_t _l = 0; _l < 4; ++_l)
            {
                accu[_m][_n][_l] = 0;
            }
        }
    }

    // 主循环
    for (uint32_t loop_k = 0; loop_k < U; loop_k += TILE_K)
    {
        uint32_t t_ak = loop_k + t_ak0;
        uint32_t t_bk = loop_k + t_bk0;

        // G2S
        for (uint32_t m_count = 0; m_count < W_LD16B_M_COUNTS; ++m_count)
        {
            WarpATileG2SSwizzleAsync(A_smem, x, t_m0, t_ak, (W_LD16B_M_ROWS * WARP_PER_BLOCK), m_count, b_prefix_i_sum,
                                     b_path_size, total_i, tid, wid);
        }
        for (uint32_t k_count = 0; k_count < W_LD16B_N_COUNTS; ++k_count)
        {
            WarpBTileG2SSwizzleAsync(B_smem, w, t_n0, t_bk, (W_LD16B_N_ROWS * WARP_PER_BLOCK), k_count, b_path_id, tid,
                                     wid);
        }
        asm_cp_async_commit_group();
        asm_cp_async_waitgroup(0);
        __syncthreads();

        // S2R (m8n8k4)
        double B_reg[W_TILE_N / MMA_N][TILE_K / MMA_K];
        // 加载整个B矩阵Tile到寄存器中
        for (uint32_t _n = 0; _n < (W_TILE_N / MMA_N); ++_n)
        {
            for (uint32_t _k = 0; _k < (TILE_K / MMA_K); ++_k)
            {
                WarpBSubtileN8K4S2RSwizzleSync(B_reg[_n][_k], B_smem, _n, _k, tid, w_nid);
            }
        }
        // 加载A的同时做MMA
        for (uint32_t _m = 0; _m < (W_TILE_M / MMA_M); _m += 2)
        {
            for (uint32_t _k = 0; _k < (TILE_K / MMA_K); ++_k)
            {
                double A_reg[2];
                WarpASubtileM8K4S2RSwizzleSync(A_reg[0], A_smem, _m, _k, tid, w_mid);
                WarpASubtileM8K4S2RSwizzleSync(A_reg[1], A_smem, (_m + 1), _k, tid, w_mid);
#pragma unroll
                for (uint32_t _n = 0; _n < (W_TILE_N / MMA_N); ++_n)
                {
                    asm_mma_m16n8k4_f64_f64_f64_f64(
                        accu[_m][_n][0], accu[_m][_n][1], accu[_m][_n][2], accu[_m][_n][3], // D
                        A_reg[0], A_reg[1],                                                 // A
                        B_reg[_n][_k],                                                      // B
                        accu[_m][_n][0], accu[_m][_n][1], accu[_m][_n][2], accu[_m][_n][3]  // C
                    );
                }
            }
        }
        __syncthreads();
    }

    // ST to Global
    WarpDTileR2G();
}

void fused_multi_path_launcher(torch::Tensor x,      // [B, total_i * U]
                               torch::Tensor y,      // [B, V]
                               torch::Tensor w,      // [num_paths * U * V * W]
                               torch::Tensor output, // [B, total_k * W]
                               std::vector<int> i_dims_vec, std::vector<int> k_dims_vec, double val)
{
    TORCH_CHECK(x.dtype() == torch::kFloat64, "X must be float64");
    TORCH_CHECK(y.dtype() == torch::kFloat64, "Y must be float64");
    TORCH_CHECK(w.dtype() == torch::kFloat64, "W must be float64");
    TORCH_CHECK(output.dtype() == torch::kFloat64, "output must be float64");

    int B = x.size(0);
    int num_paths = i_dims_vec.size();
    int total_i = 0, total_k = 0;

    for (int i : i_dims_vec)
        total_i += i;
    for (int k : k_dims_vec)
        total_k += k;

    auto options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto i_tensor = torch::tensor(i_dims_vec, options);
    auto k_tensor = torch::tensor(k_dims_vec, options);

    // dim3 grid(B, (W + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK);
    dim3 grid(B, (W + WARP_SIZE * WARP_PER_BLOCK - 1) / (WARP_SIZE * WARP_PER_BLOCK));
    dim3 block(THREADS_PER_BLOCK);

    fused_multi_path_kernel<<<grid, block>>>(x.data_ptr<double>(), y.data_ptr<double>(), w.data_ptr<double>(),
                                             output.data_ptr<double>(), i_tensor.data_ptr<int>(),
                                             k_tensor.data_ptr<int>(), num_paths, total_i, total_k, B, val);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_multi_path", &fused_multi_path_launcher, "Fused Multi-Path Tensor Outer Product (CUDA)");
}
