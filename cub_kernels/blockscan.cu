#include <cub/block/block_scan.cuh>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <cstdio>
#include <cstdlib>
#include <random>

template <int BLOCK_SIZE>
__global__ void blockScanKernel(const float* __restrict__ in,
                                float* __restrict__ out,
                                float* __restrict__ block_aggregates,
                                int N)
{
    using BlockScan = cub::BlockScan<float, BLOCK_SIZE>;

    __shared__ typename BlockScan::TempStorage temp_storage;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float val = 0;
    if (idx < N)
        val = in[idx];

    float scanned;
    BlockScan(temp_storage).InclusiveSum(val, scanned);

    if (idx < N)
        out[idx] = scanned;

    // Last thread writes the block-wide prefix
    if (threadIdx.x == BLOCK_SIZE - 1) {
        block_aggregates[blockIdx.x] = scanned;
    }
}

int main(int argc, char* argv[]) {
	int n_iter = 10;
	if (argc > 1) {
		n_iter = std::stoi(argv[1]);
	}
    const int N = 1024;

    // Input data
//    thrust::device_vector<int> in(N);
//    thrust::fill(in.begin(), in.end(), 1);

	std::vector<float> host_data(N);

	std::mt19937 rng(42);  // seed
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);

	for (int i = 0; i < N; ++i)
		host_data[i] = dist(rng);

	// Copy to device
	thrust::device_vector<float> in = host_data;

    // Output for scanned values
    thrust::device_vector<float> out(N);

    // One aggregate per block
    constexpr int BLOCK_SIZE = 1<<20;
    int num_blocks = 1;//(N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    thrust::device_vector<float> aggregates(num_blocks);

	float h_agg0, h_first_out, h_last_out_block0, last;
	for (int iter = 0; iter < n_iter; ++iter) {
		// Launch
		blockScanKernel<BLOCK_SIZE><<<num_blocks, BLOCK_SIZE>>>(
			thrust::raw_pointer_cast(in.data()),
			thrust::raw_pointer_cast(out.data()),
			thrust::raw_pointer_cast(aggregates.data()),
			N
		);

		cudaDeviceSynchronize();

		// Fetch a few values to verify
	    h_agg0 = aggregates[0];
	    h_first_out = out[0];
	    h_last_out_block0 = out[BLOCK_SIZE - 1];
	    last = out[N-1];

	//	int fail_ind = -1;
	//	for (int i = 0; i < N; i++) {
	//		if ((int)out[i] != i+1) {
	//			fail_ind = i;
	//			break;
	//		}
	//	}
	//	if (fail_ind == -1)
	//		;//printf("All output correct!\n");
	//	else
	//		printf("Output index %d val %d incorrect\n", fail_ind, (int)out[fail_ind]);
	}
	std::printf("Block 0 aggregate = %f\n", h_agg0);
	std::printf("final = %f\n", last);
	std::printf("out[0] = %f\n", h_first_out);
	std::printf("out[%d] = %f\n", BLOCK_SIZE - 1, h_last_out_block0);

    return 0;
}

//#include <thrust/execution_policy.h>
//#include <thrust/device_vector.h>
//#include <cub/block/block_reduce.cuh>
//#include <cuda/atomic>
//#include <cstdio>
//
//template <int block_size>
//__global__ void reduce(const int* data, int* result, int N)
//{
//    using BlockReduce = cub::BlockReduce<int, block_size>;
//    __shared__ typename BlockReduce::TempStorage temp_storage;
//
//    int index = threadIdx.x + blockIdx.x * blockDim.x;
//
//    int sum = 0;
//    if (index < N)
//        sum = data[index];
//
//    sum = BlockReduce(temp_storage).Sum(sum);
//
//    if (threadIdx.x == 0) {
//        cuda::atomic_ref<int, cuda::thread_scope_device> atomic_result(*result);
//        atomic_result.fetch_add(sum, cuda::memory_order_relaxed);
//    }
//}
//
//int main() {
//
//    int const N = 1000;
//
//    // Input data
//    thrust::device_vector<int> data(N);
//    thrust::fill(data.begin(), data.end(), 1);
//
//    // Output data
//    thrust::device_vector<int> kernel_result(1);
//    thrust::fill(kernel_result.begin(), kernel_result.end(), 0);
//
//    constexpr int block_size = 256;
//    int num_blocks = (N + block_size - 1) / block_size;
//
//    reduce<block_size><<<num_blocks, block_size>>>(
//        thrust::raw_pointer_cast(data.data()),
//        thrust::raw_pointer_cast(kernel_result.data()),
//        N);
//
//    cudaDeviceSynchronize();
//
//    int custom_result = kernel_result[0];
//
//    // Thrust reference
//    int thrust_result = thrust::reduce(thrust::device, data.begin(), data.end(), 0);
//
//    std::printf("Custom kernel sum: %d\n", custom_result);
//    std::printf("Thrust reduce sum: %d\n", thrust_result);
//    return 0;
//}
//
