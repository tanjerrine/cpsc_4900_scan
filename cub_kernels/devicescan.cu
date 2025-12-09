#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <iostream>
#include <vector>
#include <random>

int main(int argc, char* argv[]) {
    int n_iter = 10;
    if (argc > 1) n_iter = std::stoi(argv[1]);

    constexpr int N = 1 << 18;      // 1,048,576 elements
    ///constexpr int BLOCK_SIZE = 1024;
    ///constexpr int NUM_BLOCKS = 1024;  // Unused for DeviceScan, but matches your DCompute config

    // --- Generate random data on host ---
    std::vector<float> host_data(N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (int i = 0; i < N; ++i)
        host_data[i] = 1;//dist(rng);

    // --- Copy to device ---
    thrust::device_vector<float> d_in = host_data;
    thrust::device_vector<float> d_out(N);

    // --- CUB temporary storage ---
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    cub::DeviceScan::InclusiveSum(
        d_temp_storage, temp_storage_bytes,
        thrust::raw_pointer_cast(d_in.data()),
        thrust::raw_pointer_cast(d_out.data()),
        N
    );

    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    // --- Benchmark loop ---
    for (int iter = 0; iter < n_iter; iter++) {
        cub::DeviceScan::InclusiveSum(
            d_temp_storage, temp_storage_bytes,
            thrust::raw_pointer_cast(d_in.data()),
            thrust::raw_pointer_cast(d_out.data()),
            N
        );
        cudaDeviceSynchronize();
    }

    // --- Copy back final results for sanity check ---
    std::vector<float> host_out(N);
    cudaMemcpy(host_out.data(),
               thrust::raw_pointer_cast(d_out.data()),
               N * sizeof(float),
               cudaMemcpyDeviceToHost);

    std::cout << "First few outputs: "
              << host_out[0] << ", "
              << host_out[1] << ", "
              << host_out[2] << ", "
              << host_out[3] << "\n";

    std::cout << "Last output (sum of all " << N << " elements): "
              << host_out[N - 1] << "\n";

    cudaFree(d_temp_storage);
    return 0;
}

