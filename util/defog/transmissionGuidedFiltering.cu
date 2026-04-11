#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#include "../log.cuh"

// CUDA kernel for computing linear coefficients a and b
__global__ void computeCoefficientsKernel(const float* mean_I,
                                          const float* mean_t,
                                          const float* mean_It,
                                          const float* mean_II,
                                          float* a,
                                          float* b,
                                          float epsilon,
                                          int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;

    float var_I = mean_II[idx] - mean_I[idx] * mean_I[idx];
    float cov_It = mean_It[idx] - mean_I[idx] * mean_t[idx];

    a[idx] = cov_It / (var_I + epsilon);
    b[idx] = mean_t[idx] - a[idx] * mean_I[idx];
}

// CUDA kernel for final refinement using averaged coefficients
__global__ void applyCoefficientsKernel(const float* mean_a,
                                        const float* mean_b,
                                        const float* I,
                                        float* t_refined,
                                        int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;
    t_refined[idx] = mean_a[idx] * I[idx] + mean_b[idx];
}

void computeTransmissionGuided(
    const cv::Mat& t,
    const cv::Mat& I,
    cv::Mat& t_refined,
    int window_size,
    float epsilon)
{
    int width  = t.cols;
    int height = t.rows;

    if (t_refined.empty() ||
        t_refined.rows != height ||
        t_refined.cols != width ||
        t_refined.type() != CV_32FC1) {
        t_refined = cv::Mat(height, width, CV_32FC1);
    }

    // Convert guidance image to grayscale on CPU
    cv::Mat I_gray;
    if (I.channels() == 3) {
        cv::cvtColor(I, I_gray, cv::COLOR_BGR2GRAY);
    } else {
        I_gray = I.clone();
    }
    I_gray.convertTo(I_gray, CV_32FC1, 1.0f / 255.0f);

    cv::Mat mean_I, mean_t, mean_It, mean_II;
    cv::Mat It, II;

    // Ensure t is CV_32FC1
    cv::Mat t_float;
    if (t.type() != CV_32FC1) {
        t.convertTo(t_float, CV_32FC1);
    } else {
        t_float = t;
    }

    // Compute means using box filter
    cv::boxFilter(I_gray, mean_I, CV_32F, cv::Size(window_size, window_size), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    cv::boxFilter(t_float, mean_t, CV_32F, cv::Size(window_size, window_size), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    
    // Compute element-wise products
    cv::multiply(I_gray, t_float, It);
    cv::multiply(I_gray, I_gray, II);
    
    // Compute means of products
    cv::boxFilter(It, mean_It, CV_32F, cv::Size(window_size, window_size), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    cv::boxFilter(II, mean_II, CV_32F, cv::Size(window_size, window_size), cv::Point(-1, -1), true, cv::BORDER_REFLECT);

    // Now use GPU for coefficient computation (fast operations)
    size_t numPixels = static_cast<size_t>(width) * height;
    size_t floatBytes = numPixels * sizeof(float);

    // Device pointers
    float *d_mean_I = nullptr;
    float *d_mean_t = nullptr;
    float *d_mean_It = nullptr;
    float *d_mean_II = nullptr;
    float *d_I = nullptr;
    float *d_a = nullptr;
    float *d_b = nullptr;
    float *d_mean_a = nullptr;
    float *d_mean_b = nullptr;
    float *d_t_refined = nullptr;

    CHECK_CUDA(cudaMalloc(&d_mean_I, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_mean_t, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_mean_It, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_mean_II, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_I, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_a, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_b, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_mean_a, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_mean_b, floatBytes));
    CHECK_CUDA(cudaMalloc(&d_t_refined, floatBytes));

    const int TILE_DIM = 16;
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    // Upload data to GPU
    CHECK_CUDA(cudaMemcpy(d_mean_I, mean_I.data, floatBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mean_t, mean_t.data, floatBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mean_It, mean_It.data, floatBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mean_II, mean_II.data, floatBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_I, I_gray.data, floatBytes, cudaMemcpyHostToDevice));

    // Compute coefficients a and b
    computeCoefficientsKernel<<<grid, block>>>(
        d_mean_I, d_mean_t, d_mean_It, d_mean_II,
        d_a, d_b, epsilon, width, height);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download coefficients to compute their means on CPU
    cv::Mat a(height, width, CV_32FC1);
    cv::Mat b(height, width, CV_32FC1);
    CHECK_CUDA(cudaMemcpy(a.data, d_a, floatBytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(b.data, d_b, floatBytes, cudaMemcpyDeviceToHost));

    // Compute mean_a and mean_b using OpenCV box filter (fast)
    cv::Mat mean_a, mean_b;
    cv::boxFilter(a, mean_a, CV_32F, cv::Size(window_size, window_size), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    cv::boxFilter(b, mean_b, CV_32F, cv::Size(window_size, window_size), cv::Point(-1, -1), true, cv::BORDER_REFLECT);

    // Upload mean_a and mean_b back to GPU
    CHECK_CUDA(cudaMemcpy(d_mean_a, mean_a.data, floatBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mean_b, mean_b.data, floatBytes, cudaMemcpyHostToDevice));

    // Apply coefficients to get refined transmission
    applyCoefficientsKernel<<<grid, block>>>(
        d_mean_a, d_mean_b, d_I, d_t_refined, width, height);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download refined transmission map
    CHECK_CUDA(cudaMemcpy(
        t_refined.data,
        d_t_refined,
        floatBytes,
        cudaMemcpyDeviceToHost
    ));

    // Cleanup
    cudaFree(d_mean_I);
    cudaFree(d_mean_t);
    cudaFree(d_mean_It);
    cudaFree(d_mean_II);
    cudaFree(d_I);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_mean_a);
    cudaFree(d_mean_b);
    cudaFree(d_t_refined);
}
