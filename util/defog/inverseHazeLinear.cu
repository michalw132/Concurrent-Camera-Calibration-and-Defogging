#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#include "../log.cuh"

// CUDA kernel for inverse haze linear model
__global__ void inverseHazeLinearKernel(
    const unsigned char* I,
    const unsigned char* t,
    const float* L,
    unsigned char* R,
    int width, int height,
    float t_thresh)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int pixelIdx = y * width + x;
    int colorIdx = pixelIdx * 3;

    // Read transmission value
    float t_val = static_cast<float>(t[pixelIdx]) / 255.0f;
    
    // Apply threshold
    t_val = fmaxf(t_val, t_thresh);

    // Process each channel
    for (int c = 0; c < 3; ++c) {
        float I_val = static_cast<float>(I[colorIdx + c]) / 255.0f;

        // Atmospheric light for this channel
        float L_val = L[c];
        
        // Apply inverse haze model
        float R_val = (I_val - L_val) / t_val + L_val;
        
        R_val = fminf(fmaxf(R_val, 0.0f), 1.0f);
        R[colorIdx + c] = static_cast<unsigned char>(R_val * 255.0f + 0.5f);
    }
}


void inverseHazeLinear(
    const cv::Mat& I,
    const cv::Mat& t,
    const cv::Vec3f& L,
    cv::Mat& R,
    float t_thresh)
{
    if (I.type() != CV_8UC3) {
        std::cerr << "Input image must be CV_8UC3\n";
        return;
    }

    if (t.type() != CV_8UC1) {
        std::cerr << "Transmission map must be CV_8UC1\n";
        return;
    }

    int width  = I.cols;
    int height = I.rows;

    // Allocate output image if needed
    if (R.empty() ||
        R.rows != height ||
        R.cols != width ||
        R.type() != CV_8UC3) {
        R = cv::Mat(height, width, CV_8UC3);
    }

    // GPU memory allocation
    size_t numPixels = static_cast<size_t>(width) * height;
    size_t imageBytes = numPixels * 3;
    size_t tBytes = numPixels;
    size_t lBytes = 3 * sizeof(float);

    unsigned char *d_I = nullptr;
    unsigned char *d_t = nullptr;
    float *d_L = nullptr;
    unsigned char *d_R = nullptr;

    CHECK_CUDA(cudaMalloc(&d_I, imageBytes));
    CHECK_CUDA(cudaMalloc(&d_t, tBytes));
    CHECK_CUDA(cudaMalloc(&d_L, lBytes));
    CHECK_CUDA(cudaMalloc(&d_R, imageBytes));

    const int TILE_DIM = 16;
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    // Upload data to GPU
    CHECK_CUDA(cudaMemcpy(d_I, I.data, imageBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_t, t.data, tBytes, cudaMemcpyHostToDevice));
    
    // Prepare atmospheric light array
    float L_host[3] = {L[0], L[1], L[2]};
    CHECK_CUDA(cudaMemcpy(d_L, L_host, lBytes, cudaMemcpyHostToDevice));

    // Run kernel
    inverseHazeLinearKernel<<<grid, block>>>(
        d_I,
        d_t,
        d_L,
        d_R,
        width,
        height,
        t_thresh
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download result
    CHECK_CUDA(cudaMemcpy(R.data, d_R, imageBytes, cudaMemcpyDeviceToHost));

    // Cleanup
    cudaFree(d_I);
    cudaFree(d_t);
    cudaFree(d_L);
    cudaFree(d_R);
}
