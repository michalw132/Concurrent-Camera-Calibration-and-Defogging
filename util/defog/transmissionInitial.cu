#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#include "log.cuh"

// This will compute the transmission map using the dark channel of normalized hazy image

// CUDA kernel for computing transmission map
__global__ void transmissionKernel(const unsigned char* eroded,
                                   float* transmission,
                                   float Lr, float Lg, float Lb,
                                   int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;
    int colorIdx = idx * 3;

    unsigned char b = eroded[colorIdx + 0];
    unsigned char g = eroded[colorIdx + 1];
    unsigned char r = eroded[colorIdx + 2];

    // Normalize by atmospheric light
    float normR = (float)r / Lr;
    float normG = (float)g / Lg;
    float normB = (float)b / Lb;

    // Find dark channel of minimised image
    float minVal = fminf(normR, fminf(normG, normB));

    // Parameter controlling the amount of haze that is removed
    // Same as VSSMD but may have to tunr this
    const float omega = 0.95f;

    float t = 1.0f - omega * minVal;
    transmission[idx] = t;
}


void computeTransmissionInitial(
    const cv::Mat& eroded,
    cv::Mat& transmission,
    const cv::Vec3f& atmosphericLight)
{
    int width  = eroded.cols;
    int height = eroded.rows;

    if (transmission.empty() ||
        transmission.rows != height ||
        transmission.cols != width ||
        transmission.type() != CV_32FC1) {
        transmission = cv::Mat(height, width, CV_32FC1);
    }

    // GPU memory alloc
    size_t numPixels = static_cast<size_t>(width) * height;
    size_t erodedBytes = numPixels * 3;
    size_t transmissionBytes = numPixels * sizeof(float);

    unsigned char *d_eroded = nullptr;
    float *d_transmission = nullptr;

    CHECK_CUDA(cudaMalloc(&d_eroded, erodedBytes));
    CHECK_CUDA(cudaMalloc(&d_transmission, transmissionBytes));

    const int TILE_DIM = 16;
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y);

    // Upload eroded image to GPU
    CHECK_CUDA(cudaMemcpy(
        d_eroded,
        eroded.data,
        erodedBytes,
        cudaMemcpyHostToDevice
    ));

    // Extract atmospheric light components
    float Lb = atmosphericLight[0];
    float Lg = atmosphericLight[1];
    float Lr = atmosphericLight[2];

    // Run kernel
    transmissionKernel<<<grid, block>>>(
        d_eroded,
        d_transmission,
        Lr, Lg, Lb,
        width,
        height
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download transmission map
    CHECK_CUDA(cudaMemcpy(
        transmission.data,
        d_transmission,
        transmissionBytes,
        cudaMemcpyDeviceToHost
    ));

    // Cleanup
    cudaFree(d_eroded);
    cudaFree(d_transmission);
}
