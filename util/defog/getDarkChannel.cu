#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#include "../log.cuh"

// This will compute the dark channel of input image with respect to a square neighborhood patch using erosion

// CUDA kernel
__global__ void darkChannelKernel(const unsigned char* src,
                                  unsigned char* eroded,
                                  unsigned char* dark,
                                  int width, int height, int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;

    unsigned char minR = 255;
    unsigned char minG = 255;
    unsigned char minB = 255;

    int x0 = max(0, x - radius);
    int x1 = min(width - 1, x + radius);
    int y0 = max(0, y - radius);
    int y1 = min(height - 1, y + radius);

    for (int ny = y0; ny <= y1; ++ny) {
        for (int nx = x0; nx <= x1; ++nx) {
            int nidx = (ny * width + nx) * 3;
            unsigned char b = src[nidx + 0];
            unsigned char g = src[nidx + 1];
            unsigned char r = src[nidx + 2];

            minR = min(minR, r);
            minG = min(minG, g);
            minB = min(minB, b);
        }
    }

    // Store eroded image
    int erodedIdx = idx * 3;
    eroded[erodedIdx + 0] = minB;
    eroded[erodedIdx + 1] = minG;
    eroded[erodedIdx + 2] = minR;

    // Store dark channel
    dark[idx] = min(minR, min(minG, minB));
}


void computeDarkChannel(
    const cv::Mat& src,
    cv::Mat& dark,
    cv::Mat& eroded,
    int neighborhoodSize)
{
    if (neighborhoodSize <= 0) {
        std::cerr << "neighborhoodSize must be positive\n";
        return;
    }

    int width  = src.cols;
    int height = src.rows;

    // Allocate dark channel output if needed
    if (dark.empty() ||
        dark.rows != height ||
        dark.cols != width ||
        dark.type() != CV_8UC1) {
        dark = cv::Mat(height, width, CV_8UC1);
    }

    // Allocate eroded image output if needed
    if (eroded.empty() ||
        eroded.rows != height ||
        eroded.cols != width ||
        eroded.type() != CV_8UC3) {
        eroded = cv::Mat(height, width, CV_8UC3);
    }

    // GPU memory alloc
    size_t numPixels = static_cast<size_t>(width) * height;
    size_t srcBytes    = numPixels * 3;
    size_t erodedBytes = numPixels * 3;
    size_t darkBytes   = numPixels;

    unsigned char *d_src = nullptr;
    unsigned char *d_eroded = nullptr;
    unsigned char *d_dark = nullptr;

    CHECK_CUDA(cudaMalloc(&d_src, srcBytes));
    CHECK_CUDA(cudaMalloc(&d_eroded, erodedBytes));
    CHECK_CUDA(cudaMalloc(&d_dark, darkBytes));

    const int TILE_DIM = 16;
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y);

    int radius = (neighborhoodSize - 1) / 2;

    // Upload frame to GPU
    CHECK_CUDA(cudaMemcpy(
        d_src,
        src.data,
        srcBytes,
        cudaMemcpyHostToDevice
    ));

    // Run kernel
    darkChannelKernel<<<grid, block>>>(
        d_src,
        d_eroded,
        d_dark,
        width,
        height,
        radius
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download dark channel
    CHECK_CUDA(cudaMemcpy(
        dark.data,
        d_dark,
        darkBytes,
        cudaMemcpyDeviceToHost
    ));

    // Download eroded image
    CHECK_CUDA(cudaMemcpy(
        eroded.data,
        d_eroded,
        erodedBytes,
        cudaMemcpyDeviceToHost
    ));

    // Cleanup
    cudaFree(d_src);
    cudaFree(d_eroded);
    cudaFree(d_dark);
}
