#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

#include "../log.cuh"

// Estimate atmospheric light using the RF method (median-based)

// CUDA kernel to compute grayscale intensity for each pixel
__global__ void computeGrayscaleKernel(const unsigned char* src,
                                        unsigned char* gray,
                                        int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;
    int srcIdx = idx * 3;

    unsigned char b = src[srcIdx + 0];
    unsigned char g = src[srcIdx + 1];
    unsigned char r = src[srcIdx + 2];

    // RGB to grayscale
    gray[idx] = static_cast<unsigned char>(
        0.299f * r + 0.587f * g + 0.114f * b
    );
}

// CUDA kernel to extract grayscale values at specific indices
__global__ void extractValuesKernel(const unsigned char* gray,
                                     const int* indices,
                                     unsigned char* values,
                                     int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= count)
        return;

    values[i] = gray[indices[i]];
}

// Helper function to ensure brightest pixel count is odd
int brightest_pixels_count_rf(int number_of_pixels, float brightest_pixels_fraction)
{
    int count = static_cast<int>(std::floor(brightest_pixels_fraction * number_of_pixels));
    
    // Ensure count is odd
    if (count % 2 == 0) {
        count++;
    }
    
    // Ensure at least 1 pixel
    if (count < 1) {
        count = 1;
    }
    
    return count;
}

void computeAtmosphericLightRF(const cv::Mat& darkChannel,
                                 const cv::Mat& originalFrame,
                                 cv::Vec3b& L,
                                 int& index_L)
{
    int width = darkChannel.cols;
    int height = darkChannel.rows;
    size_t numPixels = static_cast<size_t>(width) * height;

    // Determine the number of brightest pixels in dark channel
    float brightest_pixels_fraction = 1.0f / 1000.0f;
    int brightest_pixels_count = brightest_pixels_count_rf(
        static_cast<int>(numPixels), 
        brightest_pixels_fraction
    );

    // Allocate device memory
    unsigned char *d_dark = nullptr;
    unsigned char *d_src = nullptr;
    unsigned char *d_gray = nullptr;
    unsigned char *d_brightest_gray = nullptr;
    int *d_brightest_indices = nullptr;

    size_t darkBytes = numPixels;
    size_t srcBytes = numPixels * 3;
    size_t brightestBytes = brightest_pixels_count;

    CHECK_CUDA(cudaMalloc(&d_dark, darkBytes));
    CHECK_CUDA(cudaMalloc(&d_src, srcBytes));
    CHECK_CUDA(cudaMalloc(&d_gray, darkBytes));
    CHECK_CUDA(cudaMalloc(&d_brightest_gray, brightestBytes));
    CHECK_CUDA(cudaMalloc(&d_brightest_indices, brightest_pixels_count * sizeof(int)));

    // Upload data to GPU
    CHECK_CUDA(cudaMemcpy(d_dark, darkChannel.data, darkBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_src, originalFrame.data, srcBytes, cudaMemcpyHostToDevice));

    // Sort dark channel to find brightest pixels
    thrust::device_vector<unsigned char> dark_vector(d_dark, d_dark + numPixels);
    thrust::device_vector<int> indices(numPixels);
    thrust::sequence(indices.begin(), indices.end());

    // Sort in descending order
    thrust::sort_by_key(thrust::device,
                        dark_vector.begin(),
                        dark_vector.end(),
                        indices.begin(),
                        thrust::greater<unsigned char>());

    // Copy top brightest_pixels_count indices
    CHECK_CUDA(cudaMemcpy(d_brightest_indices,
                          thrust::raw_pointer_cast(indices.data()),
                          brightest_pixels_count * sizeof(int),
                          cudaMemcpyDeviceToDevice));

    // Compute grayscale of original image
    const int TILE_DIM = 16;
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    computeGrayscaleKernel<<<grid, block>>>(d_src, d_gray, width, height);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Extract grayscale values at brightest indices
    int extractThreads = 256;
    int extractBlocks = (brightest_pixels_count + extractThreads - 1) / extractThreads;

    extractValuesKernel<<<extractBlocks, extractThreads>>>(
        d_gray,
        d_brightest_indices,
        d_brightest_gray,
        brightest_pixels_count
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download grayscale values to find median on CPU
    std::vector<unsigned char> h_brightest_gray(brightest_pixels_count);
    CHECK_CUDA(cudaMemcpy(h_brightest_gray.data(),
                          d_brightest_gray,
                          brightestBytes,
                          cudaMemcpyDeviceToHost));

    // Find median intensity
    std::vector<unsigned char> sorted_gray = h_brightest_gray;
    std::sort(sorted_gray.begin(), sorted_gray.end());
    unsigned char median_intensity = sorted_gray[brightest_pixels_count / 2];

    // Find first occurrence of median intensity in original brightest pixels
    int index_median_intensity = -1;
    for (int i = 0; i < brightest_pixels_count; ++i) {
        if (h_brightest_gray[i] == median_intensity) {
            index_median_intensity = i;
            break;
        }
    }

    // Get the actual index in the original image
    std::vector<int> h_brightest_indices(brightest_pixels_count);
    CHECK_CUDA(cudaMemcpy(h_brightest_indices.data(),
                          d_brightest_indices,
                          brightest_pixels_count * sizeof(int),
                          cudaMemcpyDeviceToHost));

    index_L = h_brightest_indices[index_median_intensity];

    // Extract atmospheric light color value
    int row_L = index_L / width;
    int column_L = index_L % width;

    L = originalFrame.at<cv::Vec3b>(row_L, column_L);

    // Clear Thrust vectors explicitly before freeing CUDA memory
    dark_vector.clear();
    dark_vector.shrink_to_fit();
    indices.clear();
    indices.shrink_to_fit();

    // Cleanup
    cudaFree(d_dark);
    cudaFree(d_src);
    cudaFree(d_gray);
    cudaFree(d_brightest_gray);
    cudaFree(d_brightest_indices);
}
