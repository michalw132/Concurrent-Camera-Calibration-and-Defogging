#include <opencv2/opencv.hpp>
#include <iostream>
#include <cuda_runtime.h>

#include "log.cuh"

// This will compute the dark channel of input image with respect to a square neighborhood patch using erosion

// Sample usage:
// nvcc getDarkChannel.cu -o getDarkChannel.out `pkg-config --cflags --libs opencv4`
// ./getDarkChannel.out test/testData/test2.jpg 5 test/testData/test2Eroded5.png test/testData/test2dark5.png

//TO-DO:
// Should I keep using openCV as it seems to the simpler?
// Or should I switch to DeepStreamSDK?
//  How would this sort of thing work in a video rather than an image?

// DO NOW!!!
// Make sure there is consistent naming convention
// use camelCase

__global__ void darkChannelKernel(const unsigned char* src, unsigned char* eroded, unsigned char* dark, 
                                    int width, int height, int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        std::cerr << "Width or Height is >=  x/y " << std::endl;
        return;
    }

    int idx = (y * width + x);

    unsigned char minR = 255;
    unsigned char minG = 255;
    unsigned char minB = 255;

    // Iterate over neighborhood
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

            if (r < minR) minR = r;
            if (g < minG) minG = g;
            if (b < minB) minB = b;
        }
    }

    // Write eroded RGB
    // BGR ordering because OpenCV uses BGR
    int outIdx = idx * 3;
    eroded[outIdx + 0] = minB;
    eroded[outIdx + 1] = minG;
    eroded[outIdx + 2] = minR;

    // Dark channel is min across channels of eroded image
    unsigned char localDark = min(minR, min(minG, minB));
    dark[idx] = localDark;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " inputImage neighborhoodSize outputEroded.png outputDark.png\n";
        return 1;
    }

    std::string inputPath = argv[1];
    int neighborhoodSize = atoi(argv[2]);
    std::string outErodedPath = argv[3];
    std::string outDarkPath = argv[4];

    if (neighborhoodSize <= 0) {
        std::cerr << "neighborhoodSize must be positive\n";
        return 1;
    }

    // OpenCV read image in BGR
    cv::Mat img = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << inputPath << std::endl;
        return 1;
    }

    int width = img.cols;
    int height = img.rows;
    size_t numPixels = (size_t)width * height;
    size_t srcBytes = numPixels * 3;
    size_t erodedBytes = numPixels * 3;
    size_t darkBytes = numPixels;

    unsigned char *d_src = nullptr;
    unsigned char *d_eroded = nullptr;
    unsigned char *d_dark = nullptr;

    // Allocate device memory
    CHECK_CUDA(cudaMalloc((void**)&d_src, srcBytes));
    CHECK_CUDA(cudaMalloc((void**)&d_eroded, erodedBytes));
    CHECK_CUDA(cudaMalloc((void**)&d_dark, darkBytes));

    // Copy source image to device (OpenCV Mat is BGR)
    CHECK_CUDA(cudaMemcpy(d_src, img.data, srcBytes, cudaMemcpyHostToDevice));

    // Launch kernel
    const int TILE_DIM = 16;
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid( (width + block.x - 1) / block.x,
               (height + block.y - 1) / block.y );

    int radius = (neighborhoodSize - 1) / 2;
    darkChannelKernel<<<grid, block>>>(d_src, d_eroded, d_dark, width, height, radius);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<unsigned char> h_eroded(erodedBytes);
    std::vector<unsigned char> h_dark(darkBytes);
    CHECK_CUDA(cudaMemcpy(h_eroded.data(), d_eroded, erodedBytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_dark.data(), d_dark, darkBytes, cudaMemcpyDeviceToHost));

    // Create OpenCV Mats for outputs
    cv::Mat eroded_mat(height, width, CV_8UC3, h_eroded.data());
    cv::Mat dark_mat(height, width, CV_8UC1, h_dark.data());

    // Save results
    if (!cv::imwrite(outErodedPath, eroded_mat)) {
        std::cerr << "Failed to write eroded output to " << outErodedPath << std::endl;
    }
    if (!cv::imwrite(outDarkPath, dark_mat)) {
        std::cerr << "Failed to write dark output to " << outDarkPath << std::endl;
    }

    // Cleanup
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_eroded));
    CHECK_CUDA(cudaFree(d_dark));

    std::cout << "Output: " << outErodedPath << " and " << outDarkPath << "\n";
    return 0;
}
