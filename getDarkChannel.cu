#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#include "log.cuh"

// This will compute the dark channel of input image with respect to a square neighborhood patch using erosion

// Sample usage:
// nvcc getDarkChannel.cu -o getDarkChannel `pkg-config --cflags --libs opencv4`
// ./getDarkChannel test/testData/test.mp4 5 test/testData/output_dark.mp4

// To-do:
// Need to add parallelisation somewhere here to speed up the process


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

    dark[idx] = min(minR, min(minG, minB));
}

// Main
int main(int argc, char** argv)
{
    if (argc < 4) {
        std::cout << "Usage: " << argv[0]
                  << " inputVideo neighborhoodSize outputDark.avi\n";
        return 1;
    }

    std::string inputVideo = argv[1];
    int neighborhoodSize = atoi(argv[2]);
    std::string outputVideo = argv[3];

    if (neighborhoodSize <= 0) {
        std::cerr << "neighborhoodSize must be positive\n";
        return 1;
    }

    cv::VideoCapture cap(inputVideo);
    if (!cap.isOpened()) {
        std::cerr << "Failed to open video: " << inputVideo << "\n";
        return 1;
    }

    int width  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);

    cv::VideoWriter writer(
        outputVideo,
        //cv::VideoWriter::fourcc('m','p','4','v'), // results in an error, idk why
        cv::VideoWriter::fourcc('a','v','c','1'),
        fps,
        cv::Size(width, height),
        true
    );

    if (!writer.isOpened()) {
        std::cerr << "Failed to open output video\n";
        return 1;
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

    cv::Mat frame;
    cv::Mat darkMat(height, width, CV_8UC1);


    // Frame loop
    while (true) {
        cap >> frame;
        if (frame.empty())
            break;

        // Upload frame to GPU
        CHECK_CUDA(cudaMemcpy(d_src, frame.data,
                            srcBytes, cudaMemcpyHostToDevice));

        // Run kernel
        darkChannelKernel<<<grid, block>>>(
            d_src, d_eroded, d_dark,
            width, height, radius
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        // Download dark channel
        CHECK_CUDA(cudaMemcpy(darkMat.data, d_dark,
                            darkBytes, cudaMemcpyDeviceToHost));

        // Write (no display)
        cv::Mat darkBGR;
        cv::cvtColor(darkMat, darkBGR, cv::COLOR_GRAY2BGR);
        writer.write(darkBGR);
    }


    // Cleanup
    cudaFree(d_src);
    cudaFree(d_eroded);
    cudaFree(d_dark);

    cap.release();
    writer.release();

    return 0;
}
