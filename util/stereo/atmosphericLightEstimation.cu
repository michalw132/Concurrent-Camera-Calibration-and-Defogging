#include "atmosphericLightEstimation.cuh"
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <iostream>
#include <vector>
#include <cmath>

#define BLOCK 16


__global__
void extractCroppedKernel(
    const float* __restrict__ l_u,
    float* cropped,
    int width,
    int height,
    int maxDisp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x; // column in cropped
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int croppedWidth = width - maxDisp;
    if (x >= croppedWidth || y >= height) return;

    int srcIdx     = y * width        + (x + maxDisp);
    int dstIdx     = y * croppedWidth +  x;

    cropped[dstIdx] = l_u[srcIdx];
}

__global__
void fillAtmosphericLightKernel(
    float* output,
    float  lA0, float lA1, float lA2,
    int    size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[3*idx + 0] = lA0;
    output[3*idx + 1] = lA1;
    output[3*idx + 2] = lA2;
}

static int findAtmosphericLightIndex(
    const float* d_luCropped,
    int croppedSize,
    float topFraction)
{
    thrust::device_vector<float> d_vals(d_luCropped, d_luCropped + croppedSize);
    thrust::device_vector<int> d_idx(croppedSize);
    thrust::sequence(d_idx.begin(), d_idx.end());

    thrust::sort_by_key(d_vals.begin(), d_vals.end(), d_idx.begin());

    float topNumPixels = topFraction * croppedSize;
    int floorTop = (int)std::floor(topNumPixels);
    int smallestDispsCount = floorTop + ((floorTop + 1) % 2);   // make odd
    smallestDispsCount = std::max(1, std::min(smallestDispsCount, croppedSize));

    int medianPos = (int)std::ceil(smallestDispsCount / 2.0) - 1; 
    medianPos = std::max(0, std::min(medianPos, smallestDispsCount - 1));

    int chosenFlatIdx = d_idx[medianPos];
    return chosenFlatIdx;
}

int atmosphericLightEstimationVideo(
    const std::string& leftIntensityVideo,
    const std::string& leftColorVideo,
    const std::string& outputPath,
    int maxDisp,
    float l_A[3]) //added for step 6
{
    cv::VideoCapture capU(leftIntensityVideo);
    cv::VideoCapture capI(leftColorVideo);

    if (!capU.isOpened() || !capI.isOpened())
        return -1;

    int width  = (int)capU.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)capU.get(cv::CAP_PROP_FRAME_HEIGHT);

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        capU.get(cv::CAP_PROP_FPS),
        cv::Size(width, height),
        true);

    int croppedWidth = width - maxDisp;
    int imgSize      = width  * height;
    int croppedSize  = croppedWidth * height;

    float *d_lu, *d_luCropped, *d_output;
    cudaMalloc(&d_lu, imgSize * sizeof(float));
    cudaMalloc(&d_luCropped, croppedSize * sizeof(float));
    cudaMalloc(&d_output, imgSize * 3 * sizeof(float));

    cv::Mat frameU, frameI;

    while (capU.read(frameU) && capI.read(frameI))
    {
        cv::Mat luMat;
        if (frameU.channels() == 3)
            cv::cvtColor(frameU, luMat, cv::COLOR_BGR2GRAY);
        else
            luMat = frameU.clone();
        luMat.convertTo(luMat, CV_32F);

        cudaMemcpy(d_lu, luMat.ptr<float>(),
                   imgSize * sizeof(float), cudaMemcpyHostToDevice);

        dim3 block(BLOCK, BLOCK);
        dim3 grid((croppedWidth + BLOCK - 1) / BLOCK,
                  (height + BLOCK - 1) / BLOCK);

        extractCroppedKernel<<<grid, block>>>(
            d_lu, d_luCropped,
            width, height, maxDisp);

        cudaDeviceSynchronize();

        int flatIdx = findAtmosphericLightIndex(d_luCropped, croppedSize, 0.001f);

        int croppedRow = flatIdx / croppedWidth;
        int croppedCol = flatIdx % croppedWidth;
        int fullCol    = croppedCol + maxDisp;

        cv::Vec3b colorBGR = frameI.at<cv::Vec3b>(croppedRow, fullCol);
        float lA0 = l_A[0]; //for step 6
        float lA1 = l_A[1];
        float lA2 = l_A[2];

        fillAtmosphericLightKernel<<<(imgSize + 255) / 256, 256>>>(
            d_output, lA0, lA1, lA2, imgSize);

        cudaDeviceSynchronize();

        cv::Mat result(height, width, CV_32FC3);
        cudaMemcpy(result.ptr<float>(), d_output,
                   imgSize * 3 * sizeof(float), cudaMemcpyDeviceToHost);

        result.convertTo(result, CV_8UC3);
        writer.write(result);
    }

    cudaFree(d_lu);
    cudaFree(d_luCropped);
    cudaFree(d_output);

    return 0;
}
