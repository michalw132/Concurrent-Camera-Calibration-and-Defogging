#include "photoInconsistencyCheck.cuh"
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

#define BLOCK 16

__global__
void photoInconsistencyKernel(
    const float* left,
    const float* right,
    const float* disparity,
    float* output,
    int width,
    int height,
    float epsilon2)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    float disp = disparity[idx];
    int x_aligned = __float2int_rn(x - disp);

    bool inside = (x_aligned >= 0 && x_aligned < width);

    x_aligned = max(0, min(width - 1, x_aligned));

    int warpedIdx = y * width + x_aligned;

    float dl = left[3*idx+0] - right[3*warpedIdx+0];
    float da = left[3*idx+1] - right[3*warpedIdx+1];
    float db = left[3*idx+2] - right[3*warpedIdx+2];

    float dist2 = dl*dl + da*da + db*db;

    if (dist2 > epsilon2)
        dist2 = epsilon2;

    if (!inside)
        dist2 = epsilon2;

    output[idx] = dist2;
}

__global__
void normalizeKernel(float* data, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (maxVal < 1e-6f) maxVal = 1.0f;
    data[idx] /= maxVal;
}

float computeMaxGPU(float* d_data, int size)
{
    std::vector<float> h_data(size);
    cudaMemcpy(h_data.data(), d_data, size * sizeof(float), cudaMemcpyDeviceToHost);

    float maxVal = 0.0f;
    for (int i = 0; i < size; i++)
        if (h_data[i] > maxVal)
            maxVal = h_data[i];

    return maxVal;
}

int photoInconsistencyCheckVideo(
    const std::string& leftVideo,
    const std::string& rightVideo,
    const std::string& disparityVideo,
    const std::string& outputPath,
    float epsilon)
{
    cv::VideoCapture capL(leftVideo);
    cv::VideoCapture capR(rightVideo);
    cv::VideoCapture capD(disparityVideo);

    if (!capL.isOpened() || !capR.isOpened() || !capD.isOpened())
        return -1;

    int width  = (int)capL.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)capL.get(cv::CAP_PROP_FRAME_HEIGHT);

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        capL.get(cv::CAP_PROP_FPS),
        cv::Size(width, height),
        false);

    float *d_left, *d_right, *d_disp, *d_output;
    size_t imgSize = width * height;

    cudaMalloc(&d_left,  imgSize * 3 * sizeof(float));
    cudaMalloc(&d_right, imgSize * 3 * sizeof(float));
    cudaMalloc(&d_disp,  imgSize * sizeof(float));
    cudaMalloc(&d_output,imgSize * sizeof(float));

    cv::Mat frameL, frameR, frameD;

    while (capL.read(frameL) &&
           capR.read(frameR) &&
           capD.read(frameD))
    {
        // Convert to Lab float
        cv::Mat labL, labR;
        cv::cvtColor(frameL, labL, cv::COLOR_BGR2Lab);
        cv::cvtColor(frameR, labR, cv::COLOR_BGR2Lab);

        labL.convertTo(labL, CV_32FC3);
        labR.convertTo(labR, CV_32FC3);

        cv::Mat dispGray;
        if (frameD.channels() == 3)
            cv::cvtColor(frameD, dispGray, cv::COLOR_BGR2GRAY);
        else
            dispGray = frameD;

        dispGray.convertTo(dispGray, CV_32F);

        cudaMemcpy(d_left,  labL.ptr<float>(), imgSize*3*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_right, labR.ptr<float>(), imgSize*3*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_disp,  frameD.ptr<float>(), imgSize*sizeof(float), cudaMemcpyHostToDevice);

        dim3 block(BLOCK, BLOCK);
        dim3 grid((width+BLOCK-1)/BLOCK,
                  (height+BLOCK-1)/BLOCK);

        photoInconsistencyKernel<<<grid, block>>>(
            d_left, d_right, d_disp,
            d_output,
            width, height,
            epsilon*epsilon);

        cudaDeviceSynchronize();

        float maxVal = computeMaxGPU(d_output, imgSize);

        normalizeKernel<<<(imgSize+255)/256,256>>>(
            d_output, maxVal, imgSize);

        cudaDeviceSynchronize();

        cv::Mat result(height, width, CV_32F);
        cudaMemcpy(result.ptr<float>(), d_output,
                   imgSize*sizeof(float),
                   cudaMemcpyDeviceToHost);

        result.convertTo(result, CV_8U, 255.0);
        writer.write(result);
    }

    cudaFree(d_left);
    cudaFree(d_right);
    cudaFree(d_disp);
    cudaFree(d_output);

    return 0;
}