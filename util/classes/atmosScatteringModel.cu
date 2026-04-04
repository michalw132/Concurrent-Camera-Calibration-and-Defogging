#include "atmosScatteringModel.cuh"
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <chrono>

__global__
void distToTransKernel(
    const float* __restrict__ distance, float* transmission, float beta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    transmission[idx] = __expf(-beta * distance[idx]);
}

__global__
void transToDistKernel(
    const float* __restrict__ transmission, float* distance, float beta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float t = fmaxf(transmission[idx], 1e-6f);
    distance[idx] = -__logf(t) / beta;
}

__global__
void clearToFoggyKernel(
    const float* __restrict__ clear,
    const float* __restrict__ transmission,
    float* foggy,
    float atmos0, float atmos1, float atmos2,
    int size,
    bool clamp)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float t = transmission[idx];
    float one_minus_t = 1.0f - t;

    float f0 = clear[3*idx+0] * t + atmos0 * one_minus_t;
    float f1 = clear[3*idx+1] * t + atmos1 * one_minus_t;
    float f2 = clear[3*idx+2] * t + atmos2 * one_minus_t;

    if (clamp)
    {
        f0 = fminf(fmaxf(f0, 0.0f), 1.0f);
        f1 = fminf(fmaxf(f1, 0.0f), 1.0f);
        f2 = fminf(fmaxf(f2, 0.0f), 1.0f);
    }

    foggy[3*idx+0] = f0;
    foggy[3*idx+1] = f1;
    foggy[3*idx+2] = f2;
}


__global__
void foggyToClearKernel(
    const float* __restrict__ foggy,
    const float* __restrict__ transmission,
    float* clear,
    float atmos0, float atmos1, float atmos2,
    int size,
    bool clamp,
    bool lowerBounded)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float t = transmission[idx];

    if (lowerBounded)
    {
        // transmission_lb = 1 - min(foggy ./ atmos)  across channels
        float r0 = (atmos0 > 1e-6f) ? foggy[3*idx+0] / atmos0 : 1.0f;
        float r1 = (atmos1 > 1e-6f) ? foggy[3*idx+1] / atmos1 : 1.0f;
        float r2 = (atmos2 > 1e-6f) ? foggy[3*idx+2] / atmos2 : 1.0f;
        float t_lb = 1.0f - fminf(r0, fminf(r1, r2));
        t = fmaxf(t, t_lb);
    }

    t = fmaxf(t, 1e-6f);

    float c0 = (foggy[3*idx+0] - atmos0) / t + atmos0;
    float c1 = (foggy[3*idx+1] - atmos1) / t + atmos1;
    float c2 = (foggy[3*idx+2] - atmos2) / t + atmos2;

    if (clamp)
    {
        c0 = fminf(fmaxf(c0, 0.0f), 1.0f);
        c1 = fminf(fmaxf(c1, 0.0f), 1.0f);
        c2 = fminf(fmaxf(c2, 0.0f), 1.0f);
    }

    clear[3*idx+0] = c0;
    clear[3*idx+1] = c1;
    clear[3*idx+2] = c2;
}

// Internal helpe, upload a single-channel float frame to GPU
static void uploadGray(cv::Mat& frame, float* d_buf, int imgSize)
{
    cv::Mat gray;
    if (frame.channels() == 3)
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    else
        gray = frame;

    gray.convertTo(gray, CV_32F, 1.0 / 255.0);
    cudaMemcpy(d_buf, gray.ptr<float>(),
               imgSize * sizeof(float), cudaMemcpyHostToDevice);
}

// Upload a three-channel float frame to GPU
static void uploadColor(cv::Mat& frame, float* d_buf, int imgSize)
{
    cv::Mat f32;
    frame.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    cudaMemcpy(d_buf, f32.ptr<float>(),
               imgSize * 3 * sizeof(float), cudaMemcpyHostToDevice);
}

// Input: single-channel distance video, Output: single-channel transmission video
int distToTransVideo(const std::string&distanceVideo, const std::string& outputPath, const AtmosScatteringModel& asm_model)
{
    cv::VideoCapture cap(distanceVideo);
    if (!cap.isOpened()) return -1;

    int width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int imgSize = width * height;

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        cap.get(cv::CAP_PROP_FPS),
        cv::Size(width, height),
        false);

    float *d_dist, *d_trans;
    cudaMalloc(&d_dist,  imgSize * sizeof(float));
    cudaMalloc(&d_trans, imgSize * sizeof(float));

    int threads = 256;
    int blocks = (imgSize + threads - 1) / threads;

    cv::Mat frame;
    while (cap.read(frame))
    {
        uploadGray(frame, d_dist, imgSize);

        distToTransKernel<<<blocks, threads>>>(
            d_dist, d_trans, asm_model.beta, imgSize);

        cudaDeviceSynchronize();

        cv::Mat result(height, width, CV_32F);
        cudaMemcpy(result.ptr<float>(), d_trans,
                   imgSize * sizeof(float), cudaMemcpyDeviceToHost);

        result.convertTo(result, CV_8U, 255.0);
        writer.write(result);
    }

    cudaFree(d_dist);
    cudaFree(d_trans);
    return 0;
}

int clearToFoggyVideo(const std::string& clearVideo, const std::string& transmissionVideo, const std::string& outputPath,
    const AtmosScatteringModel& asm_model, bool clamp)
{
    cv::VideoCapture capC(clearVideo);
    cv::VideoCapture capT(transmissionVideo);
    if (!capC.isOpened() || !capT.isOpened()) return -1;

    int width = (int)capC.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)capC.get(cv::CAP_PROP_FRAME_HEIGHT);
    int imgSize = width * height;

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        capC.get(cv::CAP_PROP_FPS),
        cv::Size(width, height),
        true);

    float *d_clear, *d_trans, *d_foggy;
    cudaMalloc(&d_clear, imgSize * 3 * sizeof(float));
    cudaMalloc(&d_trans, imgSize * sizeof(float));
    cudaMalloc(&d_foggy, imgSize * 3 * sizeof(float));

    int threads = 256;
    int blocks = (imgSize + threads - 1) / threads;

    cv::Mat frameC, frameT;
    while (capC.read(frameC) && capT.read(frameT))
    {
        uploadColor(frameC, d_clear, imgSize);
        uploadGray (frameT, d_trans, imgSize);

        clearToFoggyKernel<<<blocks, threads>>>(
            d_clear, d_trans, d_foggy,
            asm_model.atmos[0],
            asm_model.atmos[1],
            asm_model.atmos[2],
            imgSize, clamp);

        cudaDeviceSynchronize();

        cv::Mat result(height, width, CV_32FC3);
        cudaMemcpy(result.ptr<float>(), d_foggy,
                   imgSize * 3 * sizeof(float), cudaMemcpyDeviceToHost);

        result.convertTo(result, CV_8UC3, 255.0);
        writer.write(result);
    }

    cudaFree(d_clear);
    cudaFree(d_trans);
    cudaFree(d_foggy);
    return 0;
}

int foggyToClearVideo(const std::string& foggyVideo, const std::string& transmissionVideo, const std::string& outputPath,
    const AtmosScatteringModel& asm_model,
    bool clamp,
    bool lowerBounded)
{
    cv::VideoCapture capF(foggyVideo);
    cv::VideoCapture capT(transmissionVideo);
    if (!capF.isOpened() || !capT.isOpened()) return -1;

    int width = (int)capF.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)capF.get(cv::CAP_PROP_FRAME_HEIGHT);
    int imgSize = width * height;

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        capF.get(cv::CAP_PROP_FPS),
        cv::Size(width, height),
        true);

    float *d_foggy, *d_trans, *d_clear;
    cudaMalloc(&d_foggy, imgSize * 3 * sizeof(float));
    cudaMalloc(&d_trans, imgSize * sizeof(float));
    cudaMalloc(&d_clear, imgSize * 3 * sizeof(float));

    int threads = 256;
    int blocks  = (imgSize + threads - 1) / threads;

    cv::Mat frameF, frameT;
    while (capF.read(frameF) && capT.read(frameT))
    {
        uploadColor(frameF, d_foggy, imgSize);
        uploadGray (frameT, d_trans, imgSize);

        foggyToClearKernel<<<blocks, threads>>>(
            d_foggy, d_trans, d_clear,
            asm_model.atmos[0],
            asm_model.atmos[1],
            asm_model.atmos[2],
            imgSize, clamp, lowerBounded);

        cudaDeviceSynchronize();

        cv::Mat result(height, width, CV_32FC3);
        cudaMemcpy(result.ptr<float>(), d_clear,
                   imgSize * 3 * sizeof(float), cudaMemcpyDeviceToHost);

        result.convertTo(result, CV_8UC3, 255.0);
        writer.write(result);
    }

    cudaFree(d_foggy);
    cudaFree(d_trans);
    cudaFree(d_clear);
    return 0;
}

int transToDistVideo(const std::string& transmissionVideo, const std::string& outputPath, float visibility)
{
    float beta = VIS_BETA_PRODUCT / visibility;

    cv::VideoCapture cap(transmissionVideo);
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open " << transmissionVideo << "\n";
        return -1;
    }

    int width = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    int totalFrames = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
    int imgSize = width * height;

    cv::VideoWriter writer(outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        fps, cv::Size(width, height), false);

    if (!writer.isOpened()) {
        std::cerr << "Error: Cannot open writer " << outputPath << "\n";
        return -1;
    }

    float *d_trans, *d_dist;
    cudaMalloc(&d_trans, imgSize * sizeof(float));
    cudaMalloc(&d_dist, imgSize * sizeof(float));

    int threads = 256;
    int blocks  = (imgSize + threads - 1) / threads;

    cv::Mat frame, frameF, result(height, width, CV_32F), result8u;
    int frameIdx = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (cap.read(frame))
    {
        if (frame.channels() == 3)
            cv::cvtColor(frame, frame, cv::COLOR_BGR2GRAY);
        frame.convertTo(frameF, CV_32F, 1.0 / 255.0);

        cudaMemcpy(d_trans, frameF.ptr<float>(),
                   imgSize * sizeof(float), cudaMemcpyHostToDevice);

        transToDistKernel<<<blocks, threads>>>(d_trans, d_dist, beta, imgSize);
        cudaDeviceSynchronize();

        cudaMemcpy(result.ptr<float>(), d_dist,
                   imgSize * sizeof(float), cudaMemcpyDeviceToHost);

        double minVal, maxVal;
        cv::minMaxLoc(result, &minVal, &maxVal);
        if (maxVal > 1e-6) result /= maxVal;

        result.convertTo(result8u, CV_8U, 255.0);
        writer.write(result8u);

        if (++frameIdx % 30 == 0)
            std::cout << "\rProcessing: " << frameIdx
                      << "/" << totalFrames << std::flush;
    }

    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "\rProcessed " << frameIdx << " frames in "
              << elapsed << " seconds\n";

    cudaFree(d_trans);
    cudaFree(d_dist);
    cap.release();
    writer.release();
    return 0;
}