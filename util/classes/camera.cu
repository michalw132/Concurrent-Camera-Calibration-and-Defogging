#include "camera.cuh"
#include "../defog/log.cuh"
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <chrono>

#define BLOCK 16

__constant__ CameraParams d_cam;

__global__
void depthToDispKernel(const float* __restrict__ depth, float* disp,
    int width, int height, size_t depth_pitch, size_t disp_pitch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float* drow = (const float*)((const char*)depth + y * depth_pitch);
    float* orow = (float*)((char*)disp  + y * disp_pitch);

    float d = fmaxf(drow[x], 1e-6f);
    orow[x] = (d_cam.baseline * d_cam.fx) / d;
}

__global__
void dispToDepthKernel(
    const float* __restrict__ disp,
    float* depth,
    int width, int height,
    size_t disp_pitch, size_t depth_pitch)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float* drow = (const float*)((const char*)disp  + y * disp_pitch);
    float* orow = (float*)((char*)depth + y * depth_pitch);

    float d = fmaxf(drow[x], 1e-6f);
    orow[x] = (d_cam.baseline * d_cam.fx) / d;
}

__global__
void depthToDistKernel(
    const float* __restrict__ depth,
    float* dist,
    int croppedWidth, int croppedHeight,
    size_t depth_pitch, size_t dist_pitch,
    CropPixels crop)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= croppedWidth || y >= croppedHeight) return;

    float X = (float)(x + crop.left);
    float Y = (float)(y + crop.top);

    float dx = X - d_cam.cx;
    float dy = Y - d_cam.cy;
    float scale = sqrtf(d_cam.fx * d_cam.fx + dx*dx + dy*dy) / d_cam.fx;

    const float* drow = (const float*)((const char*)depth + y * depth_pitch);
    float* orow = (float*)((char*)dist  + y * dist_pitch);

    orow[x] = drow[x] * scale;
}

__global__
void distToDepthKernel(
    const float* __restrict__ dist,
    float* depth,
    int croppedWidth, int croppedHeight,
    size_t dist_pitch, size_t depth_pitch,
    CropPixels crop)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= croppedWidth || y >= croppedHeight) return;

    float X = (float)(x + crop.left);
    float Y = (float)(y + crop.top);

    float dx = X - d_cam.cx;
    float dy = Y - d_cam.cy;
    float scale = sqrtf(d_cam.fx * d_cam.fx + dx*dx + dy*dy) / d_cam.fx;

    const float* drow = (const float*)((const char*)dist  + y * dist_pitch);
    float* orow = (float*)((char*)depth + y * depth_pitch);

    orow[x] = drow[x] / fmaxf(scale, 1e-6f);
}

// Internal helpers
void uploadCameraParams(const CameraParams& params)
{
    CHECK_CUDA(cudaMemcpyToSymbol(d_cam, &params, sizeof(CameraParams)));
}

static dim3 makeGrid(int width, int height)
{
    return dim3((width  + BLOCK - 1) / BLOCK,
                (height + BLOCK - 1) / BLOCK);
}

// type alias for KernelFn
using KernelFn = void(*)(
    float* d_in, float* d_out,
    int w, int h,
    size_t pitch_in, size_t pitch_out,
    CropPixels crop);

static int runSingleChannelVideo(
    const std::string&  inputPath,
    const std::string&  outputPath,
    const CameraParams& cam,
    CropPixels crop,
    KernelFn kernel)
{
    uploadCameraParams(cam);

    cv::VideoCapture cap(inputPath);
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open " << inputPath << "\n";
        return -1;
    }

    int width = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    int totalFrames = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);

    cv::VideoWriter writer(outputPath,
        cv::VideoWriter::fourcc('m','p','4','v'),
        fps, cv::Size(width, height), false);

    if (!writer.isOpened()) {
        std::cerr << "Error: Cannot open writer " << outputPath << "\n";
        return -1;
    }

    float  *d_in, *d_out;
    size_t  pitch_in, pitch_out;
    CHECK_CUDA(cudaMallocPitch(&d_in,  &pitch_in,  width * sizeof(float), height));
    CHECK_CUDA(cudaMallocPitch(&d_out, &pitch_out, width * sizeof(float), height));

    cv::Mat h_in, h_in_f, h_out(height, width, CV_32FC1), h_out8u;
    int frameIdx = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (cap.read(h_in))
    {
        if (h_in.channels() == 3)
            cv::cvtColor(h_in, h_in, cv::COLOR_BGR2GRAY);
        h_in.convertTo(h_in_f, CV_32F,
                       h_in.depth() == CV_8U ? 1.0/255.0 : 1.0);

        CHECK_CUDA(cudaMemcpy2D(
            d_in, pitch_in,
            h_in_f.ptr<float>(), h_in_f.step,
            width * sizeof(float), height,
            cudaMemcpyHostToDevice));

        kernel(d_in, d_out, width, height, pitch_in, pitch_out, crop);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy2D(
            h_out.ptr<float>(), h_out.step,
            d_out, pitch_out,
            width * sizeof(float), height,
            cudaMemcpyDeviceToHost));

        double minVal, maxVal;
        cv::minMaxLoc(h_out, &minVal, &maxVal);
        if (maxVal > 1e-6) h_out /= maxVal;
        h_out.convertTo(h_out8u, CV_8U, 255.0);
        writer.write(h_out8u);
    }

    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();
    std::cout << "\rProcessed " << frameIdx << " frames in "
              << elapsed << " seconds\n";

    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    cap.release();
    writer.release();
    return 0;
}

// Kernel launch wrappers
static void launchDepthToDisp(float* d_in, float* d_out,
    int w, int h, size_t pi, size_t po, CropPixels)
{
    depthToDispKernel<<<makeGrid(w,h), dim3(BLOCK,BLOCK)>>>(
        d_in, d_out, w, h, pi, po);
}

static void launchDispToDepth(float* d_in, float* d_out,
    int w, int h, size_t pi, size_t po, CropPixels)
{
    dispToDepthKernel<<<makeGrid(w,h), dim3(BLOCK,BLOCK)>>>(
        d_in, d_out, w, h, pi, po);
}

static void launchDepthToDist(float* d_in, float* d_out,
    int w, int h, size_t pi, size_t po, CropPixels crop)
{
    depthToDistKernel<<<makeGrid(w,h), dim3(BLOCK,BLOCK)>>>(
        d_in, d_out, w, h, pi, po, crop);
}

static void launchDistToDepth(float* d_in, float* d_out,
    int w, int h, size_t pi, size_t po, CropPixels crop)
{
    distToDepthKernel<<<makeGrid(w,h), dim3(BLOCK,BLOCK)>>>(
        d_in, d_out, w, h, pi, po, crop);
}

// Public video entry points
int depthToDispVideo(const std::string& p, const std::string& o,
                     const CameraParams& c)
{
    return runSingleChannelVideo(p, o, c, noCrop(), launchDepthToDisp);
}

int dispToDepthVideo(const std::string& p, const std::string& o,
                     const CameraParams& c)
{
    return runSingleChannelVideo(p, o, c, noCrop(), launchDispToDepth);
}

int depthToDistVideo(const std::string& p, const std::string& o,
                     const CameraParams& c, CropPixels crop)
{
    return runSingleChannelVideo(p, o, c, crop, launchDepthToDist);
}

int distToDepthVideo(const std::string& p, const std::string& o,
                     const CameraParams& c, CropPixels crop)
{
    return runSingleChannelVideo(p, o, c, crop, launchDistToDepth);
}