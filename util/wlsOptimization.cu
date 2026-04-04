#include "wlsOptimization.cuh"

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

#include <iostream>
#include <chrono>
#include <vector>
#include <cmath>
#include <algorithm>
#include <string>

#include "defog/log.cuh"

// Grayscale float conversion
static void toGrayF32(const cv::Mat& src, cv::Mat& dst)
{
    cv::Mat gray;
    if (src.channels() == 3) {
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    } else if (src.channels() == 4) {
        cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = src;
    }

    const double scale = (gray.depth() == CV_8U) ? (1.0 / 255.0) : 1.0;
    gray.convertTo(dst, CV_32F, scale);
}

// compute dx/dy affinity weights from guidance gradient
__global__
void computeAffinitiesKernel(
    const float* __restrict__ guidance,
    float* dx,
    float* dy,
    int width,
    int height,
    float lambda,
    float small_num)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    const float MAX_ABS_AFFINITY = 50.0f;
    const float MIN_DENOM = 1e-3f;

    if (y < height - 1) {
        float diff = guidance[(y + 1) * width + x] - guidance[idx];
        float denom = fmaxf(diff * diff + small_num, MIN_DENOM);
        float val = -lambda / denom;
        dy[idx] = fmaxf(val, -MAX_ABS_AFFINITY);
    } else {
        dy[idx] = 0.0f;
    }

    if (x < width - 1) {
        float diff = guidance[y * width + (x + 1)] - guidance[idx];
        float denom = fmaxf(diff * diff + small_num, MIN_DENOM);
        float val = -lambda / denom;
        dx[idx] = fmaxf(val, -MAX_ABS_AFFINITY);
    } else {
        dx[idx] = 0.0f;
    }
}

// compute column minima of in1
__global__
void colMinKernel(
    const float* __restrict__ in1,
    float* col_min,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    float m = in1[x];
    for (int y = 1; y < height; ++y) {
        m = fminf(m, in1[y * width + x]);
    }
    col_min[x] = m;
}

// apply boundary condition to top row
__global__
void applyBoundaryConditionKernel(
    float* in1,
    float* data_weight1,
    const float* col_min,
    int width)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    if (data_weight1[x] < 0.6f) {
        data_weight1[x] = 0.8f;
        in1[x] = col_min[x];
    }
}


// build diagonal and RHS
__global__
void buildDiagAndRhsKernel(
    const float* __restrict__ dx,
    const float* __restrict__ dy,
    const float* __restrict__ dw1,
    const float* __restrict__ dw2,
    const float* __restrict__ in1,
    const float* __restrict__ in2,
    float* __restrict__ diag,
    float* __restrict__ rhs,
    int width,
    int height,
    float reg)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int i = y * width + x;

    const float east  = (x < width  - 1) ? dx[i]         : 0.0f;
    const float west  = (x > 0)          ? dx[i - 1]     : 0.0f;
    const float south = (y < height - 1) ? dy[i]         : 0.0f;
    const float north = (y > 0)          ? dy[i - width] : 0.0f;

    const float d1 = (isfinite(dw1[i]) && dw1[i] > 0.0f) ? dw1[i] : 0.0f;
    const float d2 = (isfinite(dw2[i]) && dw2[i] > 0.0f) ? dw2[i] : 0.0f;

    float d = -(east + west + south + north) + d1 + d2 + reg;
    if (!isfinite(d) || d < 1e-4f) {
        d = 1e-4f;
    }

    diag[i] = d;
    rhs[i] = d1 * in1[i] + d2 * in2[i];
}

// initialize solution x = rhs / diag
__global__
void initSolutionKernel(
    const float* __restrict__ rhs,
    const float* __restrict__ diag,
    float* __restrict__ x,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float d = diag[i];
    x[i] = (isfinite(d) && fabsf(d) > 1e-8f) ? (rhs[i] / d) : 0.0f;
}

__global__
void jacobiIterationKernel(
    const float* __restrict__ xOld,
    float* __restrict__ xNew,
    const float* __restrict__ dx,
    const float* __restrict__ dy,
    const float* __restrict__ diag,
    const float* __restrict__ rhs,
    int width,
    int height,
    float omega)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int i = y * width + x;

    const float east  = (x < width - 1) ? dx[i] : 0.0f;
    const float west  = (x > 0) ? dx[i - 1] : 0.0f;
    const float south = (y < height - 1) ? dy[i] : 0.0f;
    const float north = (y > 0) ? dy[i - width] : 0.0f;

    float sumNbr = 0.0f;
    if (y > 0) sumNbr += north * xOld[i - width];
    if (x > 0) sumNbr += west * xOld[i - 1];
    if (x < width - 1) sumNbr += east * xOld[i + 1];
    if (y < height - 1) sumNbr += south * xOld[i + width];

    const float d = diag[i];
    float xJacobi = (fabsf(d) > 1e-8f) ? ((rhs[i] - sumNbr) / d) : 0.0f;

    float val = (1.0f - omega) * xOld[i] + omega * xJacobi;

    if (!isfinite(val)) val = 0.0f;
    val = fminf(1.0f, fmaxf(0.0f, val));

    xNew[i] = val;
}

__global__
void residualKernel(
    const float* __restrict__ x,
    const float* __restrict__ dx,
    const float* __restrict__ dy,
    const float* __restrict__ diag,
    const float* __restrict__ rhs,
    float* __restrict__ residual,
    int width,
    int height)
{
    int xpix = blockIdx.x * blockDim.x + threadIdx.x;
    int ypix = blockIdx.y * blockDim.y + threadIdx.y;
    if (xpix >= width || ypix >= height) return;

    const int i = ypix * width + xpix;

    const float east  = (xpix < width  - 1) ? dx[i]         : 0.0f;
    const float west  = (xpix > 0)          ? dx[i - 1]     : 0.0f;
    const float south = (ypix < height - 1) ? dy[i]         : 0.0f;
    const float north = (ypix > 0)          ? dy[i - width] : 0.0f;

    float Ax = diag[i] * x[i];
    if (ypix > 0) Ax += north * x[i - width];
    if (xpix > 0) Ax += west  * x[i - 1];
    if (xpix < width - 1) Ax += east  * x[i + 1];
    if (ypix < height - 1) Ax += south * x[i + width];

    residual[i] = fabsf(Ax - rhs[i]);
}

__global__
void dataWeightsKernel(
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* dw1,
    float* dw2,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const float wv = w[idx];
    const float bv = b[idx];
    dw1[idx] = (1.0f - wv) * bv;
    dw2[idx] = wv * (1.0f - bv);
}

static int wlsOptimizationFrameIterative(
    const cv::Mat& in1GrayF32,
    const cv::Mat& dataWeight1GrayF32,
    const cv::Mat& in2GrayF32,
    const cv::Mat& dataWeight2GrayF32,
    const cv::Mat& guidanceGrayF32,
    cv::Mat& outputGrayF32,
    float lambda)
{
    if (in1GrayF32.empty() || dataWeight1GrayF32.empty() ||
        in2GrayF32.empty() || dataWeight2GrayF32.empty() ||
        guidanceGrayF32.empty()) {
        std::cerr << "wlsOptimizationFrameIterative: empty input frame\n";
        return -1;
    }

    const int width = guidanceGrayF32.cols;
    const int height = guidanceGrayF32.rows;
    const int k = width * height;

    if (in1GrayF32.cols != width || in1GrayF32.rows != height ||
        dataWeight1GrayF32.cols != width || dataWeight1GrayF32.rows != height ||
        in2GrayF32.cols != width || in2GrayF32.rows != height ||
        dataWeight2GrayF32.cols != width || dataWeight2GrayF32.rows != height) {
        std::cerr << "wlsOptimizationFrameIterative: frame size mismatch\n";
        return -1;
    }

    // if (in1GrayF32.cols != width || in1GrayF32.rows != height ||
    //     dataWeight1GrayF32.cols != width || dataWeight1GrayF32.rows != height ||
    //     in2GrayF32.cols != width || in2GrayF32.rows != height ||
    //     dataWeight2GrayF32.cols != width || dataWeight2GrayF32.rows != height) {
    //     std::cerr << "wlsOptimizationFrameIterative: frame size mismatch\n";
    //     std::cerr << "  guidance : " << width << "x" << height << "\n";
    //     std::cerr << "  in1      : " << in1GrayF32.cols << "x" << in1GrayF32.rows << "\n";
    //     std::cerr << "  dw1      : " << dataWeight1GrayF32.cols << "x" << dataWeight1GrayF32.rows << "\n";
    //     std::cerr << "  in2      : " << in2GrayF32.cols << "x" << in2GrayF32.rows << "\n";
    //     std::cerr << "  dw2      : " << dataWeight2GrayF32.cols << "x" << dataWeight2GrayF32.rows << "\n";
    //     return -1;
    // } //remove later

    float *d_guidance = nullptr, *d_dx = nullptr, *d_dy = nullptr, *d_colMin = nullptr;
    float *d_in1 = nullptr, *d_dw1 = nullptr, *d_in2 = nullptr, *d_dw2 = nullptr;
    float *d_diag = nullptr, *d_rhs = nullptr, *d_x0 = nullptr, *d_x1 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_guidance, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dx, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dy, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_colMin, width * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&d_in1, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dw1, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_in2, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dw2, k * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&d_diag, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rhs, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x0, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x1, k * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_guidance, guidanceGrayF32.ptr<float>(),
                          k * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_in1, in1GrayF32.ptr<float>(),
                          k * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dw1, dataWeight1GrayF32.ptr<float>(),
                          k * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_in2, in2GrayF32.ptr<float>(),
                          k * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dw2, dataWeight2GrayF32.ptr<float>(),
                          k * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block2d(16, 16);
    dim3 grid2d((width + 15) / 16, (height + 15) / 16);
    dim3 block1d(256);
    dim3 gridCols((width + 255) / 256);
    const int threads1d = 256;
    const int blocks1d = (k + threads1d - 1) / threads1d;

    const float small_num = 1e-3f;
    const float reg = 1e-2f;
    const int maxIters = 120;
    const float omega = 0.8f;

    computeAffinitiesKernel<<<grid2d, block2d>>>(
        d_guidance, d_dx, d_dy, width, height, lambda, small_num);

    colMinKernel<<<gridCols, block1d>>>(d_in1, d_colMin, width, height);

    applyBoundaryConditionKernel<<<gridCols, block1d>>>(
        d_in1, d_dw1, d_colMin, width);

    buildDiagAndRhsKernel<<<grid2d, block2d>>>(
        d_dx, d_dy,
        d_dw1, d_dw2,
        d_in1, d_in2,
        d_diag, d_rhs,
        width, height,
        reg);

    initSolutionKernel<<<blocks1d, threads1d>>>(d_rhs, d_diag, d_x0, k);

    for (int it = 0; it < maxIters; ++it) {
        jacobiIterationKernel<<<grid2d, block2d>>>(
            d_x0, d_x1,
            d_dx, d_dy,
            d_diag, d_rhs,
            width, height,
            omega);
        std::swap(d_x0, d_x1);
    }

    outputGrayF32.create(height, width, CV_32F);
    CHECK_CUDA(cudaMemcpy(outputGrayF32.ptr<float>(), d_x0,
                          k * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(d_guidance));
    CHECK_CUDA(cudaFree(d_dx));
    CHECK_CUDA(cudaFree(d_dy));
    CHECK_CUDA(cudaFree(d_colMin));
    CHECK_CUDA(cudaFree(d_in1));
    CHECK_CUDA(cudaFree(d_dw1));
    CHECK_CUDA(cudaFree(d_in2));
    CHECK_CUDA(cudaFree(d_dw2));
    CHECK_CUDA(cudaFree(d_diag));
    CHECK_CUDA(cudaFree(d_rhs));
    CHECK_CUDA(cudaFree(d_x0));
    CHECK_CUDA(cudaFree(d_x1));

    return 0;
}

int wlsOptimizationVideo(
    const std::string& in1Video,
    const std::string& dataWeight1Video,
    const std::string& in2Video,
    const std::string& dataWeight2Video,
    const std::string& guidanceVideo,
    const std::string& outputPath,
    float lambda)
{
    cv::VideoCapture capIn1(in1Video);
    cv::VideoCapture capDW1(dataWeight1Video);
    cv::VideoCapture capIn2(in2Video);
    cv::VideoCapture capDW2(dataWeight2Video);
    cv::VideoCapture capG(guidanceVideo);

    if (!capIn1.isOpened() || !capDW1.isOpened() ||
        !capIn2.isOpened() || !capDW2.isOpened() || !capG.isOpened()) {
        std::cerr << "Error: Cannot open one or more input videos\n";
        return -1;
    }

    const int in1W = static_cast<int>(capIn1.get(cv::CAP_PROP_FRAME_WIDTH));
    const int in1H = static_cast<int>(capIn1.get(cv::CAP_PROP_FRAME_HEIGHT));

    const int dw1W = static_cast<int>(capDW1.get(cv::CAP_PROP_FRAME_WIDTH));
    const int dw1H = static_cast<int>(capDW1.get(cv::CAP_PROP_FRAME_HEIGHT));

    const int in2W = static_cast<int>(capIn2.get(cv::CAP_PROP_FRAME_WIDTH));
    const int in2H = static_cast<int>(capIn2.get(cv::CAP_PROP_FRAME_HEIGHT));

    const int dw2W = static_cast<int>(capDW2.get(cv::CAP_PROP_FRAME_WIDTH));
    const int dw2H = static_cast<int>(capDW2.get(cv::CAP_PROP_FRAME_HEIGHT));

    const int gW = static_cast<int>(capG.get(cv::CAP_PROP_FRAME_WIDTH));
    const int gH = static_cast<int>(capG.get(cv::CAP_PROP_FRAME_HEIGHT));

    const double fps = capG.get(cv::CAP_PROP_FPS);
    const int totalFrames = static_cast<int>(capG.get(cv::CAP_PROP_FRAME_COUNT));

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(gW, gH),
        false);

    if (!writer.isOpened()) {
        std::cerr << "Error: Cannot open writer " << outputPath << "\n";
        return -1;
    }

    cv::Mat frameIn1, frameDW1, frameIn2, frameDW2, frameG;
    cv::Mat frameIn1R, frameDW1R, frameIn2R, frameDW2R;

    cv::Mat fIn1, fDW1, fIn2, fDW2, fG;

    int frameIdx = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (capIn1.read(frameIn1) &&
           capDW1.read(frameDW1) &&
           capIn2.read(frameIn2) &&
           capDW2.read(frameDW2) &&
           capG.read(frameG))
    {
        // Resize everything to match guidance size
        if (frameIn1.cols != gW || frameIn1.rows != gH) {
            cv::resize(frameIn1, frameIn1R, cv::Size(gW, gH), 0, 0, cv::INTER_LINEAR);
        } else {
            frameIn1R = frameIn1;
        }

        if (frameDW1.cols != gW || frameDW1.rows != gH) {
            cv::resize(frameDW1, frameDW1R, cv::Size(gW, gH), 0, 0, cv::INTER_LINEAR);
        } else {
            frameDW1R = frameDW1;
        }

        if (frameIn2.cols != gW || frameIn2.rows != gH) {
            cv::resize(frameIn2, frameIn2R, cv::Size(gW, gH), 0, 0, cv::INTER_LINEAR);
        } else {
            frameIn2R = frameIn2;
        }

        if (frameDW2.cols != gW || frameDW2.rows != gH) {
            cv::resize(frameDW2, frameDW2R, cv::Size(gW, gH), 0, 0, cv::INTER_LINEAR);
        } else {
            frameDW2R = frameDW2;
        }

        toGrayF32(frameIn1R, fIn1);
        toGrayF32(frameDW1R, fDW1);
        toGrayF32(frameIn2R, fIn2);
        toGrayF32(frameDW2R, fDW2);
        toGrayF32(frameG, fG);

        cv::Mat refinedTransmission;
        int status = wlsOptimizationFrameIterative(
            fIn1, fDW1,
            fIn2, fDW2,
            fG,
            refinedTransmission,
            lambda);

        if (status != 0) {
            std::cerr << "wlsOptimizationFrameIterative failed at frame "
                      << frameIdx << "\n";
            std::cerr << "Frame sizes at failure:\n";
            std::cerr << "  fIn1: " << fIn1.cols << "x" << fIn1.rows << "\n";
            std::cerr << "  fDW1: " << fDW1.cols << "x" << fDW1.rows << "\n";
            std::cerr << "  fIn2: " << fIn2.cols << "x" << fIn2.rows << "\n";
            std::cerr << "  fDW2: " << fDW2.cols << "x" << fDW2.rows << "\n";
            std::cerr << "  fG  : " << fG.cols  << "x" << fG.rows  << "\n";
            return status;
        }

        cv::Mat result8u;
        refinedTransmission.convertTo(result8u, CV_8U, 255.0);
        writer.write(result8u);

        ++frameIdx;
        if (frameIdx % 10 == 0) {
            std::cout << "\rProcessing: " << frameIdx
                      << "/" << totalFrames << std::flush;
        }
    }

    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();

    std::cout << "\rProcessed " << frameIdx << " frames in "
              << elapsed << " seconds\n";

    writer.release();
    return 0;
}

int computeDataWeightsVideo(
    const std::string& wVideo,
    const std::string& bVideo,
    const std::string& dw1Path,
    const std::string& dw2Path)
{
    cv::VideoCapture capW(wVideo);
    cv::VideoCapture capB(bVideo);

    if (!capW.isOpened() || !capB.isOpened()) {
        std::cerr << "Error: Cannot open w or b video\n";
        return -1;
    }

    const int width = static_cast<int>(capW.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(capW.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = capW.get(cv::CAP_PROP_FPS);
    const int totalFrames = static_cast<int>(capW.get(cv::CAP_PROP_FRAME_COUNT));
    const int k = width * height;

    cv::VideoWriter writerDW1(
        dw1Path,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(width, height),
        false);

    cv::VideoWriter writerDW2(
        dw2Path,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(width, height),
        false);

    if (!writerDW1.isOpened() || !writerDW2.isOpened()) {
        std::cerr << "Error: Cannot open data weight writers\n";
        return -1;
    }

    float *d_w = nullptr, *d_b = nullptr, *d_dw1 = nullptr, *d_dw2 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dw1, k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dw2, k * sizeof(float)));

    const int threads = 256;
    const int blocks  = (k + threads - 1) / threads;

    cv::Mat frameW, frameB, fW, fB;
    cv::Mat out1(height, width, CV_32F);
    cv::Mat out2(height, width, CV_32F);

    int frameIdx = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    while (capW.read(frameW) && capB.read(frameB))
    {
        toGrayF32(frameW, fW);
        toGrayF32(frameB, fB);

        CHECK_CUDA(cudaMemcpy(d_w, fW.ptr<float>(), k * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, fB.ptr<float>(), k * sizeof(float), cudaMemcpyHostToDevice));

        dataWeightsKernel<<<blocks, threads>>>(d_w, d_b, d_dw1, d_dw2, k);

        CHECK_CUDA(cudaMemcpy(out1.ptr<float>(), d_dw1, k * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out2.ptr<float>(), d_dw2, k * sizeof(float), cudaMemcpyDeviceToHost));

        cv::Mat out1_8u, out2_8u;
        out1.convertTo(out1_8u, CV_8U, 255.0);
        out2.convertTo(out2_8u, CV_8U, 255.0);

        writerDW1.write(out1_8u);
        writerDW2.write(out2_8u);

        ++frameIdx;
        if (frameIdx % 30 == 0) {
            std::cout << "\rProcessing: " << frameIdx << "/" << totalFrames << std::flush;
        }
    }

    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - t0).count();

    std::cout << "\rProcessed " << frameIdx << " frames in " << elapsed << " seconds\n";

    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_dw1));
    CHECK_CUDA(cudaFree(d_dw2));

    writerDW1.release();
    writerDW2.release();

    return 0;
}