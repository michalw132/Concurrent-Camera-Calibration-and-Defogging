#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/opencv.hpp>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#include "foggyStereoMatching.cuh"
#include "defog/log.cuh"

//TODO: results are not at all good at the minute
// Add a left–right consistency check


constexpr int CENSUS_WIN = 7; // change this to the below?
//(CENSUS_WIN*CENSUS_WIN - 1) <= 64
constexpr int MAX_DISP   = 32;// 64 orignally
constexpr int PDHG_ITERS = 40;

// Census transform grayscale
__global__ void censusKernel(const uint8_t* img, uint64_t* census,int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int r = CENSUS_WIN / 2;
    uint8_t center = img[y * w + x];
    uint64_t bits = 0;
    int idx = 0;

    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx == 0 && dy == 0) continue;
            int xx = min(max(x + dx, 0), w - 1);
            int yy = min(max(y + dy, 0), h - 1);
            bits |= ((img[yy * w + xx] < center) ? 1ULL : 0ULL) << idx++;
        }
    }
    census[y * w + x] = bits;
}

// Cost volume
   __global__ void costVolumeKernel(const uint64_t* left, const uint64_t* right, uint8_t* cost, int w, int h, int max_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    uint64_t lc = left[idx];

    for (int d = 0; d <= max_disp; d++) {
        int xr = x - d;
        uint8_t hdist;

        if (xr >= 0) {
            uint64_t rc = right[y * w + xr];
            hdist = __popcll(lc ^ rc);
        } else {
            hdist = 64;  // max census distance
        }

        cost[idx * (max_disp + 1) + d] = hdist;
    }
}

// Winner takes all
__global__ void wtaKernel(const uint8_t* cost, float* disp, int w, int h, int max_disp)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    uint8_t best = 255;
    int best_d = 0;

    for (int d = 0; d <= max_disp; d++) {
        uint8_t c = cost[(y * w + x) * (max_disp + 1) + d];
        if (c < best) {
            best = c;
            best_d = d;
        }
    }
    disp[y * w + x] = float(best_d) / float(max_disp);
}

// Gradient + divergence
__device__ inline float2 grad(const float* u, int x, int y, int w, int h)
{
    float ux = (x + 1 < w) ? u[y * w + x + 1] - u[y * w + x] : 0.f;
    float uy = (y + 1 < h) ? u[(y + 1) * w + x] - u[y * w + x] : 0.f;
    return make_float2(ux, uy);
}

__device__ inline float div(const float2* p, int x, int y, int w, int h)
{
    float dx = p[y * w + x].x - ((x > 0) ? p[y * w + x - 1].x : 0.f);
    float dy = p[y * w + x].y - ((y > 0) ? p[(y - 1) * w + x].y : 0.f);
    return dx + dy;
}


// PDHG refinement
__global__ void pdhgKernel(float* u,float* u0, float2* p, int w, int h, float lambda, float tau, float sigma)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;

    float2 g = grad(u, x, y, w, h);
    float2 pp = p[idx];
    pp.x += sigma * g.x;
    pp.y += sigma * g.y;

    float n = sqrtf(pp.x * pp.x + pp.y * pp.y);
    if (n > lambda) {
        pp.x *= lambda / n;
        pp.y *= lambda / n;
    }
    p[idx] = pp;

    float d = div(p, x, y, w, h);
    float unew = (u[idx] + tau * (d + u0[idx])) / (1.f + tau);
    u[idx] = fminf(1.f, fmaxf(0.f, unew));
}


int foggyStereoMatchingVideo(const std::string& leftVideoPath, const std::string& rightVideoPath, const std::string& outputPath, int maxDisparity, bool visualize)
{
    cv::VideoCapture capL(leftVideoPath);
    cv::VideoCapture capR(rightVideoPath);

    if (!capL.isOpened() || !capR.isOpened()) {
        std::cerr << "Failed to open stereo videos\n";
        return -1;
    }

    int w = (int)capL.get(cv::CAP_PROP_FRAME_WIDTH);
    int h = (int)capL.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = capL.get(cv::CAP_PROP_FPS);

    cv::VideoWriter writer(
        outputPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(w, h),
        false
    );

    if (!writer.isOpened()) {
        std::cerr << "Failed to open output video\n";
        return -2;
    }

    cv::Mat frameL, frameR, grayL, grayR, disp;

    while (true) {
        if (!capL.read(frameL) || !capR.read(frameR))
            break;

        cv::cvtColor(frameL, grayL, cv::COLOR_BGR2GRAY);
        cv::cvtColor(frameR, grayR, cv::COLOR_BGR2GRAY);

        foggyStereo(grayL, grayR, disp);

        cv::Mat disp8;
        disp.convertTo(disp8, CV_8U, 255.0);

        writer.write(disp8);

        if (visualize) {
            cv::imshow("Foggy Stereo Disparity", disp8);
            if (cv::waitKey(1) == 27) break;
        }
    }

    return 0;
}
 
void foggyStereo(const cv::Mat& left, const cv::Mat& right, cv::Mat& disp)
{
    int w = left.cols;
    int h = left.rows;

    uint8_t *d_l, *d_r;
    uint64_t *d_lc, *d_rc;
    uint8_t *d_cost;
    float *d_u, *d_u0;
    float2 *d_p;

    size_t imgSize = w * h;

    CHECK_CUDA(cudaMalloc(&d_l, imgSize));
    CHECK_CUDA(cudaMalloc(&d_r, imgSize));
    CHECK_CUDA(cudaMalloc(&d_lc, imgSize * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_rc, imgSize * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_cost, imgSize * (MAX_DISP + 1)));
    CHECK_CUDA(cudaMalloc(&d_u, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_u0, imgSize * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_p, imgSize * sizeof(float2)));

    CHECK_CUDA(cudaMemcpy(d_l, left.data, imgSize, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_r, right.data, imgSize, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_p, 0, imgSize * sizeof(float2)));

    dim3 bs(16, 16);
    dim3 gs((w + 15) / 16, (h + 15) / 16);

    censusKernel<<<gs, bs>>>(d_l, d_lc, w, h);
    censusKernel<<<gs, bs>>>(d_r, d_rc, w, h);
    costVolumeKernel<<<gs, bs>>>(d_lc, d_rc, d_cost, w, h, MAX_DISP);
    wtaKernel<<<gs, bs>>>(d_cost, d_u0, w, h, MAX_DISP);

    CHECK_CUDA(cudaMemcpy(d_u, d_u0, imgSize * sizeof(float), cudaMemcpyDeviceToDevice));

    for (int i = 0; i < PDHG_ITERS; i++) {
        pdhgKernel<<<gs, bs>>>(d_u, d_u0, d_p, w, h, 0.1f, 0.2f, 0.2f);
    }

    disp.create(h, w, CV_32F);
    CHECK_CUDA(cudaMemcpy(disp.data, d_u, imgSize * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_l); cudaFree(d_r); cudaFree(d_lc); cudaFree(d_rc);
    cudaFree(d_cost); cudaFree(d_u); cudaFree(d_u0); cudaFree(d_p);
}

