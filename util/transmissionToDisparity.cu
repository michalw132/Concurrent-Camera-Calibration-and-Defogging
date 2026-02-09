// transmissionToDisparity.cu
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

#include "transmissionToDisparity.cuh"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

__constant__ CameraParams d_cam;

void uploadCameraParams(const CameraParams& params)
{
    CUDA_CHECK(cudaMemcpyToSymbol(d_cam, &params, sizeof(CameraParams)));
}

__global__ void transmissionToDisparityKernel(
    const float* t,
    float* disp,
    int width,
    int height,
    size_t t_pitch,
    size_t disp_pitch,
    float beta
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float* trow = (const float*)((const char*)t + y * t_pitch);
    float* drow = (float*)((char*)disp + y * disp_pitch);

    float tt = fmaxf(trow[x], 1e-6f);

    float dist = -logf(tt) / beta;

    float dx = (x - d_cam.cx) / d_cam.fx;
    float dy = (y - d_cam.cy) / d_cam.fy;
    float inv_norm = rsqrtf(dx*dx + dy*dy + 1.0f);
    float z = dist * inv_norm;

    drow[x] = (d_cam.fx * d_cam.baseline) / fmaxf(z, 1e-6f);
}

void transmissionToDisparityCUDA(
    float* d_transmission,
    float* d_disparity,
    int width,
    int height,
    size_t t_pitch,
    size_t disp_pitch,
    float visibility
)
{
    float beta = Constant_VIS_BETA_PRODUCT / visibility;

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    transmissionToDisparityKernel<<<grid, block>>>(
        d_transmission,
        d_disparity,
        width,
        height,
        t_pitch,
        disp_pitch,
        beta
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

int transmissionToDisparity(
    const std::string& transmissionPath,
    const CameraParams& cam,
    float visibility,
    const std::string& outputPath
)
{
    // Upload camera params
    uploadCameraParams(cam);

    cv::VideoCapture cap(transmissionPath);
    
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open transmission video: " << transmissionPath << "\n";
        return -1;
    }

    int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    int totalFrames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    cv::VideoWriter writer(outputPath, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                          fps, cv::Size(width, height), false);
    
    if (!writer.isOpened()) {
        std::cerr << "Error: Could not open video writer\n";
        return -1;
    }

    // Allocate GPU memory
    float *d_transmission, *d_disparity;
    size_t pitch;
    
    CUDA_CHECK(cudaMallocPitch(&d_transmission, &pitch, width * sizeof(float), height));
    CUDA_CHECK(cudaMallocPitch(&d_disparity, &pitch, width * sizeof(float), height));

    cv::Mat h_transmission, h_transmission_float, h_disparity, disparity8u;
    h_disparity.create(height, width, CV_32FC1);

    int frameIdx = 0;
    auto startTime = std::chrono::high_resolution_clock::now();

    while (cap.read(h_transmission)) {
        // Convert to float
        if (h_transmission.type() != CV_32FC1) {
            h_transmission.convertTo(h_transmission_float, CV_32F, 1.0 / 255.0);
        } else {
            h_transmission_float = h_transmission;
        }

        // Upload to GPU
        CUDA_CHECK(cudaMemcpy2D(
            d_transmission, pitch,
            h_transmission_float.ptr<float>(), h_transmission_float.step,
            width * sizeof(float), height,
            cudaMemcpyHostToDevice
        ));

        // Process on GPU
        transmissionToDisparityCUDA(d_transmission, d_disparity, width, height, pitch, pitch, visibility);

        // Download from GPU
        CUDA_CHECK(cudaMemcpy2D(
            h_disparity.ptr<float>(), h_disparity.step,
            d_disparity, pitch,
            width * sizeof(float), height,
            cudaMemcpyDeviceToHost
        ));

        // Normalize by max value
        double minVal, maxVal;
        cv::minMaxLoc(h_disparity, &minVal, &maxVal);
        
        if (maxVal > 1e-6) {
            h_disparity /= maxVal;
        }

        // Convert to 8-bit for video writing
        h_disparity.convertTo(disparity8u, CV_8U, 255.0);
        writer.write(disparity8u);

        if (++frameIdx % 30 == 0) {
            std::cout << "\rProcessing: " << frameIdx << "/" << totalFrames << std::flush;
        }
    }

    std::cout << "\rProcessed " << frameIdx << " frames in "
              << std::chrono::duration_cast<std::chrono::seconds>(
                     std::chrono::high_resolution_clock::now() - startTime).count()
              << " seconds\n";

    // Cleanup
    CUDA_CHECK(cudaFree(d_transmission));
    CUDA_CHECK(cudaFree(d_disparity));
    cap.release();
    writer.release();

    return 0;
}