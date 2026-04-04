#ifndef CAMERA
#define CAMERA

#include <opencv2/opencv.hpp>
#include <string>

// Camera presets, mirrors Camera.m constant properties
enum class CameraName { PAD, VKITTI, FRIDA3 };

struct CameraParams
{
    float baseline;
    float fx, fy;
    float cx, cy;
    int   height, width;
};

inline CameraParams makeCameraParams(CameraName name)
{
    switch (name)
    {
        case CameraName::PAD:
            return { 0.202993f, 2355.722801f, 2355.722801f,
                     988.138054f, 508.051838f, 1024, 1920 };
        case CameraName::VKITTI:
            return { 0.532725f, 725.0087f, 725.0087f,
                     620.5f, 187.0f, 375, 1242 };
        case CameraName::FRIDA3:
        default:
            return { 0.5f, 700.0f, 700.0f,
                     320.0f, 240.0f, 480, 640 };
    }
}

inline CameraParams makeCameraParams(const std::string& name)
{
    if (name == "pad") return makeCameraParams(CameraName::PAD);
    if (name == "vkitti") return makeCameraParams(CameraName::VKITTI);
    if (name == "frida3") return makeCameraParams(CameraName::FRIDA3);
}

// Upload to CUDA __constant__ memory
void uploadCameraParams(const CameraParams& params);

// Cropped-pixel descriptor, mirrors MATLAB options.cropped_pixels = [0, 0, 0, 0]
struct CropPixels { int top, bottom, left, right; };
inline CropPixels noCrop() { return {0, 0, 0, 0}; }

// Kernel declarations
__global__ void depthToDispKernel(
    const float* __restrict__ depth,
    float* disp,
    int width, int height,
    size_t depth_pitch, size_t disp_pitch);

__global__ void dispToDepthKernel(
    const float* __restrict__ disp,
    float* depth,
    int width, int height,
    size_t disp_pitch, size_t depth_pitch);

__global__ void depthToDistKernel(
    const float* __restrict__ depth,
    float* dist,
    int croppedWidth, int croppedHeight,
    size_t depth_pitch, size_t dist_pitch,
    CropPixels crop);

__global__ void distToDepthKernel(
    const float* __restrict__ dist,
    float* depth,
    int croppedWidth, int croppedHeight,
    size_t dist_pitch, size_t depth_pitch,
    CropPixels crop);


// Video level entry points
int depthToDispVideo(
    const std::string& depthVideo,
    const std::string& outputPath,
    const CameraParams& cam);

int dispToDepthVideo(
    const std::string& dispVideo,
    const std::string& outputPath,
    const CameraParams& cam);

int depthToDistVideo(
    const std::string& depthVideo,
    const std::string& outputPath,
    const CameraParams& cam,
    CropPixels crop = {0,0,0,0});

int distToDepthVideo(
    const std::string& distVideo,
    const std::string& outputPath,
    const CameraParams& cam,
    CropPixels crop = {0,0,0,0});

#endif // CAMERA