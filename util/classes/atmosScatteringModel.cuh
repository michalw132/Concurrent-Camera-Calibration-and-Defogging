#ifndef ATMOS_SCATTERING_MODEL
#define ATMOS_SCATTERING_MODEL

#include <opencv2/opencv.hpp>

struct AtmosScatteringModel
{
    float visibility;
    float atmos[3];
    float beta;
};

#ifndef VIS_BETA_PRODUCT
#define VIS_BETA_PRODUCT 3.912f // = -log(0.05) in MATLAB
#endif

inline AtmosScatteringModel makeAtmosScatteringModel(
    float        visibility,
    const float  atmos[3])
{
    AtmosScatteringModel m;
    m.visibility = visibility;
    m.atmos[0] = atmos[0];
    m.atmos[1] = atmos[1];
    m.atmos[2] = atmos[2];
    m.beta = VIS_BETA_PRODUCT / visibility;
    return m;
}

//Kernels
__global__ void distToTransKernel(
    const float* __restrict__ distance,
    float* transmission,
    float beta,
    int size);

__global__ void transToDistKernel(
    const float* __restrict__ transmission,
    float* distance,
    float beta,
    int size);

__global__ void clearToFoggyKernel(
    const float* __restrict__ clear,
    const float* __restrict__ transmission,
    float* foggy,
    float atmos0, float atmos1, float atmos2,
    int size,
    bool clamp);

__global__ void foggyToClearKernel(
    const float* __restrict__ foggy,
    const float* __restrict__ transmission,
    float* clear,
    float atmos0, float atmos1, float atmos2,
    int size,
    bool clamp,
    bool lowerBounded);

// Video level entry point
int distToTransVideo(
    const std::string& distanceVideo,
    const std::string&  outputPath,
    const AtmosScatteringModel& asm_model);

int clearToFoggyVideo(
    const std::string& clearVideo,
    const std::string& transmissionVideo,
    const std::string& outputPath,
    const AtmosScatteringModel& asm_model,
    bool clamp = true);

int foggyToClearVideo(
    const std::string& foggyVideo,
    const std::string& transmissionVideo,
    const std::string& outputPath,
    const AtmosScatteringModel& asm_model,
    bool clamp = true,
    bool lowerBounded = false);

int transToDistVideo(
    const std::string& transmissionVideo,
    const std::string& outputPath,
    float visibility);

#endif // ATMOS_SCATTERING_MODEL