#ifndef TRANSMISSION_TO_DISPARITY
#define TRANSMISSION_TO_DISPARITY

struct CameraParams {
    float fx, fy; // Focal lengths
    float cx, cy; // Principal point
    float baseline; // Stereo baseline in meters
};

constexpr float Constant_VIS_BETA_PRODUCT = 3.912f;

int transmissionToDisparity(
    const std::string& transmissionPath,
    const CameraParams& cam,
    float visibility,
    const std::string& outputPath
);

void transmissionToDisparityCUDA(
    float* d_transmission,
    float* d_disparity,
    int width,
    int height,
    size_t t_pitch,
    size_t disp_pitch,
    float visibility
);

void uploadCameraParams(const CameraParams& params);

#endif // TRANSMISSION_TO_DISPARITY