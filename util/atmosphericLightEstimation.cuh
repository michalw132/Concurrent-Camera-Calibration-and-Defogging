#ifndef ATMOSPHERIC_LIGHT_ESTIMATION_CUH
#define ATMOSPHERIC_LIGHT_ESTIMATION_CUH

#include <string>

int atmosphericLightEstimationVideo(
    const std::string& leftIntensityVideo,
    const std::string& leftColorVideo,
    const std::string& outputPath,
    int maxDisp);

#endif // ATMOSPHERIC_LIGHT_ESTIMATION_CUH