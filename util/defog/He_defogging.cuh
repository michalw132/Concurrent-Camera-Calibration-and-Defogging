#ifndef HE_DEFOGGING
#define HE_DEFOGGING

#include <opencv2/opencv.hpp>

int He_defogging(
    const std::string& inputPath,
    int neighborhoodSize,
    float t_thresh,
    const std::string& outputDehazedPath,
    const std::string& outputTransmissionPath,
    const std::string& outputDarkPath,
    const std::string& outputErodedPath
);


#endif // HE_DEFOGGING