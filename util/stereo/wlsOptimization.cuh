#ifndef WLS_OPTIMIZATION
#define WLS_OPTIMIZATION

#include <opencv2/opencv.hpp>

int computeDataWeightsVideo(
    const std::string& wVideo,
    const std::string& bVideo,
    const std::string& dw1Path,
    const std::string& dw2Path);

int wlsOptimizationVideo(
    const std::string& in1Video,
    const std::string& dataWeight1Video,
    const std::string& in2Video,
    const std::string& dataWeight2Video,
    const std::string& guidanceVideo,
    const std::string& outputPath,
    float lambda);

#endif // WLS_OPTIMIZATION