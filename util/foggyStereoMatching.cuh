#ifndef FOGGY_STEREO_MATCHING
#define FOGGY_STEREO_MATCHING
#include <string>
#include <opencv2/opencv.hpp>

void foggyStereo(const cv::Mat& leftGray, const cv::Mat& rightGray, cv::Mat& disparity
);

int foggyStereoMatchingVideo(const std::string& leftVideoPath, const std::string& rightVideoPath, const std::string& outputPath,
    int maxDisparity, bool visualize = false
);

#endif // FOGGY_STEREO_MATCHING