#ifndef FOGGY_STEREO_MATCHING_CUH
#define FOGGY_STEREO_MATCHING_CUH

#include <opencv2/opencv.hpp>
#include <string>

void foggyStereo(const cv::Mat& left, const cv::Mat& right, cv::Mat& disp);

int foggyStereoMatchingVideo(const std::string& leftVideoPath,
                             const std::string& rightVideoPath,
                             const std::string& outputPath,
                             const std::string& weightsOutputPath,
                             int maxDisparity,
                             bool visualize = false);

#endif // FOGGY_STEREO_MATCHING_CUH