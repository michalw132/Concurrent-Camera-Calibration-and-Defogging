#ifndef GET_DARK_CHANNEL_CUH
#define GET_DARK_CHANNEL_CUH

#include <opencv2/opencv.hpp>

void computeDarkChannel(const cv::Mat& src, cv::Mat& dark, cv::Mat& eroded, int neighborhoodSize);

#endif // GET_DARK_CHANNEL_CUH
