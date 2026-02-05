#ifndef TRANSMISSION_INITIAL_CUH
#define TRANSMISSION_INITIAL_CUH

#include <opencv2/opencv.hpp>

void computeTransmissionInitial(const cv::Mat& eroded, cv::Mat& transmission, const cv::Vec3f& atmosphericLight);

#endif // TRANSMISSION_INITIAL_CUH
