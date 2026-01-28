#ifndef TRANSMISSION_GUIDED_FILTERING_CUH
#define TRANSMISSION_GUIDED_FILTERING_CUH

#include <opencv2/opencv.hpp>

void computeTransmissionGuided(const cv::Mat& t, const cv::Mat& I, cv::Mat& t_refined, int window_size,
    float epsilon);

#endif // TRANSMISSION_GUIDED_FILTERING_CUH
