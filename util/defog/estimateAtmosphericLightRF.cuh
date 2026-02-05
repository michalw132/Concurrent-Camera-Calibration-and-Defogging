#ifndef ESTIMATE_ATMOSPHERIC_LIGHT_RF_CUH
#define ESTIMATE_ATMOSPHERIC_LIGHT_RF_CUH

#include <opencv2/opencv.hpp>

void computeAtmosphericLightRF(const cv::Mat& darkChannel, const cv::Mat& originalFrame, cv::Vec3b& L, int& index_L);

#endif // ESTIMATE_ATMOSPHERIC_LIGHT_RF_CUH
