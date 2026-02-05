#ifndef INVERSE_HAZE_LINEAR
#define INVERSE_HAZE_LINEAR

#include <opencv2/opencv.hpp>

void inverseHazeLinear(const cv::Mat& I, const cv::Mat& t, const cv::Vec3f& L, cv::Mat& R, float t_thresh);

#endif // INVERSE_HAZE_LINEAR
