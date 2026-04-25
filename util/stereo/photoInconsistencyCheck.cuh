#ifndef PHOTO_INCONSISTENCY_CHECK_CUH
#define PHOTO_INCONSISTENCY_CHECK_CUH
#include <string>

int photoInconsistencyCheckVideo(
    const std::string& leftLabVideo,
    const std::string& rightLabVideo,
    const std::string& disparityVideo,
    const std::string& outputPath,
    float epsilon
);

#endif // PHOTO_INCONSISTENCY_CHECK_CUH