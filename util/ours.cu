/*
To - do list
In the MatLab theres a switch that shouldnt be needed
1) Then He_defogging is ran
2) convert transmission to disparity with known visibility
3) create foggy stereo matching instance
4) photo-inconsistency check
5) atmospheric light estimation
6) create the asm instances and convert disparity to transmission
7) transmission refinement and invert fog model
*/

#include <string>
#include <iostream> 

#include "defog/He_defogging.cuh"
#include "transmissionToDisparity.cuh" 
#include "foggyStereoMatching.cuh"
#include "photoInconsistencyCheck.cuh"
#include "atmosphericLightEstimation.cuh"

int main(int argc, char** argv)
{
    auto startTime = std::chrono::high_resolution_clock::now();

    // Hard-coded paths for now
    std::string leftVideo = "../test/testData/left_1.mp4";
    std::string dehazedPath = "../test/output/output_dehazed.mp4";
    std::string transmissionPath = "../test/output/output_transmission.mp4";
    std::string disparityPath = "../test/output/output_disparity.mp4";
    std::string darkPath = "../test/output/output_dark.mp4";
    std::string erodedPath = "../test/output/output_eroded.mp4";
    
    // Camera parameters
    CameraParams cam;
    cam.fx = 700.0f;
    cam.fy = 700.0f;
    cam.cx = 640.0f;
    cam.cy = 360.0f;
    cam.baseline = 0.54f;
    
    float visibility = 50.0f;
    
    // Step 1: He_defogging
    std::cout << "He_defogging:\n";
    int status = He_defogging(leftVideo, 5, 0.5f, dehazedPath, transmissionPath, darkPath, erodedPath);
    if (status != 0) {
        std::cerr << "He_defogging failed\n";
        return status;
    }

    // Step 2: Convert transmission to disparity
    // print emssage
    std::cout << "transmissionToDisparity:\n";
    status = transmissionToDisparity(transmissionPath, cam, visibility, disparityPath);
    if (status != 0) {
        std::cerr << "transmissionToDisparity failed\n";
        return status;
    }
    std::cout << "Disparity video written to: " << disparityPath << "\n";

    // Step 3: Create foggy stereo matching instance
    std::string rightVideo = "../test/testData/right_1.mp4";
    std::string stereoDisp = "../test/output/output_stereo_disparity.mp4";
    std::cout << "foggyStereoMatchingVideo:\n";
    status = foggyStereoMatchingVideo(
        leftVideo,
        rightVideo,
        stereoDisp,
        64,
        false
    );

    if (status != 0) {
        std::cerr << "foggyStereoMatchingVideo failed\n";
        return status;
    }

    std::cout << "Stereo disparity written to: " << stereoDisp << "\n";

    // Step 4: Photo-inconsistency check
    std::cout << "photoInconsistencyCheckVideo:\n";
    std::string photoPath = "../test/output/output_photo_inconsistency.mp4";

    status = photoInconsistencyCheckVideo(
        dehazedPath, // left
        rightVideo, // right
        stereoDisp,
        photoPath,
        5.0f // epsilon
    );

    if (status != 0) {
        std::cerr << "photoInconsistencyCheck failed\n";
        return status;
    }
    
    std::cout << "Photo inconsistency video written to: " << photoPath << "\n";

    // Step 5: atmospheric light estimation
    std::string atmosphericPath = "../test/output/output_atmospheric_light.mp4";
    std::cout << "atmosphericLightEstimationVideo:\n";

    status = atmosphericLightEstimationVideo(
        leftVideo,
        photoPath,
        atmosphericPath,
        64
    );

    if (status != 0) {
        std::cerr << "atmosphericLightEstimationVideo failed\n";
        return status;
    }

    std::cout << "Atmospheric light video written to: " << atmosphericPath << "\n";
    

    // Step 6: create the asm instances and convert disparity to transmission
    
    std::cout << "\rTotal run time: "
    << std::chrono::duration_cast<std::chrono::seconds>(
           std::chrono::high_resolution_clock::now() - startTime).count()
    << " seconds\n";
    return 0;
}
