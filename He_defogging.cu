/*To do

This is the ordering of the VSSMD file equivalent
darkChannel                         - outputs dark and eroded
estimate_atmospheric_light_rf       - takes original and dark
transmission_initial                - takes eroded and atmospheric light
transmission_guided_filtering
clip_to_unit_range
inverse_haze_linear
clip_to_unit_range

"R" is the output in the matlab
*/

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <string>

#include "getDarkChannel.cuh"
#include "estimateAtmosphericLightRF.cuh"
#include "transmissionInitial.cuh"

#include "log.cuh"

// Sample usage:
// nvcc He_defogging.cu getDarkChannel.cu estimateAtmosphericLightRF.cu transmissionInitial.cu -o He_defogging `pkg-config --cflags --libs opencv4` -lcudart
// ./He_defogging test/testData/no_fog.mp4 15 test/testData/output_dark.mp4 test/testData/output_eroded.mp4 test/testData/output_transmission.mp4
// Currently outputs the dark, eroded, and transmission video for debugging purposes

int main(int argc, char** argv)
{
    if (argc != 6) {
        std::cerr << "Usage: " << argv[0] << " <input_video> <neighborhood_size> <output_dark_video> <output_eroded_video> <output_transmission_video>\n";
        std::cerr << "Example: " << argv[0] << " input.mp4 15 output_dark.mp4 output_eroded.mp4 output_transmission.mp4\n";
        return -1;
    }

    std::string inputPath = argv[1];
    int neighborhoodSize = std::stoi(argv[2]);
    std::string outputDarkPath = argv[3];
    std::string outputErodedPath = argv[4];
    std::string outputTransmissionPath = argv[5];

    if (neighborhoodSize <= 0 || neighborhoodSize % 2 == 0) {
        std::cerr << "Error: neighborhood_size must be a positive odd number\n";
        return -1;
    }

    std::ifstream fileCheck(inputPath);
    if (!fileCheck.good()) {
        std::cerr << "Error: Input file does not exist: " << inputPath << "\n";
        return -1;
    }
    fileCheck.close();

    cv::VideoCapture cap;
    
    cap.open(inputPath, cv::CAP_FFMPEG);
    
    // If the above fails, try the below
    if (!cap.isOpened()) {
        std::cout << "Trying default backend...\n";
        cap.open(inputPath);
    }
    
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open video file: " << inputPath << "\n";
        return -1;
    }

    // Get video properties
    int frameWidth = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameHeight = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0 || std::isnan(fps)) fps = 30.0;
    int totalFrames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    std::cout << "Video properties:\n";
    std::cout << "  Resolution: " << frameWidth << "x" << frameHeight << "\n";
    std::cout << "  FPS: " << fps << "\n";
    std::cout << "  Total frames: " << totalFrames << "\n";
    std::cout << "  Neighborhood size: " << neighborhoodSize << "\n";

    // Create video writers for outputs
    cv::VideoWriter writerDark(
        outputDarkPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(frameWidth, frameHeight),
        true
    );

    cv::VideoWriter writerEroded(
        outputErodedPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(frameWidth, frameHeight),
        true
    );

    cv::VideoWriter writerTransmission(
        outputTransmissionPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(frameWidth, frameHeight),
        true
    );

    if (!writerDark.isOpened()) {
        std::cerr << "Error: Cannot create output dark channel video file: " << outputDarkPath << "\n";
        return -1;
    }

    if (!writerEroded.isOpened()) {
        std::cerr << "Error: Cannot create output eroded video file: " << outputErodedPath << "\n";
        return -1;
    }

    if (!writerTransmission.isOpened()) {
        std::cerr << "Error: Cannot create output transmission video file: " << outputTransmissionPath << "\n";
        return -1;
    }

    cv::Mat frame, darkVideo, erodedVideo, darkChannelBGR;
    cv::Mat transmissionInitial, transmissionVisualization;
    int frameCount = 0;

    // Variables required for atmospheric light estimation
    cv::Vec3b atmosphericLight;
    int atmosphericLightIndex;
    bool firstFrame = true;

    std::cout << "\nProcessing video...\n";

    while (true) {
        cap >> frame;
        if (frame.empty()) {
            break;
        }

        frameCount++;

        // Compute dark channel using GPU
        computeDarkChannel(frame, darkVideo, erodedVideo, neighborhoodSize);

        // Estimate atmospheric light from first frame 
        if (firstFrame) {
            computeAtmosphericLightRF(darkVideo, frame, atmosphericLight, atmosphericLightIndex);
            
            std::cout << "\nAtmospheric Light estimated from first frame:\n";
            std::cout << "  B: " << (int)atmosphericLight[0] << "\n";
            std::cout << "  G: " << (int)atmosphericLight[1] << "\n";
            std::cout << "  R: " << (int)atmosphericLight[2] << "\n";
            std::cout << "  Pixel index: " << atmosphericLightIndex << "\n";
            std::cout << "  Pixel location: (" 
                      << (atmosphericLightIndex % frameWidth) << ", "
                      << (atmosphericLightIndex / frameWidth) << ")\n\n";
            
            firstFrame = false;
        }

        // Compute initial transmission map using GPU
        // Convert atmosphericLight from Vec3b to Vec3f for the function
        cv::Vec3f atmosphericLightFloat(
            static_cast<float>(atmosphericLight[0]),
            static_cast<float>(atmosphericLight[1]),
            static_cast<float>(atmosphericLight[2])
        );
        computeTransmission(erodedVideo, transmissionInitial, atmosphericLightFloat);

        // Convert transmission map to visualization
        transmissionInitial.convertTo(transmissionVisualization, CV_8UC1, 255.0);
        cv::cvtColor(transmissionVisualization, transmissionVisualization, cv::COLOR_GRAY2BGR);

        // Convert dark channel to 3-channel for visualization
        cv::cvtColor(darkVideo, darkChannelBGR, cv::COLOR_GRAY2BGR);

        // Mark the atmospheric light pixel on the eroded output
        int px = atmosphericLightIndex % frameWidth;
        int py = atmosphericLightIndex / frameWidth;
        cv::circle(erodedVideo, cv::Point(px, py), 5, cv::Scalar(0, 0, 255), 2);

        // Write frames to output videos
        writerDark.write(darkChannelBGR);
        writerEroded.write(erodedVideo);
        writerTransmission.write(transmissionVisualization);

        // Progress indicator
        if (frameCount % 30 == 0 || frameCount == totalFrames) {
            std::cout << "Processed " << frameCount << "/" << totalFrames 
                      << " frames (" << (100 * frameCount / totalFrames) << "%)\r" << std::flush;
        }
    }

    std::cout << "\nProcessing complete!\n";
    std::cout << "Dark channel saved to: " << outputDarkPath << "\n";
    std::cout << "Eroded image saved to: " << outputErodedPath << "\n";
    std::cout << "Transmission map saved to: " << outputTransmissionPath << "\n";

    // Cleanup
    cap.release();
    writerDark.release();
    writerEroded.release();
    writerTransmission.release();

    // Ensure all resources are freed
    cudaDeviceReset();

    return 0;
}
