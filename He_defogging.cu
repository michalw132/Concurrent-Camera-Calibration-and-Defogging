/*To do

This is the ordering of the VSSMD file equivalent
darkChannel
estimate_atmospheric_light_dcp
estimate_atmospheric_light_rf
transmission_initial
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
#include "log.cuh"

// Sample usage:
// nvcc He_defogging.cu getDarkChannel.cu -o He_defogging `pkg-config --cflags --libs opencv4`
// ./He_defogging test/testData/test_no_fog.mp4 15 test/testData/output_dark.mp4 test/testData/output_eroded.mp4
// Currently outputs the dark and eroded video for debugging purposes

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::cerr << "Usage: " << argv[0] << " <input_video> <neighborhood_size> <output_dark_video> <output_eroded_video>\n";
        std::cerr << "Example: " << argv[0] << " input.mp4 15 output_dark.mp4 output_eroded.mp4\n";
        return -1;
    }

    std::string inputPath = argv[1];
    int neighborhoodSize = std::stoi(argv[2]);
    std::string outputDarkPath = argv[3];
    std::string outputErodedPath = argv[4];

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

    // Create video writers for both outputs
    cv::VideoWriter writerDark(
        outputDarkPath,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        //int fourcc = cv::VideoWriter::fourcc('a','v','c','1');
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

    if (!writerDark.isOpened()) {
        std::cerr << "Error: Cannot create output dark channel video file: " << outputDarkPath << "\n";
        return -1;
    }

    if (!writerEroded.isOpened()) {
        std::cerr << "Error: Cannot create output eroded video file: " << outputErodedPath << "\n";
        return -1;
    }

    cv::Mat frame, darkVideo, erodedVideo, darkChannelBGR;
    int frameCount = 0;

    std::cout << "\nProcessing video...\n";

    while (true) {
        cap >> frame;
        if (frame.empty()) {
            break;
        }

        frameCount++;

        // Compute dark channel using GPU
        computeDarkChannel(frame, darkVideo, erodedVideo, neighborhoodSize);

        // Convert dark channel to 3-channel for visualization
        cv::cvtColor(darkVideo, darkChannelBGR, cv::COLOR_GRAY2BGR);

        // Write both frames to output videos
        writerDark.write(darkChannelBGR);
        writerEroded.write(erodedVideo);

        // Progress indicator
        if (frameCount % 30 == 0 || frameCount == totalFrames) {
            std::cout << "Processed " << frameCount << "/" << totalFrames 
                      << " frames (" << (100 * frameCount / totalFrames) << "%)\r" << std::flush;
        }
    }

    std::cout << "\nProcessing complete!\n";
    std::cout << "Dark channel saved to: " << outputDarkPath << "\n";
    std::cout << "Eroded image saved to: " << outputErodedPath << "\n";

    // Cleanup
    cap.release();
    writerDark.release();
    writerEroded.release();

    return 0;
}
