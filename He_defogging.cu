/*To do

This is the ordering of the VSSMD file equivalent
darkChannel                         - DONE
estimate_atmospheric_light_rf       - DONE
transmission_initial                - TOFIX
transmission_guided_filtering       - TODO
clip_to_unit_range                  - DONE
inverse_haze_linear                 - DONE
clip_to_unit_range                  - DONE

"R" is the output in the matlab
*/

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <string>

#include "getDarkChannel.cuh"
#include "estimateAtmosphericLightRF.cuh"
#include "transmissionInitial.cuh"
#include "transmissionGuidedFiltering.cuh"
#include "inverseHazeLinear.cuh"

#include "log.cuh"

// Sample usage:
// nvcc He_defogging.cu getDarkChannel.cu estimateAtmosphericLightRF.cu transmissionInitial.cu transmissionGuidedFiltering.cu inverseHazeLinear.cu -o He_defogging `pkg-config --cflags --libs opencv4` -lcudart

// ./He_defogging video_filepath neighberhood_size threshold output_dark.mp4 output_eroded.mp4 output_transmission.mp4 output_dehazed.mp4
// ./He_defogging test/testData/fog_car_view.mp4 5 0.1 test/testData/output_dark.mp4 test/testData/output_eroded.mp4 test/testData/output_transmission.mp4 test/testData/output_dehazed.mp4

int main(int argc, char** argv)
{
    if (argc != 8) {
        std::cerr << "Usage: " << argv[0] << " <input_video> <neighborhood_size> <t_thresh> <output_dark_video> <output_eroded_video> <output_transmission_video> <output_dehazed_video>\n";
        std::cerr << "Example: " << argv[0] << " input.mp4 15 0.1 output_dark.mp4 output_eroded.mp4 output_transmission.mp4 output_dehazed.mp4\n";
        return -1;
    }

    std::string inputPath = argv[1];
    int neighborhoodSize = std::stoi(argv[2]);
    float t_thresh = std::stof(argv[3]);
    std::string outputDarkPath = argv[4];
    std::string outputErodedPath = argv[5];
    std::string outputTransmissionPath = argv[6];
    std::string outputDehazedPath = argv[7];

    if (neighborhoodSize <= 0 || neighborhoodSize % 2 == 0) {
        std::cerr << "Error: neighborhood_size must be a positive odd number\n";
        return -1;
    }

    if (t_thresh <= 0.0f || t_thresh >= 1.0f) {
        std::cerr << "Error: t_thresh must be in range (0, 1)\n";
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
    std::cout << "  Transmission threshold: " << t_thresh << "\n";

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

    cv::VideoWriter writerDehazed(
        outputDehazedPath,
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

    if (!writerDehazed.isOpened()) {
        std::cerr << "Error: Cannot create output dehazed video file: " << outputDehazedPath << "\n";
        return -1;
    }

    cv::Mat frame, darkVideo, erodedVideo, darkChannelBGR;
    cv::Mat transmissionInitial, transmissionClipped, transmissionVisualization;
    cv::Mat dehazedOutput;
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

        // Normalize atmospheric light
        cv::Vec3f atmosphericLightFloat(
            atmosphericLight[0] / 255.0f,
            atmosphericLight[1] / 255.0f,
            atmosphericLight[2] / 255.0f
        );

        // Initial transmission estimate
        computeTransmissionInitial(erodedVideo, transmissionInitial, atmosphericLightFloat);

        // Guided filtering refinement
        cv::Mat transmissionRefined;
        int window_size = 60;  // Adjust as needed
        float epsilon = 0.0001f;  // Adjust as needed
        computeTransmissionGuided(transmissionInitial, frame, transmissionRefined, window_size, epsilon);

        // Does same thing as clip_to_unit_range
        cv::min(cv::max(transmissionRefined, 0.0f), 1.0f, transmissionClipped);

        // Convert transmission to 8-bit for CUDA
        cv::Mat transmission8U;
        transmissionClipped.convertTo(transmission8U, CV_8UC1, 255.0);

        // Inverse haze (CUDA, outputs CV_8UC3)
        inverseHazeLinear(
            frame,
            transmission8U,
            atmosphericLightFloat,
            dehazedOutput,
            t_thresh
        );

        // Second clip_to_unit_range
        cv::Mat dehazedFloat, dehazedClipped;
        dehazedOutput.convertTo(dehazedFloat, CV_32FC3, 1.0f / 255.0f);
        cv::min(cv::max(dehazedFloat, 0.0f), 1.0f, dehazedClipped);
        dehazedClipped.convertTo(dehazedOutput, CV_8UC3, 255.0f);
        
        // Write outputs
        // Dark channel
        cv::cvtColor(darkVideo, darkChannelBGR, cv::COLOR_GRAY2BGR);
        writerDark.write(darkChannelBGR);

        // Eroded
        writerEroded.write(erodedVideo);

        // Transmission
        cv::Mat transmissionVisualization;
        cv::cvtColor(transmission8U, transmissionVisualization, cv::COLOR_GRAY2BGR);
        writerTransmission.write(transmissionVisualization);

        // Dehazed
        writerDehazed.write(dehazedOutput);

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
    std::cout << "Dehazed video saved to: " << outputDehazedPath << "\n";

    // Cleanup
    cap.release();
    writerDark.release();
    writerEroded.release();
    writerTransmission.release();
    writerDehazed.release();

    // Ensure all resources are freed
    cudaDeviceReset();

    return 0;
}
