#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <string>

#include "getDarkChannel.cuh"
#include "estimateAtmosphericLightRF.cuh"
#include "transmissionInitial.cuh"
#include "transmissionGuidedFiltering.cuh"
#include "inverseHazeLinear.cuh"

#include "../log.cuh"

int He_defogging(
    const std::string& inputPath,
    int neighborhoodSize,
    float t_thresh,
    const std::string& outputDehazedPath,
    const std::string& outputTransmissionPath,
    const std::string& outputDarkPath,
    const std::string& outputErodedPath
)
{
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

    cv::VideoCapture cap(inputPath, cv::CAP_FFMPEG);
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open video file: " << inputPath << "\n";
        return -1;
    }

    int frameWidth = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frameHeight = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0 || std::isnan(fps)) fps = 30.0;
    int totalFrames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    std::cout << "Video properties:\n";
    std::cout << "Resolution: " << frameWidth << "x" << frameHeight << "\n";
    std::cout << "FPS: " << fps << "\n";
    std::cout << "Total frames: " << totalFrames << "\n";
    std::cout << "Neighborhood size: " << neighborhoodSize << "\n";
    std::cout << "Transmission threshold: " << t_thresh << "\n";

    auto startTime = std::chrono::high_resolution_clock::now();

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

    if (!writerDehazed.isOpened()) {
        std::cerr << "Error: Cannot create output dehazed video file\n";
        return -1;
    }

    cv::VideoWriter writerTransmission;
    bool saveTransmission = !outputTransmissionPath.empty();
    
    if (saveTransmission) {
        writerTransmission.open(
            outputTransmissionPath,
            cv::VideoWriter::fourcc('m','p','4','v'),
            fps,
            cv::Size(frameWidth, frameHeight),
            true
        );

        if (!writerTransmission.isOpened()) {
            std::cerr << "Error: Cannot create output transmission video file\n";
            return -1;
        }
    }

    cv::Mat frame, darkVideo, erodedVideo;
    cv::Mat transmissionInitial, transmissionClipped;
    cv::Mat dehazedOutput;

    // Variables required for atmospheric light estimation
    cv::Vec3b atmosphericLight;
    int atmosphericLightIndex;
    bool firstFrame = true;

    int frameCount = 0;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        frameCount++;

        computeDarkChannel(frame, darkVideo, erodedVideo, neighborhoodSize);

        if (firstFrame) {
            computeAtmosphericLightRF(darkVideo, frame, atmosphericLight, atmosphericLightIndex);
            firstFrame = false;
        }

        cv::Vec3f atmosphericLightFloat(
            atmosphericLight[0] / 255.0f,
            atmosphericLight[1] / 255.0f,
            atmosphericLight[2] / 255.0f
        );

        computeTransmissionInitial(erodedVideo, transmissionInitial, atmosphericLightFloat);

        cv::Mat transmissionRefined;
        // Adjust the window size and epsilon values (last two in below function) as needed
        computeTransmissionGuided(transmissionInitial, frame, transmissionRefined, 60, 0.0001f);

        cv::min(cv::max(transmissionRefined, 0.0f), 1.0f, transmissionClipped);

        cv::Mat transmission8U;
        transmissionClipped.convertTo(transmission8U, CV_8UC1, 255.0);

        // Save transmission map if requested
        if (saveTransmission) {
            cv::Mat transmission3ch;
            cv::cvtColor(transmission8U, transmission3ch, cv::COLOR_GRAY2BGR);
            writerTransmission.write(transmission3ch);
        }

        inverseHazeLinear(
            frame,
            transmission8U,
            atmosphericLightFloat,
            dehazedOutput,
            t_thresh
        );

        // Second clip_to_unit_range
        cv::Mat dehazedFloat;
        dehazedOutput.convertTo(dehazedFloat, CV_32FC3, 1.0f / 255.0f);
        cv::min(cv::max(dehazedFloat, 0.0f), 1.0f, dehazedFloat);
        dehazedFloat.convertTo(dehazedOutput, CV_8UC3, 255.0f);

        // Write all outputs
        // Dark channel
        cv::Mat darkChannelBGR;
        cv::cvtColor(darkVideo, darkChannelBGR, cv::COLOR_GRAY2BGR);
        writerDark.write(darkChannelBGR);

        // Eroded
        writerEroded.write(erodedVideo);

        // Dehazed
        writerDehazed.write(dehazedOutput);

        // Progress indicator
        if (frameCount % 30 == 0 || frameCount == totalFrames) {
            std::cout << "Processed " << frameCount << "/" << totalFrames << " frames\r" << std::flush;
        }
    }

    std::cout << "\rProcessed " << frameCount << " frames in "
              << std::chrono::duration_cast<std::chrono::seconds>(
                     std::chrono::high_resolution_clock::now() - startTime).count()
              << " seconds\n";
    std::cout << "Outputs saved:\n";
    std::cout << "  - Dark channel: " << outputDarkPath << "\n";
    std::cout << "  - Eroded: " << outputErodedPath << "\n";
    std::cout << "  - Dehazed: " << outputDehazedPath << "\n";
    if (saveTransmission) {
        std::cout << "  - Transmission: " << outputTransmissionPath << "\n";
    }

    cap.release();
    writerDark.release();
    writerEroded.release();
    writerDehazed.release();
    if (saveTransmission) {
        writerTransmission.release();
    }
    cudaDeviceReset();

    return 0;
}
