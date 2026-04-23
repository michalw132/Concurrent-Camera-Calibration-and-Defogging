#include <string>
#include <iostream>

#include "util/defog/He_defogging.cuh"
#include "util/stereo/foggyStereoMatching.cuh"
#include "util/stereo/photoInconsistencyCheck.cuh"
#include "util/stereo/atmosphericLightEstimation.cuh"
#include "util/classes/camera.cuh"
#include "util/classes/atmosScatteringModel.cuh"
#include "util/stereo/wlsOptimization.cuh"

int main(int argc, char** argv)
{
    auto startTime = std::chrono::high_resolution_clock::now();

    // Ensure exactly 2 arguments are provided
    if (argc != 3)
    {
        std::cerr << "Usage: " << argv[0] << " <left_video_path> <right_video_path>" << std::endl;
        std::cerr << "Example: ./ours test/testData/left_1.mp4 test/testData/right_1.mp4" << std::endl;
        return 1;
    }

    // Get input paths from aguements
    std::string leftVideo = argv[1];
    std::string rightVideo = argv[2];

    std::string dehazedPath = "test/output/output_dehazed.mp4";
    std::string transmissionPath = "test/output/output_transmission.mp4";
    std::string disparityPath = "test/output/output_disparity.mp4";
    std::string darkPath = "test/output/output_dark.mp4";
    std::string erodedPath = "test/output/output_eroded.mp4";
    
    // Camera parameters
    CameraParams cam;
    cam.fx = 700.0f;
    cam.fy = 700.0f;
    cam.cx = 640.0f;
    cam.cy = 360.0f;
    cam.baseline = 0.54f;
    
    float visibility = 50.0f;
    
    // Step 1: He_defogging
    auto time = std::chrono::high_resolution_clock::now();
    std::cout << "Step 1: He_defogging\n";
    int status = He_defogging(leftVideo, 5, 0.5f, dehazedPath, transmissionPath, darkPath, erodedPath);
    if (status != 0) {
        std::cerr << "He_defogging failed\n";
        return status;
    }
    std::cout << "\rStep 1 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";


    // Step 2: Convert transmission to disparity
    time = std::chrono::high_resolution_clock::now();
    const std::string distancePath = "test/output/distance.mp4";
    const std::string depthPath    = "test/output/depth.mp4";

    CropPixels cropPixels = noCrop();

    std::cout << "Step 2: transToDistVideo, distToDepthVideo, depthToDispVideo\n";
    status = transToDistVideo(transmissionPath, distancePath, visibility);
    if (status != 0) {
        std::cerr << "transToDistVideo failed\n";
        return status;
    }

    status = distToDepthVideo(distancePath, depthPath, cam, cropPixels);
    if (status != 0) {
        std::cerr << "distToDepthVideo failed\n";
        return status;
    }

    status = depthToDispVideo(depthPath, disparityPath, cam);
    if (status != 0) {
        std::cerr << "depthToDispVideo failed\n";
        return status;
    }

    std::cout << "\rStep 2 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";


    // Step 3: Foggy stereo matching
    time = std::chrono::high_resolution_clock::now();
    std::string stereoDisp = "test/output/output_stereo_disparity.mp4";
    std::string stereoWeights = "test/output/output_stereo_weights.mp4";
    std::cout << "Step 3: foggyStereoMatchingVideo\n";
    status = foggyStereoMatchingVideo(
        leftVideo, rightVideo,
        stereoDisp, stereoWeights,
        64, false);
    if (status != 0) {
        std::cerr << "foggyStereoMatchingVideo failed\n";
        return status;
    }

    std::cout << "\rStep 3 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";


    // Step 4: Photo-inconsistency check
    time = std::chrono::high_resolution_clock::now();
    std::cout << "Step 4: photoInconsistencyCheckVideo\n";
    std::string photoPath = "test/output/output_photo_inconsistency.mp4";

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

    std::cout << "\rStep 4 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";


    // Step 5: atmospheric light estimation
    time = std::chrono::high_resolution_clock::now();
    std::string atmosphericPath = "test/output/output_atmospheric_light.mp4";
    std::cout << "Step 5: atmosphericLightEstimationVideo\n";

    float l_A[3] = {0.f, 0.f, 0.f};
    status = atmosphericLightEstimationVideo(
        leftVideo,
        leftVideo,
        atmosphericPath,
        64,
        l_A
    );

    if (status != 0) {
        std::cerr << "atmosphericLightEstimationVideo failed\n";
        return status;
    }

    std::cout << "\rStep 5 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";
    

    // Step 6: create the asm instances and convert disparity to transmission
    time = std::chrono::high_resolution_clock::now();
    std::cout << "Step 6: makeAtmosScatteringModel, dispToDepthVideo, depthToDistVideo, distToTransVideo\n";
    AtmosScatteringModel asm_model = makeAtmosScatteringModel(visibility, l_A);

    const std::string depthBarPath = "test/output/depth_bar.mp4";
    status = dispToDepthVideo(disparityPath, depthBarPath, cam);
    if (status != 0) {
        std::cerr << "dispToDepthVideo failed\n";
        return status;
    }

    const std::string distBarPath = "test/output/dist_bar.mp4";
    status = depthToDistVideo(depthBarPath, distBarPath, cam, cropPixels);
    if (status != 0) {
        std::cerr << "depthToDistVideo failed\n";
        return status;
    }

    const std::string transBarPath = "test/output/trans_bar.mp4";
    status = distToTransVideo(distBarPath, transBarPath, asm_model);
    if (status != 0) {
        std::cerr << "distToTransVideo failed\n";
        return status;
    }

    std::cout << "\rStep 6 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";


    // Step 7: Transmission refinement + invert fog model
    time = std::chrono::high_resolution_clock::now();
    std::cout << "Step 7: computeDataWeightsVideo, wlsOptimizationVideo, foggyToClearVideo\n";
    const std::string dw1Path = "test/output/data_weight1.mp4";
    const std::string dw2Path = "test/output/data_weight2.mp4";
    const std::string transRefined = "test/output/trans_refined.mp4";
    const std::string outputFinal = "test/output/output_final.mp4";

    status = computeDataWeightsVideo(
        stereoWeights,
        photoPath,
        dw1Path,
        dw2Path);
    if (status != 0) {
        std::cerr << "computeDataWeightsVideo failed\n";
        return status;
    }

    status = wlsOptimizationVideo(
        transmissionPath,
        dw1Path,
        transBarPath,
        dw2Path,
        leftVideo,
        transRefined,
        0.01f);
    if (status != 0) {
        std::cerr << "wlsOptimizationVideo failed\n";
        return status;
    }

    status = foggyToClearVideo(
        leftVideo,
        transRefined,//transmissionPath,//transRefined, //change if need be 
        outputFinal,
        asm_model,
        true,
        false); //changed to true if need be
    if (status != 0) {
        std::cerr << "foggyToClearVideo failed\n";
        return status;
    }
    std::cout << "Final output written to: " << outputFinal << "\n"; //change this to ultimate output path

    std::cout << "\rStep 7 time: " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::high_resolution_clock::now() - time).count() << " seconds\n";

    std::cout << "\rTotal run time: " << std::chrono::duration_cast<std::chrono::seconds>(
           std::chrono::high_resolution_clock::now() - startTime).count() << " seconds\n";
    return 0;
}
