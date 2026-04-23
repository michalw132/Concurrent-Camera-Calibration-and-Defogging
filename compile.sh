#!/usr/bin/env bash

nvcc \
    ours.cu \
    util/defog/He_defogging.cu \
    util/defog/getDarkChannel.cu \
    util/defog/estimateAtmosphericLightRF.cu \
    util/defog/transmissionInitial.cu \
    util/defog/transmissionGuidedFiltering.cu \
    util/defog/inverseHazeLinear.cu \
    util/stereo/foggyStereoMatching.cu \
    util/stereo/photoInconsistencyCheck.cu \
    util/stereo/atmosphericLightEstimation.cu \
    util/classes/atmosScatteringModel.cu \
    util/classes/camera.cu \
    util/stereo/wlsOptimization.cu \
    -o ours \
    $(pkg-config --cflags --libs opencv4) \
    -lcudart -lcusolver -lcusparse --use_fast_math

./ours test/testData/left_1.mp4 test/testData/right_1.mp4