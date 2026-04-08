#!/usr/bin/env bash

nvcc \
    ours.cu \
    defog/He_defogging.cu \
    defog/getDarkChannel.cu \
    defog/estimateAtmosphericLightRF.cu \
    defog/transmissionInitial.cu \
    defog/transmissionGuidedFiltering.cu \
    defog/inverseHazeLinear.cu \
    foggyStereoMatching.cu \
    photoInconsistencyCheck.cu \
    atmosphericLightEstimation.cu \
    classes/atmosScatteringModel.cu \
    classes/camera.cu \
    wlsOptimization.cu \
    -o ours \
    $(pkg-config --cflags --libs opencv4) \
    -lcudart -lcusolver -lcusparse