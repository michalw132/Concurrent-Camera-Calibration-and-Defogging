#!/usr/bin/env bash

nvcc \
    ours.cu \
    defog/He_defogging.cu \
    defog/getDarkChannel.cu \
    defog/estimateAtmosphericLightRF.cu \
    defog/transmissionInitial.cu \
    defog/transmissionGuidedFiltering.cu \
    defog/inverseHazeLinear.cu \
    transmissionToDisparity.cu \
    foggyStereoMatching.cu \
    photoInconsistencyCheck.cu \
    atmosphericLightEstimation.cu \
    -o ours \
    $(pkg-config --cflags --libs opencv4) \
    -lcudart