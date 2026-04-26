# Concurrent Stereo Camera Calibration and Defogging
This repository stores the C++/CUDA implementation of the method described in its paper. The main aim is to take a foggy left/right stereo video pair and remove the fog by estimating transmission and scene depth, and using these to reconstruct a clearer version of the scene all on the Nvidia Jetson Nano 2GB.

The method combines monocular defogging with stereo matching to obtain complementary information, which is then refined through optimisation to produce a consistent transmission map. This refined estimate is used to invert the atmospheric scattering model and generate the final defogged output.

This project is based of off "Variational Simultaneous Stereo Matching and Defogging in Low Visibility" by Ding et al. Links to their work can be found below:
https://github.com/tedyiningding/VSSMD?tab=readme-ov-file

https://pdf-files.bmvc2022.org/0394.pdf

## Directory Stucture
├── test

│   ├── jetson_stats

│   ├── output

│   └── testData

└── util

    ├── classes

    ├── defog

    └── stereo

- the base directory contains the compilation script(compile.sh), executable(ours) and main function(ours.cu)
- test/jetson_stats stores the custom logger for the jetson_stats tool and is the output path for the logging output
- test/output stores the output of the program. It already contains a .zip with the output of all the included test data
- test/testData contains the left/right stereo video pairs required as input for the program. These inputs were all sourced from Virtual KITTI 2 using the below command or similiar:
`ffmpeg -framerate 30 -i Scene01/fog/frames/rgb/Camera_0/rgb_%05d.jpg -vf "crop=1242:374:0:0" -t 5 -c:v libx264 -pix_fmt yuv420p left.mp4 `
- util stores all the code
- util/classescontains core data structures and models
- util/defog contains the implementation of the monocular defogging stage
- util/stereo contains all stereo-based processing and refinement steps

## Usage:
The repository already contains an exectuable, but if you wish to compile the program then run ./compile.sh, a simple bash script containing compile command with the required files.

Then to run the exectuble, run ./ours <path_to_left_video.mp4> <path_to_right_video.mp4>
e.g. `./ours test/testData/left_1.mp4 test/testData/right_1.mp4`
The results of the execetuable are saved in /test/output
The repository also contains a .zip in /test/output containing output for all six video-pairs found in /test/testData

Given that the Nvidia Jetson Nano 2GB is EOL and now deprecated, the jetson_stats tool, which was used to capture performance date, does not have the `--log flag`, which captures performance logs. As such, a custom logger was implemented in the form of jtop_logger.py in /test/jetson_stats. To run the script run `python3 jtop_logger.py`. This will simultaneously run the `jtop` command and run the logger. The output is saved to the same directory in the form of a .csv file so the data can be easily used for graphs and analysis, and a text file in human readable format.
