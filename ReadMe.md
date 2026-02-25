Compilation and running steps:
This project follows a similiar structure to the VSSMD original, so the main function is ours.cu
The compile, cd to /util and run ./compile.sh (simple bash script containing compile command with the required files)
Then to run, run ./ours
There are currently no parameters required to be entered in the command line level, but that may change in the future

Motivation: initially taken due to placement at JCI i.e. working with cameras and streams + VAML
Mention matlab -> c++ converter and why that was not used in this project

Target: Take the VSSMD project and convert it to work on a video, which takes converting the original MatLab to C++/CUDA on the Jetson Nano.
End goal is to take a given video and remove the fog to a similiar extent as VSSMD while make it as efficient as possible. 
Should be able to process video at 30fps as that is the industry standard.

Describe Jetson Nano setup:
Physical Jetson Nano 2GB present. Init the git repo in it and SSH into it as the CUDA will have to ran on it.
Mention the issues with SSHing into it i.e. the board is EOL and can only operate on older versions of VS Code.
Also mention issue with playing video; have to scp mp4 over to laptop to play them

Development is fairly linear with the main thing being the conversion of our.m, which is the main VSSMD function.
Basically just going through each function one-by-one and converting to CUDA.
Functions are tested by manually running the function by passing in a video and checking the output. 
Once happy with the output, I convert the function to a helper function i.e.
getDarkChannel was tested by passing in a video and checking if the video was converted to grayscale, then it was converted from a 
main function into a helper function

Intermediate results:
each function in He_defogging is tested and an output video is outputted i.e. eroded and transmission map
can mention resource constraints with the board itself i.e. the compiling and running process is rather long at the minute

Talk about CUDA i.e. experience with C++, mention how it uses the board's GPU, why I chose opencv etc etc...

Foggy Stereo Matching: a big part of the project and the main thing that differentiates this fog removal method from others
First is left and right video generation. I could do it as a part of this project, but for the mean time, providing left and right
video versions will suffice. If I have enough time I could implement the stereo video generation, but I don't think the VSSMD folks even 
did this, so this an "above and beyond" sort of step. Shouldn't spend too much time on this since this isn't a primary requirement.
For the mean time, I did this to generate a right version: ffmpeg -i fog_bush.mp4 -vf "crop=iw-8:ih:8:0" right.mp4
This is going to be big point of discussion for the dissertation so I need to make sure that I have a good grasp on this.
It would be very very good to test different left/right inputs, for instance, to demontrate the effectiveness of the stereo approach
I could simiulate mono by making the left and right input identical and then compare the output of that to stereo output
Keep the initial bad version of output_stereo_disparity for the writeup

On a sidenote, having a parameter tuning section in the dissertation would be good. Great opportunity to explain each parameter, what
changing it does and why; deepdive into theory. 

Another sidenote for improving performance: change the container from mpv4 to avi or something like that

Reminder for self, simplify some of the code using opencv functions such as cv::cuda::StereoSGM

Processed 171 frames in 31 seconds
Disparity video written to: ../test/testData/output_disparity.mp4
foggyStereoMatchingVideo:
Processed 10 frames
Processed 20 frames
Processed 30 frames
Processed 40 frames
Processed 50 frames
Processed 60 frames
Processed 70 frames
Processed 80 frames
Processed 90 frames
Processed 100 frames
Processed 110 frames
Processed 120 frames
Processed 130 frames
Processed 140 frames
Processed 150 frames
Processed 160 frames
Processed 170 frames
Total frames processed: 171
Stereo disparity written to: ../test/testData/output_stereo_disparity.mp4
Total run time: 1058 seconds
Just an example of the current performance of the interim stereo disparity version. Will give an opportunity to talk about how I improved the performance in the report
But yeah, the performance for the stereo function still is not great. I've removed alot of cudasynch() calls and fiddled about with the parameters but further investiagtion
may be needed i.e. I may have to switch to adaptive weights with box filter for better performance

^ Improved to
Processed 0 frames in 342 seconds
Stereo disparity written to: ../test/testData/output_stereo_disparity.mp4
Total run time: 538 seconds

This step in the smaller functions section:
    % interpolate invalid disparities as per the KITTI 2015 stereo benchmark
    if ~all(l_u > 0, 'all')
        l_u = interpolate_background(l_u);
    end
Is not implemented at the minute. I'm very worried about performance at the minute and this would make it even worse
I may try to implement this in the future, especially if the final product has significant pepper noise but thats not a worry at the minute


Photoinconsistencycheck:
replaced
        //frameD.convertTo(frameD, CV_32F);
        // crashing here?
        with 
                cv::Mat dispGray;
        if (frameD.channels() == 3)
            cv::cvtColor(frameD, dispGray, cv::COLOR_BGR2GRAY);
        else
            dispGray = frameD;

        dispGray.convertTo(dispGray, CV_32F);
        //

        as it was crashing