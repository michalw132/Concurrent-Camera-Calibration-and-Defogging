Compilation and running steps:
This project follows a similiar structure to the VSSMD original, so the main function is ours.cu
To compile, cd to /util and run ./compile.sh (simple bash script containing compile command with the required files)
Then to run, run ./ours
Intermidiate test results can be found in /test/output/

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



--------------------------------------------
Below are notes for myself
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


The issue with the stereo function wasnt the code itself; rather it was the input used. 
I had used a real video with fog I had found on the internet and then generated a left/right stereo video pair using the below command
ffmpeg -i fog_bush.mp4 -vf "crop=iw-8:ih:8:0" right.mp4

I thought that this would be sufficient for the purposes of this project but no matter how I changed the stereo function the main sliding window issue
would just not go away. I thought, well, if it isnt the processing, then maybe its the input data?
Lo and behold changing the input worked.

I downloaded Virtual KITTI 2 and constructed a left/right video pair using the fog videos they have included
Not only did this improve the output, but it also improved the performance! (likely tied to the video properties)

Commands used to generate left/right video:
14 second length - too long
ffmpeg -framerate 30 -i Scene01/fog/frames/rgb/Camera_0/rgb_%05d.jpg -vf "crop=1242:374:0:0" -c:v libx264 -pix_fmt yuv420p left.mp4
ffmpeg -framerate 30 -i Scene01/fog/frames/rgb/Camera_1/rgb_%05d.jpg -vf "crop=1242:374:0:0" -c:v libx264 -pix_fmt yuv420p right.mp4

Below is 5 second lenght
ffmpeg -framerate 30 -i Scene01/fog/frames/rgb/Camera_0/rgb_%05d.jpg -vf "crop=1242:374:0:0" -t 5 -c:v libx264 -pix_fmt yuv420p left.mp4 
ffmpeg -framerate 30 -i Scene01/fog/frames/rgb/Camera_1/rgb_%05d.jpg -vf "crop=1242:374:0:0" -t 5 -c:v libx264 -pix_fmt yuv420p right.mp4

Old output has been saved locally for analysis in the dissertation.
Note of console output for previous inneficient input:
jetsonnano2gb@jetsonnano2gb-desktop:~/project/csc3002_40373624/util$ ./ours 
He_defogging:
Video properties:
Resolution: 1920x1080
FPS: 30
Total frames: 171
Neighborhood size: 5
Transmission threshold: 0.5
Processed 171 frames in 162 seconds
Outputs saved:
  - Dark channel: ../test/output/output_dark.mp4
  - Eroded: ../test/output/output_eroded.mp4
  - Dehazed: ../test/output/output_dehazed.mp4
  - Transmission: ../test/output/output_transmission.mp4
transmissionToDisparity:
Processed 171 frames in 30 seconds
Disparity video written to: ../test/output/output_disparity.mp4
foggyStereoMatchingVideo:
Processed 0 frames in 345 seconds
Stereo disparity written to: ../test/output/output_stereo_disparity.mp4
photoInconsistencyCheckVideo:
Photo inconsistency video written to: ../test/output/output_photo_inconsistency.mp4
Total run time: 594 seconds

With the new left/right video (both old and new are 5 seconds long + same repo version)
jetsonnano2gb@jetsonnano2gb-desktop:~/project/csc3002_40373624/util$ ./ours 
He_defogging:
Video properties:
Resolution: 1242x374
FPS: 30
Total frames: 150
Neighborhood size: 5
Transmission threshold: 0.5
Processed 150 frames in 42 seconds
Outputs saved:
  - Dark channel: ../test/output/output_dark.mp4
  - Eroded: ../test/output/output_eroded.mp4
  - Dehazed: ../test/output/output_dehazed.mp4
  - Transmission: ../test/output/output_transmission.mp4
transmissionToDisparity:
Processed 150 frames in 5 seconds
Disparity video written to: ../test/output/output_disparity.mp4
foggyStereoMatchingVideo:
Processed 0 frames in 72 seconds
Stereo disparity written to: ../test/output/output_stereo_disparity.mp4
photoInconsistencyCheckVideo:
Photo inconsistency video written to: ../test/output/output_photo_inconsistency.mp4
Total run time: 132 seconds


todos outputs:
remove data_weight 1 and 2 later
can remove depth, depth_bar, dist_bar, distance
output_atmospheic_light is completely black
what to do with output_stereo_weights?
output_transmission is very blurry
trans_bar is essentially white and blurry
trans_refined is corrupted

more todos:
clean up the compilation warnings
get rid of timer from transToDistVideo