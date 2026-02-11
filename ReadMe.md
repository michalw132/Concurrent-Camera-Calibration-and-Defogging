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

On a sidenote, having a parameter tuning section in the dissertation would be good. Great opportunity to explain each parameter, what
changing it does and why; deepdive into theory. 

Another sidenote for improving performance: change the container from mpv4 to avi or something like that