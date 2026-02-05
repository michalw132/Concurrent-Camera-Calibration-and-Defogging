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
