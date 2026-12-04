# perciva_demo
Demo software to run Perciva 5D camera connected to a Windows PC

# Requirements

Software tested on PC with Windows 11 and following installation using Visual Studio Community 2026 (Desktop development with C++) :
* Windows 11 SDK
* MSVC v18.x build tools
* C++ CMake tools for Windows

Note that it works also with MSVC v17.x (Visual Studio Community 2022)

Install openCV for windows in `C:` drive and check if *.lib binaries and *.cmake files are available here: `C:/opencv/build/x64/vc16/lib`. Modify the CMakeLists.txt if needed.

**IMPORTANT:** Add the link to openCV in the environment variable PATH: `C:/opencv/build/x64/vc16/bin`

Install Teledyne Spinnaker SDK on the PC. Modify the `CMakeLists.txt` with the correct path if needed.

To build this project and compile it, please use CMake into VSCode for example

# User Guide

The application displays the live fused depth and demosaic image from the Perciva camera in a Dear ImGui window. The left panel shows the latest depth result in centimeters and whether it uses the ROI or whole image. Drag the divider between the controls and image to adjust their widths, or the divider above the log to adjust its height. Warnings and errors written to the terminal are also mirrored into the timestamped log. CMake fetches Dear ImGui during the first configure, so configuring the project requires an internet connection.

The depth ROI is outlined on the image. Click the first corner, move the pointer to preview the rectangle, then click the opposite corner to set it. Both points are included in the ROI. To reposition an existing ROI, click inside it and drag. Right-click the image to remove the ROI and calculate depth over the whole image. The initial ROI size is set by the `roi_size` constant in the code.

`ESC` or `Q`: Quit the application. Closing the preview window also stops acquisition.

## Camera and image controls

`Exposure`: Exposure time in microseconds.

`Analog gain`: Selects a sensor gain.

`Frame rate`: Camera frame rate in frames per second.

`Depth mode`: Selects Sparse or Dense depth. Changing modes stops the video stream, applies the mode, and restarts the stream.

`Gamma`: Camera gamma correction.

`Max depth`: Sets the depth range used by the color map.

`Blend`: Controls the depth overlay contribution; the demosaic image remains at full intensity.

The depth mode selector is initialized from the camera's current `RangeMode`.