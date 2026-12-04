cmake_minimum_required(VERSION 3.14)

# Project name and language
project(PercivaGUI LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.89.9
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(imgui)

add_library(imgui_backend STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx11.cpp
)
target_include_directories(imgui_backend PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui_backend PUBLIC d3d11 dxgi)

# List source files to compile the executable
add_executable(${CMAKE_PROJECT_NAME}
    main.cpp
    NodeMapInfo.cpp
    FeatureControl.cpp
    ImGuiPreview.cpp
)

# Path to your OpenCV installation 
set(OpenCV_DIR "C:/opencv/build/x64/vc16/lib") # Adjust this path
set(Spinnaker_DIR "C:/Work/Spinnaker") # Adjust this path


# Include external libraries binary files
find_package(OpenCV REQUIRED)
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE 
    ${OpenCV_LIBS}
    ${Spinnaker_DIR}/lib64/vs2015/Spinnaker_v140.lib
    imgui_backend
)   

# Include external libraries header files
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE 
    ${OpenCV_INCLUDE_DIRS}
    ${Spinnaker_DIR}/include
)