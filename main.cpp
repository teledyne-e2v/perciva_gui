// *****************************************************************************
//
//      Copyright (c) 2026, Teledyne e2v., All rights reserved.
//
//
// TELEDYNE MAKES NO REPRESENTATIONS OR WARRANTIES ABOUT THE SUITABILITY OF THE
// SOFTWARE, EITHER EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE, OR NON-INFRINGEMENT. TELEDYNE SHALL NOT BE LIABLE FOR ANY DAMAGES
// SUFFERED BY LICENSEE AS A RESULT OF USING, MODIFYING OR DISTRIBUTING
// THIS SOFTWARE OR ITS DERIVATIVES.
//
// *****************************************************************************

#include "Spinnaker.h"
#include "SpinGenApi/SpinnakerGenApi.h"
#include <iostream>
#include <sstream>


#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "colormap.hpp"

#include <algorithm>
#include <fstream>
#include <string>
#include <list>
#include <vector>
#include <thread>
#include <atomic>
#include <filesystem>
#include <limits>
#include <cmath>
#include <cstdint>

#include "NodeMapInfo.h"
#include "FeatureControl.h"
#include "ImGuiPreview.h"

// application global parameters:
constexpr int roi_scale = 4; // display scale factor: increase depth image size | adapt demosaic image to have the same size
constexpr int roi_size=30; // size of depth ROI in pixel

using namespace Spinnaker;
using namespace Spinnaker::GenApi;
using namespace Spinnaker::GenICam;
using namespace cv;
using namespace std;

// JET color map with a black at the very end to represent invalid values
static const cv::Mat COLORMAP = cv::Mat(256, 1, CV_8UC3, (void*)&JET_MAP_8U);

bool WriteRawImage(const std::string& filePath, const void* data, size_t dataSize);
std::vector<std::string> GetInput(const std::string& strText);


enum class PointOfCloudFormat : uint8_t {
    Ascii = 0,
    Binary = 1
};

template <typename PixelType>
std::vector<double> GenerateHorizontalProfile(
    const cv::Mat& image,
    const cv::Mat& validMask)
{
    std::vector<double> profile(
        image.cols,
        std::numeric_limits<double>::quiet_NaN());
    for (int x = 0; x < image.cols; ++x)
    {
        double sum = 0.0;
        size_t count = 0;
        for (int y = 0; y < image.rows; ++y)
        {
            if (!validMask.empty() && validMask.ptr<std::uint8_t>(y)[x] == 0)
            {
                continue;
            }

            const double value = image.ptr<PixelType>(y)[x];
            if (std::isfinite(value))
            {
                sum += value;
                ++count;
            }
        }
        if (count > 0)
        {
            profile[x] = sum / count;
        }
    }
    return profile;
}

template <typename PixelType>
std::vector<double> GenerateVerticalProfile(
    const cv::Mat& image,
    const cv::Mat& validMask)
{
    std::vector<double> profile(
        image.rows,
        std::numeric_limits<double>::quiet_NaN());
    for (int y = 0; y < image.rows; ++y)
    {
        double sum = 0.0;
        size_t count = 0;
        const PixelType* imageRow = image.ptr<PixelType>(y);
        const std::uint8_t* maskRow = validMask.empty()
            ? nullptr
            : validMask.ptr<std::uint8_t>(y);
        for (int x = 0; x < image.cols; ++x)
        {
            if (maskRow != nullptr && maskRow[x] == 0)
            {
                continue;
            }

            const double value = imageRow[x];
            if (std::isfinite(value))
            {
                sum += value;
                ++count;
            }
        }
        if (count > 0)
        {
            profile[y] = sum / count;
        }
    }
    return profile;
}

template <typename PixelType>
std::vector<std::uint64_t> GenerateHistogram(
    const cv::Mat& image,
    const cv::Mat& validMask,
    int binCount,
    double minValue,
    double maxValue)
{
    if (image.empty() || binCount <= 0 || maxValue <= minValue)
    {
        return {};
    }

    std::vector<std::uint64_t> histogram(
        static_cast<size_t>(binCount),
        0);
    const double binScale = binCount / (maxValue - minValue);
    for (int y = 0; y < image.rows; ++y)
    {
        const PixelType* imageRow = image.ptr<PixelType>(y);
        const std::uint8_t* maskRow = validMask.empty()
            ? nullptr
            : validMask.ptr<std::uint8_t>(y);
        for (int x = 0; x < image.cols; ++x)
        {
            if (maskRow != nullptr && maskRow[x] == 0)
            {
                continue;
            }

            const double value = imageRow[x];
            if (!std::isfinite(value) || value < minValue || value >= maxValue)
            {
                continue;
            }

            const int bin = std::clamp(
                static_cast<int>((value - minValue) * binScale),
                0,
                binCount - 1);
            ++histogram[static_cast<size_t>(bin)];
        }
    }
    return histogram;
}

template <typename PixelType>
ImGuiPlotData GeneratePlotData(
    const cv::Mat& image,
    const cv::Mat& validMask,
    int histogramBinCount,
    double histogramMin,
    double histogramMax)
{
    ImGuiPlotData data;
    if (image.empty())
    {
        return data;
    }

    data.horizontalProfile =
        GenerateHorizontalProfile<PixelType>(image, validMask);
    data.verticalProfile =
        GenerateVerticalProfile<PixelType>(image, validMask);
    data.histogram = GenerateHistogram<PixelType>(
        image,
        validMask,
        histogramBinCount,
        histogramMin,
        histogramMax);
    data.histogramMin = histogramMin;
    data.histogramMax = histogramMax;
    return data;
}

// TODO: validate this function
template <typename T>
void WritePointCloudPLY(const std::string& filename, const T* data, size_t dataSize, float fInvalidValue, PointOfCloudFormat ePointOfCloudFormat) {
    std::ofstream fstream(filename,
        (ePointOfCloudFormat == PointOfCloudFormat::Binary) ? std::ios::binary : std::ios::trunc);
    if (!fstream.is_open())
    {
        std::cout << "Error: Could not open file " << filename << " for writing" << std::endl;
        return;
    }

    if (dataSize % (3 * sizeof(T))) {
        std::cout << "Error: Invalid DataSize" << std::endl;
        return;
    }

    const int fractionalBits = 4;
    const double fixedPointScale = static_cast<double>(1 << fractionalBits); // 2^4 = 16

    // Count valid vertices (z != fInvalidValue)
    size_t validCount = 0;

    if (sizeof(T) == sizeof(int16_t)) {
        const int16_t* ps16Data = (const int16_t*)data;
        for (size_t i = 0; i < dataSize / (3 * sizeof(T)); i++) {
            float z = static_cast<float>(ps16Data[2]) / static_cast<float>(fixedPointScale);
            if (z != fInvalidValue) {
                validCount++;
            }

            ps16Data += 3;
        }
    }
    else if (sizeof(T) == sizeof(float)) {
        const float* pf32Data = (const float*)data;
        for (size_t i = 0; i < dataSize / (3 * sizeof(T)); i++) {
            if (pf32Data[2] != fInvalidValue) {
                validCount++;
            }

            pf32Data += 3;
        }
    }
    else {
        std::cout << "Error: Unsupported type" << std::endl;
        return;
    }

    // Header
    fstream << "ply\n";

    if (ePointOfCloudFormat == PointOfCloudFormat::Binary) {
        fstream << "format binary_little_endian 1.0\n";
    }
    else {
        fstream << "format ascii 1.0\n";
    }
    fstream << "comment PLY file\n";
    fstream << "element vertex " << validCount << "\n";
    fstream << "property float x\n";
    fstream << "property float y\n";
    fstream << "property float z\n";
    fstream << "end_header\n";

    // Write vertex data
    if (sizeof(T) == sizeof(int16_t)) {
        const int16_t* ps16Data = (const int16_t*)data;
        for (size_t i = 0; i < dataSize / (3 * sizeof(T)); i++) {

            // Convert from Q12.4 fixed-point back to float
            float x = static_cast<float>(ps16Data[0]) / static_cast<float>(fixedPointScale);
            float y = static_cast<float>(ps16Data[1]) / static_cast<float>(fixedPointScale);
            float z = static_cast<float>(ps16Data[2]) / static_cast<float>(fixedPointScale);

            if (z != fInvalidValue) {
                if (ePointOfCloudFormat == PointOfCloudFormat::Binary) {
                    fstream.write(reinterpret_cast<const char*>(&x), sizeof(float));
                    fstream.write(reinterpret_cast<const char*>(&y), sizeof(float));
                    fstream.write(reinterpret_cast<const char*>(&z), sizeof(float));
                }
                else {
                    fstream << x << " " << y << " " << z << std::endl;
                }
            }

            ps16Data += 3;
        }
    }
    else if (sizeof(T) == sizeof(float)) {
        const float* pf32Data = (const float*)data;
        for (size_t i = 0; i < dataSize / (3 * sizeof(T)); i++) {

            if (pf32Data[2] != fInvalidValue) {
                if (ePointOfCloudFormat == PointOfCloudFormat::Binary) {
                    fstream.write(reinterpret_cast<const char*>(&pf32Data[0]), sizeof(float) * 3);
                }
                else {
                    fstream << pf32Data[0] << " " << pf32Data[1] << " " << pf32Data[2] << std::endl;
                }
            }

            pf32Data += 3;
        }
    }

    fstream.close();
    std::cout << "Saved: " << filename << " (" << validCount << " points)" << std::endl;
}


// Use the following enum to select the stream mode
enum StreamMode
{
    STREAM_MODE_TELEDYNE_GIGE_VISION, // Teledyne Gige Vision is the default stream mode for spinview which is supported
    // on Windows
    STREAM_MODE_PGRLWF,               // Light Weight Filter driver is our legacy driver which is supported on Windows
    STREAM_MODE_SOCKET, // Socket is supported for MacOS and Linux, and uses native OS network sockets instead of a
    // filter driver
};

#if defined(WIN32) || defined(WIN64)
const StreamMode chosenStreamMode = STREAM_MODE_TELEDYNE_GIGE_VISION;
#else
const StreamMode chosenStreamMode = STREAM_MODE_SOCKET;
#endif

// Disables or enables heartbeat on GEV cameras so debugging does not incur timeout errors
int ConfigureGVCPHeartbeat(CameraPtr pCam, bool enableHeartbeat)
{
    //
    // Write to boolean node controlling the camera's heartbeat
    //
    // *** NOTES ***
    // This applies only to GEV cameras.
    //
    // GEV cameras have a heartbeat built in, but when debugging applications the
    // camera may time out due to its heartbeat. Disabling the heartbeat prevents
    // this timeout from occurring, enabling us to continue with any necessary
    // debugging.
    //
    // *** LATER ***
    // Make sure that the heartbeat is reset upon completion of the debugging.
    // If the application is terminated unexpectedly, the camera may not locked
    // to Spinnaker indefinitely due to the the timeout being disabled.  When that
    // happens, a camera power cycle will reset the heartbeat to its default setting.

    // Retrieve TL device nodemap
    INodeMap& nodeMapTLDevice = pCam->GetTLDeviceNodeMap();

    // Retrieve GenICam nodemap
    INodeMap& nodeMap = pCam->GetNodeMap();

    CEnumerationPtr ptrDeviceType = nodeMapTLDevice.GetNode("DeviceType");
    if (!IsReadable(ptrDeviceType))
    {
        return -1;
    }

    if (ptrDeviceType->GetIntValue() != DeviceType_GigEVision)
    {
        return 0;
    }

    if (enableHeartbeat)
    {
        std::cout << std::endl << "Resetting heartbeat..." << std::endl << std::endl;
    }
    else
    {
        std::cout << std::endl << "Disabling heartbeat..." << std::endl << std::endl;
    }

    CBooleanPtr ptrDeviceHeartbeat = nodeMap.GetNode("GevGVCPHeartbeatDisable");
    if (!IsWritable(ptrDeviceHeartbeat))
    {
        std::cout << "Unable to configure heartbeat. Continuing with execution as this may be non-fatal..." << std::endl << std::endl;
    }
    else
    {
        ptrDeviceHeartbeat->SetValue(!enableHeartbeat);

        if (!enableHeartbeat)
        {
            std::cout << "WARNING: Heartbeat has been disabled for the rest of this example run." << std::endl;
            std::cout << "         Heartbeat will be reset upon the completion of this run.  If the " << std::endl;
            std::cout << "         example is aborted unexpectedly before the heartbeat is reset, the" << std::endl;
            std::cout << "         camera may need to be power cycled to reset the heartbeat." << std::endl << std::endl;
        }
        else
        {
            std::cout << "Heartbeat has been reset." << std::endl;
        }
    }

    return 0;
}

int ResetGVCPHeartbeat(CameraPtr pCam)
{
    return ConfigureGVCPHeartbeat(pCam, true);
}

int DisableGVCPHeartbeat(CameraPtr pCam)
{
    return ConfigureGVCPHeartbeat(pCam, false);
}

// This function demonstrates how we can change stream modes.
int SetStreamMode(CameraPtr pCam)
{
    int result = 0;

    // Retrieve Stream nodemap
    const INodeMap& sNodeMap = pCam->GetTLStreamNodeMap();

    // The node "StreamMode" is only available for GEV cameras.
    // Skip setting stream mode if the node is inaccessible.
    const CEnumerationPtr ptrStreamMode = sNodeMap.GetNode("StreamMode");
    if (!IsReadable(ptrStreamMode) || !IsWritable(ptrStreamMode))
    {
        return 0;
    }

    gcstring streamMode;
    switch (chosenStreamMode)
    {
    case STREAM_MODE_PGRLWF:
        streamMode = "LWF";
        break;
    case STREAM_MODE_SOCKET:
        streamMode = "Socket";
        break;
    case STREAM_MODE_TELEDYNE_GIGE_VISION:
    default:
        streamMode = "TeledyneGigeVision";
    }

    // Retrieve the desired entry node from the enumeration node
    const CEnumEntryPtr ptrStreamModeCustom = ptrStreamMode->GetEntryByName(streamMode);
    if (!IsReadable(ptrStreamModeCustom))
    {
        // Failed to get custom node
        std::cout << "Stream mode " + streamMode + " not available.  Aborting..." << std::endl;
        return -1;
    }
    // Retrieve the integer value from the entry node
    const int64_t streamModeCustom = ptrStreamModeCustom->GetValue();

    // Set integer as new value for enumeration node
    ptrStreamMode->SetIntValue(streamModeCustom);

    // Print out the current stream mode
    std::cout << std::endl << "Stream Mode set to " + ptrStreamMode->GetCurrentEntry()->GetSymbolic() << "..." << std::endl;

    return 0;
}

std::vector<std::string> AnalgGain = { "x1", "x1___2", "x1___5", "x1___7", "x2", "x2___4", "x3", "x4", "x4___8", "x6", "x6___9", "x8", "x9___6", "x12", "x16" };



// ROI selection management
cv::Rect roi(480/2-roi_size/2, 270/2-roi_size/2, roi_size, roi_size);
bool roiEnabled = true;
bool roiSelectionActive = false;
cv::Scalar roi_color = cv::Scalar(0, 255, 0);  //green

int AcquireImages(CameraPtr pCam, INodeMap& nodeMap, INodeMap& nodeMapTLDevice, std::atomic<bool>& bGrab, std::atomic<bool>& bQuit, const std::string& strSaveFolder, std::atomic<float>& depth) {
    int result = 0;
    //cout << endl << endl << "*** IMAGE ACQUISITION ***" << endl << endl;

    // init parameters
    int exposure_value;
    int again_value;
    int fps_value;
    int robotSeq_value = 0;
    int measMode_value = 0;
    int backDist_value = 1000;
    int depth_th_value = 0;  // threshold for object detection
    int maxDepth_value = 2550;
    int alpha_value = 50;
    float maxDepth, depth_th; 
    float alpha=0.5;
    float gamma;
    double depthMean = std::numeric_limits<double>::quiet_NaN();
    double depthStdDev = std::numeric_limits<double>::quiet_NaN();
    double depthMin = std::numeric_limits<double>::quiet_NaN();
    double depthMax = std::numeric_limits<double>::quiet_NaN();
    double imageMean = std::numeric_limits<double>::quiet_NaN();
    double imageStdDev = std::numeric_limits<double>::quiet_NaN();
    double imageMin = std::numeric_limits<double>::quiet_NaN();
    double imageMax = std::numeric_limits<double>::quiet_NaN();
    ImGuiPlotData imagePlots;
    ImGuiPlotData depthPlots;
    bool denseDepthMode = false;
    ImGuiPreview preview;
    bool previewInitialized = false;
    bool acquisitionActive = false;
    bool cameraControlsChanged = true;
    bool imageParametersChanged = true;
    bool acquisitionFreeze = false;
    cv::Mat matImage;
    cv::Mat matDepth;
    cv::Mat colorImage;
    cv::Mat colorDepth;
    cv::Mat validDepthMask;
    cv::Mat draw;
    std::string featureValue;

    // Read camera parameters
    ReadFeatureValue(pCam, "ExposureTime", featureValue);
    exposure_value = std::stoi(featureValue);
    ReadFeatureValue(pCam, "AnalogGain", featureValue);
    for(int i=0; i<AnalgGain.size(); i++)
    {
        if(featureValue == AnalgGain[i])
        {
            again_value = i;
            break;
        }
    }
    ReadFeatureValue(pCam, "AcquisitionFrameRate", featureValue);
    fps_value = std::stoi(featureValue);
    ReadFeatureValue(pCam, "Gamma", featureValue);
    gamma = std::stof(featureValue);
    if (!ReadFeatureValue(pCam, "RangeMode", featureValue))
    {
        bGrab = false;
        return -1;
    }
    if (featureValue == "DenseDepth")
    {
        denseDepthMode = true;
    }
    else if (featureValue != "SparseDepth")
    {
        std::cerr << "Unsupported RangeMode value: " << featureValue << std::endl;
        bGrab = false;
        return -1;
    }

    const auto renderPreview = [&]() {
        return preview.Render(
            draw,
            depth.load(),
            depthMean,
            depthStdDev,
            depthMin,
            depthMax,
            imageMean,
            imageStdDev,
            imageMin,
            imageMax,
            imagePlots,
            depthPlots,
            maxDepth_value,
            exposure_value,
            again_value,
            fps_value,
            alpha_value,
            gamma,
            denseDepthMode,
            acquisitionFreeze,
            AnalgGain,
            roi,
            roiEnabled,
            roiSelectionActive,
            roi_color,
            roi_scale);
    };

    try {
        // Retrieve enumeration node from nodemap
        CEnumerationPtr ptrAcquisitionMode = nodeMap.GetNode("AcquisitionMode");
        if (!IsReadable(ptrAcquisitionMode) || !IsWritable(ptrAcquisitionMode)) {
            //cout << "Unable to set acquisition mode to continuous (enum retrieval). Aborting..." << endl << endl;
            bGrab = false;
            return -1;
        }

        // Retrieve entry node from enumeration node
        CEnumEntryPtr ptrAcquisitionModeContinuous = ptrAcquisitionMode->GetEntryByName("Continuous");
        if (!IsReadable(ptrAcquisitionModeContinuous))
        {
            //cout << "Unable to get or set acquisition mode to continuous (entry retrieval). Aborting..." << endl
            //    << endl;
            bGrab = false;
            return -1;
        }

        // Retrieve integer value from entry node
        const int64_t acquisitionModeContinuous = ptrAcquisitionModeContinuous->GetValue();

        // Set integer value from entry node as new value of enumeration node
        ptrAcquisitionMode->SetIntValue(acquisitionModeContinuous);

        //cout << "Acquisition mode set to continuous..." << endl;

        //config before streaming
        WriteFeatureValue(pCam, "FrameRate", std::to_string(15));

        // Begin acquiring images
        pCam->BeginAcquisition();
        acquisitionActive = true;

        //cout << "Acquiring images..." << endl;

        uint64_t timeoutInMilliSecs = 2000;

        const float fPointOfCloudInvalidValue = -1.0f; 

        if (!preview.Initialize())
        {
            bGrab = false;
            result = -1;
        }
        else
        {
            previewInitialized = true;
        }

        // Acquire images until the user instructs us to stop.
        while (bGrab) {

            // Adjust camera parameter
            if(cameraControlsChanged)
            {
                WriteFeatureValue(pCam, "ExposureTime", std::to_string(exposure_value));
                WriteFeatureValue(pCam, "AnalogGain", AnalgGain[again_value]);
                // confidence_th=confidence_value/100000.0;
                // WriteFeatureValue(pCam, "DisparityH_ConfidenceThreshold", std::to_string(confidence_th));
                // WriteFeatureValue(pCam, "DisparityV_ConfidenceThreshold", std::to_string(confidence_th));
                WriteFeatureValue(pCam, "AcquisitionFrameRate", std::to_string(fps_value));
                WriteFeatureValue(pCam, "Gamma", std::to_string(gamma));
                cameraControlsChanged = false;
            }
            // If a parameter changes, update the corresponding variables
            if(imageParametersChanged)
            {
                depth_th = depth_th_value / 10.0;
                maxDepth = maxDepth_value / 10.0;
                alpha = alpha_value / 100.0;
                imageParametersChanged = false;
            }

            try {
                ImageList imageList;
                
                //image acquisition
                if(!acquisitionFreeze)
                    imageList = pCam->GetNextImageSync(timeoutInMilliSecs);

                size_t unValue;
                PixelFormatEnums ePixelFormat;

                for (size_t unIndex = 0; unIndex < imageList.GetSize(); unIndex++) {
                    ImagePtr img = imageList.GetByIndex(unIndex);

                    if (img->IsIncomplete()) {
                        // Retrieve and print the image status description
                        std::cout << "Image incomplete: " << Image::GetImageStatusDescription(img->GetImageStatus()) << "..." << std::endl;
                    }
                    else {
                        size_t unWidth = img->GetWidth();
                        size_t unHeight = img->GetHeight();
                        size_t unSize = img->GetImageSize();

                        switch (img->GetPixelFormat()) {
                            case PixelFormat_Mono8: {

                                // std::cout << "u32Component="  << u32Component << " u32Part="  << u32Part << " PixelType=PvPixelMono8" << std::endl;
                                if (!strSaveFolder.empty())
                                    WriteRawImage(strSaveFolder + "2DImage.raw", img->GetData(), unSize);

                                cv::Mat mat((int)unHeight, (int)unWidth, CV_8UC1, img->GetData()); 
                                matImage = mat.clone();
                                
                                break;
                            }
                            case PixelFormat_Coord3D_C32f: { // this mode by default for depth image
                                if (!strSaveFolder.empty())
                                    WriteRawImage(strSaveFolder + "3dDepth32f.raw", img->GetData(), unSize);

                                cv::Mat mat((int)unHeight, (int)unWidth, CV_32FC1, img->GetData());
                                matDepth = mat.clone();

                                break;
                            }
                            case PixelFormat_Coord3D_ABC16: {
                                if (!strSaveFolder.empty()) {
                                    WriteRawImage(strSaveFolder + "PointOfCloud16bit.raw", img->GetData(), unSize);

                                    WritePointCloudPLY<int16_t>(strSaveFolder + "PointOfCloud16bit.ply",
                                        reinterpret_cast<const int16_t*>(img->GetData()),
                                        unSize,
                                        fPointOfCloudInvalidValue,
                                        PointOfCloudFormat::Ascii);
                                }

                                break;
                            }
                            case PixelFormat_Coord3D_ABC32f: {
                                if (!strSaveFolder.empty()) {
                                    WriteRawImage(strSaveFolder + "PointOfCloud32bit.raw", img->GetData(), unSize);

                                    WritePointCloudPLY<float>(strSaveFolder + "PointOfCloud32bit.ply",
                                        reinterpret_cast<const float*>(img->GetData()),
                                        unSize,
                                        fPointOfCloudInvalidValue,
                                        PointOfCloudFormat::Ascii);
                                }

                                break;
                            }
                            default:
                                // Unknown format;
                                break;
                        } 
                    }
                    // Release image
                        img->Release();
                }

                // distance calculation into ROI
                cv::Mat depth_cropped = roiEnabled ? matDepth(roi) : matDepth;
                imagePlots = ImGuiPlotData();
                depthPlots = ImGuiPlotData();
                const cv::Mat depthMask = depth_cropped < maxDepth;
                if (cv::countNonZero(depthMask) > 0)
                {
                    cv::Scalar mean;
                    cv::Scalar stdDev;
                    cv::meanStdDev(depth_cropped, mean, stdDev, depthMask);
                    depthMean = mean[0];
                    depthStdDev = stdDev[0];
                    cv::minMaxLoc(
                        depth_cropped,
                        &depthMin,
                        &depthMax,
                        nullptr,
                        nullptr,
                        depthMask);
                }
                else
                {
                    depthMean = std::numeric_limits<double>::quiet_NaN();
                    depthStdDev = std::numeric_limits<double>::quiet_NaN();
                    depthMin = std::numeric_limits<double>::quiet_NaN();
                    depthMax = std::numeric_limits<double>::quiet_NaN();
                }

                cv::Mat imageForStatistics;
                if (!matImage.empty())
                {
                    imageMean = std::numeric_limits<double>::quiet_NaN();
                    imageStdDev = std::numeric_limits<double>::quiet_NaN();
                    imageMin = std::numeric_limits<double>::quiet_NaN();
                    imageMax = std::numeric_limits<double>::quiet_NaN();

                    const cv::Rect imageBounds(0, 0, matImage.cols, matImage.rows);
                    cv::Rect imageRegion = imageBounds;
                    if (roiEnabled)
                    {
                        imageRegion = cv::Rect();
                        if (!matDepth.empty())
                        {
                            const cv::Rect depthBounds(0, 0, matDepth.cols, matDepth.rows);
                            const cv::Rect depthRegion = roi & depthBounds;
                            if (!depthRegion.empty())
                            {
                                const double scaleX =
                                    static_cast<double>(matImage.cols) / matDepth.cols;
                                const double scaleY =
                                    static_cast<double>(matImage.rows) / matDepth.rows;
                                const int left = static_cast<int>(
                                    std::floor(depthRegion.x * scaleX));
                                const int top = static_cast<int>(
                                    std::floor(depthRegion.y * scaleY));
                                const int right = static_cast<int>(
                                    std::ceil((depthRegion.x + depthRegion.width) * scaleX));
                                const int bottom = static_cast<int>(
                                    std::ceil((depthRegion.y + depthRegion.height) * scaleY));
                                imageRegion = cv::Rect(
                                    left,
                                    top,
                                    right - left,
                                    bottom - top) & imageBounds;
                            }
                        }
                    }
                    if (!imageRegion.empty())
                    {
                        imageForStatistics = matImage(imageRegion);
                        cv::Scalar mean;
                        cv::Scalar stdDev;
                        cv::meanStdDev(imageForStatistics, mean, stdDev);
                        imageMean = mean[0];
                        imageStdDev = stdDev[0];
                        cv::minMaxLoc(imageForStatistics, &imageMin, &imageMax);
                        imagePlots = GeneratePlotData<std::uint8_t>(
                            imageForStatistics,
                            cv::Mat(),
                            256,
                            0.0,
                            256.0);
                    }
                }

                if (!depth_cropped.empty())
                {
                    const cv::Mat validDepthSamples =
                        (depth_cropped > 0.0f) & (depth_cropped < maxDepth);
                    depthPlots = GeneratePlotData<float>(
                        depth_cropped,
                        validDepthSamples,
                        64,
                        0.0,
                        maxDepth);
                }

                if(measMode_value == 1) {
                    depth = static_cast<float>((backDist_value / 10.0) - depthMean);
                }
                else {
                    depth = static_cast<float>(depthMean);
                } 
                
                // Make color image for display
                cv::cvtColor(matImage, colorImage, cv::COLOR_GRAY2BGR);

                // Make color depth image for display
                cv::Mat rescaledGray;
                // rescaled [0:250] cm to [0:255] for color map
                matDepth.convertTo(rescaledGray, CV_8UC1, 255.f / maxDepth);
                cv::applyColorMap(rescaledGray, colorDepth, COLORMAP);
                cv::cvtColor(colorDepth, colorDepth, cv::COLOR_RGB2BGR);

                // define ROI rectangle color
                if(roiEnabled && !roiSelectionActive)
                {
                    
                    if(measMode_value == 0) 
                    {
                        if((depth > 0) && (depth < depth_th)) roi_color = cv::Scalar(0, 165, 255); // object detected: orange
                        else roi_color = cv::Scalar(0, 255, 0); // default: green
                    }
                    else
                    {
                        if((depth > 0) && (depth > depth_th)) roi_color = cv::Scalar(0, 165, 255); // object detected: orange
                        else roi_color = cv::Scalar(0, 255, 0); // default: green
                    }
                }

                // Rescale images for display
                cv::resize(colorImage, colorImage, cv::Size(colorImage.size().width * roi_scale/ 4, colorImage.size().height * roi_scale/ 4));
                cv::resize(colorDepth, colorDepth, cv::Size(colorDepth.size().width * roi_scale, colorDepth.size().height * roi_scale));
                if(alpha == 0.0)
                {
                    draw = colorDepth.clone();
                }
                else if(alpha == 1.0)
                {
                    draw = colorImage.clone();
                }
                else
                {
                    // Create a mask for valid depth values (depth > 0)
                    validDepthMask = matDepth > 0.0f;

                    // Resize validDepthMask to match the size of colorDepth
                    if (!validDepthMask.empty())
                    {
                        cv::resize(validDepthMask, validDepthMask, colorDepth.size(), 0, 0, cv::INTER_NEAREST);
                    }

                    // Blend the two images based on alpha value
                    draw = cv::Mat::zeros(colorImage.size(), colorImage.type());
                    if (colorImage.size() == colorDepth.size()) {
                        cv::Mat blended;
                        cv::addWeighted(colorImage, 1.0, colorDepth, 1 - alpha, 0, blended);
                        if (validDepthMask.size() == colorDepth.size())
                        {
                            draw = colorImage.clone();
                            blended.copyTo(draw, validDepthMask);
                        }
                        else
                        {
                            draw = blended;
                        }
                    }
                    else {
                        draw = colorImage.clone();
                    }
                }

                const ImGuiPreviewResult previewResult = renderPreview();
                cameraControlsChanged = previewResult.cameraControlsChanged;
                imageParametersChanged = previewResult.imageParametersChanged;
                if (previewResult.depthModeChanged)
                {
                    const bool previousDenseDepthMode = !denseDepthMode;
                    pCam->EndAcquisition();
                    acquisitionActive = false;

                    if (!WriteFeatureValue(
                        pCam,
                        "RangeMode",
                        denseDepthMode ? "DenseDepth" : "SparseDepth"))
                    {
                        std::cerr << "Unable to apply the selected depth mode." << std::endl;
                        denseDepthMode = previousDenseDepthMode;
                        result = -1;
                        bGrab = false;
                    }
                    else
                    {
                        colorImage.release();
                        colorDepth.release();
                        validDepthMask.release();
                        draw.release();
                        pCam->BeginAcquisition();
                        acquisitionActive = true;
                        std::cout << "Depth mode applied: "
                                  << (denseDepthMode ? "Dense" : "Sparse") << std::endl;
                    }
                }
                if (!previewResult.open)
                {
                    std::cout << "Live preview stop" << std::endl;
                    bGrab = false;
                    bQuit = true;
                }  

            }
            catch (Spinnaker::Exception& e)
            {
                std::cout << "Spinnaker exception1 AcquireImages: " << e.what() << std::endl;
                result = -1;
                bGrab = false;
            }
        }
        if (acquisitionActive)
        {
            pCam->EndAcquisition();
            acquisitionActive = false;
        }
    }
    catch (Spinnaker::Exception& e) {
        std::cout << "Spinnaker exception2 AcquireImages: " << e.what() << std::endl;
        result = -1;
        bGrab = false;
    }

    if (result != 0 && previewInitialized)
    {
        while (renderPreview().open)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        }
    }

    return result;
}

// This function prints the device information of the camera from the transport
// layer; please see NodeMapInfo example for more in-depth comments on printing
// device information from the nodemap.
int PrintDeviceInfo(INodeMap& nodeMap) {
    int result = 0;
    std::cout << std::endl << "*** DEVICE INFORMATION ***" << std::endl << std::endl;

    try {
        FeatureList_t features;
        CCategoryPtr category = nodeMap.GetNode("DeviceInformation");
        if (IsReadable(category)) {
            category->GetFeatures(features);

            FeatureList_t::const_iterator it;
            for (it = features.begin(); it != features.end(); ++it) {
                try {
                    CNodePtr pfeatureNode = *it;
                    std::cout << pfeatureNode->GetName() << " : ";
                    CValuePtr pValue = (CValuePtr)pfeatureNode;
                    std::cout << (IsReadable(pValue) ? pValue->ToString() : "Node not readable");
                    std::cout << std::endl;
                }
                catch (Spinnaker::Exception) {
                    std::cout << "Node not readable" << std::endl;
                }
            }
        }
        else {
            std::cout << "Device control information not readable." << std::endl;
        }
    }
    catch (Spinnaker::Exception& e) {
        std::cout << "Error: " << e.what() << std::endl;
        result = -1;
    }

    return result;
}

// This function acts as the body of the example; please see NodeMapInfo example
// for more in-depth comments on setting up cameras.
int RunSingleCamera(CameraPtr pCam, const std::string& strSaveFolder)
{
    int result;

    try
    {
        // Retrieve TL device nodemap and print device information
        INodeMap& nodeMapTLDevice = pCam->GetTLDeviceNodeMap();

        result = PrintDeviceInfo(nodeMapTLDevice);
        if (result != 0)
            return result;

        // Initialize camera
        pCam->Init();

        // Retrieve GenICam nodemap
        INodeMap& nodeMap = pCam->GetNodeMap();

        // Configure heartbeat for GEV camera
#ifdef _DEBUG
        result = DisableGVCPHeartbeat(pCam);
#else
        result = ResetGVCPHeartbeat(pCam);
#endif

        if (result != 0)
            return result;

        // Set stream mode
        result = SetStreamMode(pCam);
        if (result != 0)
            return result;

        std::atomic<bool> bGrab = false;
        std::atomic<bool> bQuit = false;
        std::atomic<float> depth = 0;

        // Start video stream
        bGrab = true;


        while ((!bQuit) && (result == 0)) {
            if (bGrab) {
                // Acquire images
                result = AcquireImages(pCam, nodeMap, nodeMapTLDevice, std::ref(bGrab), std::ref(bQuit), strSaveFolder, std::ref(depth));
                if (result != 0) {
                    std::cout << "Error AcquireImages" << std::endl;
                }
            }
            else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            }
        }

#ifdef _DEBUG
        // Reset heartbeat for GEV camera
        result = result | ResetGVCPHeartbeat(pCam);
#endif

        // Deinitialize camera
        pCam->DeInit();
    }
    catch (Spinnaker::Exception& e) {
        std::cout << "Error: " << e.what() << std::endl;
        result = -1;
    }

    return result;
}

// Main entry point: camera detection
// starts video stream and video loop: RunSingleCamera
// graphic operation and image processing in: AcquireImages
int main(int argc, char** argv) {
    ImGuiPreview::StartConsoleErrorCapture();

    std::string strSaveFolder;
    if (argc >= 2) {
        strSaveFolder = std::string(argv[1]);

        namespace fs = std::filesystem;
        if (fs::exists(strSaveFolder) && fs::is_directory(strSaveFolder)) {
            if (!strSaveFolder.empty() &&
                (strSaveFolder.back() != '/') &&
                (strSaveFolder.back() != '\\')) {
                strSaveFolder += "/";
            }
        }
        else {
            strSaveFolder.clear();
        }
    }

    // Print application build information
    std::cout << "Application build date: " << __DATE__ << " " << __TIME__ << std::endl << std::endl;

    // Retrieve singleton reference to system object
    SystemPtr system = System::GetInstance();

    // Print out current library version
    const LibraryVersion spinnakerLibraryVersion = system->GetLibraryVersion();
    std::cout << "Spinnaker library version: " << spinnakerLibraryVersion.major << "." << spinnakerLibraryVersion.minor
        << "." << spinnakerLibraryVersion.type << "." << spinnakerLibraryVersion.build << std::endl
        << std::endl;

    // Retrieve list of cameras from the system
    CameraList camList = system->GetCameras();

    const unsigned int numCameras = camList.GetSize();

    std::cout << "Number of cameras detected: " << numCameras << std::endl << std::endl;

    // Finish if there are no cameras
    if (numCameras == 0)
    {
        // Clear camera list before releasing system
        camList.Clear();

        // Release system
        system->ReleaseInstance();

        std::cout << "No cameras detected!" << std::endl;
        std::cout << "Done! Press Enter to exit..." << std::endl;
        // std::getchar();

        return -1;
    }

    // Create shared pointer to camera
    CameraPtr pCam = nullptr;

   

   // Select camera
   pCam = camList.GetByIndex(0);

   std::cout << std::endl << "Running example for camera" << std::endl;

   // Run example
   int result = 0;
   result = RunSingleCamera(pCam, strSaveFolder);

   std::cout << "Camera example complete result=" << result << std::endl << std::endl;

    // Release reference to the camera
    pCam = nullptr;

    // Clear camera list before releasing system
    camList.Clear();

    // Release system
    system->ReleaseInstance();

    std::cout << std::endl << "Done! Press Enter to exit..." << std::endl;
    // std::getchar();

    return result;
}

bool WriteRawImage(const std::string& filePath, const void* data, size_t dataSize) {
    if (!data) {
        std::cerr << "Error null data pointer." << std::endl;
        return false;
    }

    // Open file in binary mode
    std::ofstream outFile(filePath, std::ios::binary);
    if (!outFile) {
        std::cerr << "Error: opening file:" << filePath << std::endl;
        return false;
    }

    // Write raw data
    outFile.write(reinterpret_cast<const char*>(data), dataSize);

    outFile.close();
    return true;
}

std::vector<std::string> GetInput(const std::string &strText) {
    std::vector<std::string> VectResult;
    std::cout << strText;
    std::string strInput;
    std::getline(std::cin, strInput);

    std::istringstream iss(strInput);
    std::string strCmd;

    while (iss >> strCmd) {
        VectResult.push_back(strCmd);
    }

    return VectResult;
}