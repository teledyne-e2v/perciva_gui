#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct ImGuiPreviewResult
{
    bool open;
    bool cameraControlsChanged;
    bool imageParametersChanged;
    bool depthModeChanged;
};

class ImGuiPreview
{
public:
    ImGuiPreview();
    ~ImGuiPreview();

    ImGuiPreview(const ImGuiPreview&) = delete;
    ImGuiPreview& operator=(const ImGuiPreview&) = delete;

    static void StartConsoleErrorCapture();
    bool Initialize();
    ImGuiPreviewResult Render(
        const cv::Mat& image,
        float depthValue,
        double depthMean,
        double depthStdDev,
        double depthMin,
        double depthMax,
        double imageMean,
        double imageStdDev,
        double imageMin,
        double imageMax,
        int& maxDepth,
        int& exposure,
        int& analogGain,
        int& frameRate,
        int& alpha,
        float& gamma,
        bool& denseDepthMode,
        bool& acquisitionFreeze,
        const std::vector<std::string>& analogGainNames,
        cv::Rect& roi,
        bool& roiEnabled,
        bool& roiSelectionActive,
        cv::Scalar& roiColor,
        int roiScale);

private:
    struct Impl;
    Impl* impl_;
};
