#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <d3d11.h>
#include <dxgi.h>

#include "ImGuiPreview.h"

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <streambuf>
#include <vector>

#include <opencv2/imgproc.hpp>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(
    HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);

namespace
{
    constexpr wchar_t WindowClassName[] = L"PercivaImGuiPreview";
    std::mutex ConsoleErrorsMutex;
    std::deque<std::string> ConsoleErrors;

    void LogHResult(const char* operation, HRESULT result)
    {
        std::cerr << operation << " failed (HRESULT 0x"
                  << std::hex << static_cast<unsigned long>(result)
                  << std::dec << ")" << std::endl;
    }

    void DrawProfilePlot(
        const char* title,
        const char* id,
        const std::vector<double>& values,
        ImU32 color)
    {
        ImGui::TextUnformatted(title);
        const float plotHeight = 112.0f;
        const float plotWidth = ImGui::GetContentRegionAvail().x;
        ImGui::InvisibleButton(id, ImVec2(plotWidth, plotHeight));

        const ImVec2 itemMin = ImGui::GetItemRectMin();
        const ImVec2 plotMin(itemMin.x + 38.0f, itemMin.y + 6.0f);
        const ImVec2 plotMax(
            itemMin.x + plotWidth - 5.0f,
            itemMin.y + plotHeight - 15.0f);
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImU32 axisColor = IM_COL32(100, 100, 100, 255);
        const ImU32 gridColor = IM_COL32(65, 65, 65, 255);
        drawList->AddRect(plotMin, plotMax, axisColor);
        for (int i = 1; i < 3; ++i)
        {
            const float y = plotMin.y + (plotMax.y - plotMin.y) * i / 3.0f;
            drawList->AddLine(
                ImVec2(plotMin.x, y),
                ImVec2(plotMax.x, y),
                gridColor);
        }

        double minValue = std::numeric_limits<double>::infinity();
        double maxValue = -std::numeric_limits<double>::infinity();
        for (double value : values)
        {
            if (std::isfinite(value))
            {
                minValue = std::min(minValue, value);
                maxValue = std::max(maxValue, value);
            }
        }
        if (!std::isfinite(minValue) || !std::isfinite(maxValue))
        {
            drawList->AddText(
                ImVec2(plotMin.x + 8.0f, plotMin.y + 8.0f),
                IM_COL32(180, 180, 180, 255),
                "No valid samples");
            return;
        }
        if (minValue == maxValue)
        {
            minValue -= 0.5;
            maxValue += 0.5;
        }

        char valueLabel[32];
        std::snprintf(valueLabel, sizeof(valueLabel), "%.3g", maxValue);
        drawList->AddText(
            ImVec2(itemMin.x + 2.0f, plotMin.y),
            IM_COL32(180, 180, 180, 255),
            valueLabel);
        std::snprintf(valueLabel, sizeof(valueLabel), "%.3g", minValue);
        drawList->AddText(
            ImVec2(itemMin.x + 2.0f, plotMax.y - ImGui::GetFontSize()),
            IM_COL32(180, 180, 180, 255),
            valueLabel);

        bool hasPrevious = false;
        ImVec2 previous;
        const float plotRange = static_cast<float>(maxValue - minValue);
        for (size_t i = 0; i < values.size(); ++i)
        {
            if (!std::isfinite(values[i]))
            {
                hasPrevious = false;
                continue;
            }
            const float x = values.size() > 1
                ? plotMin.x + (plotMax.x - plotMin.x) *
                    static_cast<float>(i) / static_cast<float>(values.size() - 1)
                : (plotMin.x + plotMax.x) * 0.5f;
            const float y = plotMax.y -
                static_cast<float>(values[i] - minValue) / plotRange *
                (plotMax.y - plotMin.y);
            const ImVec2 point(x, y);
            if (hasPrevious)
            {
                drawList->AddLine(previous, point, color, 1.5f);
            }
            previous = point;
            hasPrevious = true;
        }

        drawList->AddText(
            ImVec2(plotMin.x, plotMax.y + 1.0f),
            IM_COL32(180, 180, 180, 255),
            "0");
        if (values.size() > 1)
        {
            std::snprintf(
                valueLabel,
                sizeof(valueLabel),
                "%zu",
                values.size() - 1);
            const ImVec2 labelSize = ImGui::CalcTextSize(valueLabel);
            drawList->AddText(
                ImVec2(plotMax.x - labelSize.x, plotMax.y + 1.0f),
                IM_COL32(180, 180, 180, 255),
                valueLabel);
        }
    }

    void DrawHistogramPlot(
        const char* title,
        const char* id,
        const ImGuiPlotData& data,
        ImU32 color)
    {
        ImGui::TextUnformatted(title);
        const float plotHeight = 112.0f;
        const float plotWidth = ImGui::GetContentRegionAvail().x;
        ImGui::InvisibleButton(id, ImVec2(plotWidth, plotHeight));

        const ImVec2 itemMin = ImGui::GetItemRectMin();
        const ImVec2 plotMin(itemMin.x + 38.0f, itemMin.y + 6.0f);
        const ImVec2 plotMax(
            itemMin.x + plotWidth - 5.0f,
            itemMin.y + plotHeight - 15.0f);
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        const ImU32 axisColor = IM_COL32(100, 100, 100, 255);
        const ImU32 gridColor = IM_COL32(65, 65, 65, 255);
        drawList->AddRect(plotMin, plotMax, axisColor);
        for (int i = 1; i < 3; ++i)
        {
            const float y = plotMin.y + (plotMax.y - plotMin.y) * i / 3.0f;
            drawList->AddLine(
                ImVec2(plotMin.x, y),
                ImVec2(plotMax.x, y),
                gridColor);
        }

        const std::uint64_t maxCount = data.histogram.empty()
            ? 0
            : *std::max_element(data.histogram.begin(), data.histogram.end());
        if (maxCount == 0)
        {
            drawList->AddText(
                ImVec2(plotMin.x + 8.0f, plotMin.y + 8.0f),
                IM_COL32(180, 180, 180, 255),
                "No valid samples");
            return;
        }

        const float plotRange = plotMax.x - plotMin.x;
        const float barWidth = plotRange / static_cast<float>(data.histogram.size());
        for (size_t i = 0; i < data.histogram.size(); ++i)
        {
            const float barHeight = static_cast<float>(
                static_cast<double>(data.histogram[i]) / maxCount) *
                (plotMax.y - plotMin.y);
            const float x = plotMin.x + barWidth * static_cast<float>(i);
            drawList->AddRectFilled(
                ImVec2(x, plotMax.y - barHeight),
                ImVec2(x + barWidth + 0.5f, plotMax.y),
                color);
        }

        char valueLabel[32];
        std::snprintf(valueLabel, sizeof(valueLabel), "%.3g", data.histogramMin);
        drawList->AddText(
            ImVec2(plotMin.x, plotMax.y + 1.0f),
            IM_COL32(180, 180, 180, 255),
            valueLabel);
        std::snprintf(valueLabel, sizeof(valueLabel), "%.3g", data.histogramMax);
        const ImVec2 labelSize = ImGui::CalcTextSize(valueLabel);
        drawList->AddText(
            ImVec2(plotMax.x - labelSize.x, plotMax.y + 1.0f),
            IM_COL32(180, 180, 180, 255),
            valueLabel);
    }

    bool IsErrorLine(const std::string& line)
    {
        std::string normalized = line;
        std::transform(normalized.begin(), normalized.end(), normalized.begin(),
            [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });

        const char* indicators[] = {
            "error", "exception", "failed", "unable", "warning", "incomplete",
            "unknown", "not writable", "not readable", "not available",
            "no cameras detected"
        };
        for (const char* indicator : indicators)
        {
            if (normalized.find(indicator) != std::string::npos)
            {
                return true;
            }
        }
        return false;
    }

    void QueueConsoleError(const std::string& line)
    {
        if (!IsErrorLine(line))
        {
            return;
        }

        std::lock_guard<std::mutex> lock(ConsoleErrorsMutex);
        ConsoleErrors.push_back(line);
        if (ConsoleErrors.size() > 500)
        {
            ConsoleErrors.pop_front();
        }
    }

    std::vector<std::string> DrainConsoleErrors()
    {
        std::lock_guard<std::mutex> lock(ConsoleErrorsMutex);
        std::vector<std::string> errors(ConsoleErrors.begin(), ConsoleErrors.end());
        ConsoleErrors.clear();
        return errors;
    }

    class ConsoleTeeBuffer : public std::streambuf
    {
    public:
        explicit ConsoleTeeBuffer(std::streambuf* destination)
            : destination_(destination)
        {
        }

    protected:
        int_type overflow(int_type value) override
        {
            if (traits_type::eq_int_type(value, traits_type::eof()))
            {
                return traits_type::not_eof(value);
            }

            const char character = traits_type::to_char_type(value);
            const int_type result = destination_->sputc(character);
            if (!traits_type::eq_int_type(result, traits_type::eof()))
            {
                Capture(&character, 1);
            }
            return result;
        }

        std::streamsize xsputn(const char* data, std::streamsize size) override
        {
            const std::streamsize written = destination_->sputn(data, size);
            if (written > 0)
            {
                Capture(data, written);
            }
            return written;
        }

        int sync() override
        {
            return destination_->pubsync();
        }

    private:
        void Capture(const char* data, std::streamsize size)
        {
            std::lock_guard<std::mutex> lock(lineMutex_);
            for (std::streamsize i = 0; i < size; ++i)
            {
                if (data[i] == '\n')
                {
                    if (!line_.empty() && line_.back() == '\r')
                    {
                        line_.pop_back();
                    }
                    QueueConsoleError(line_);
                    line_.clear();
                }
                else if (line_.size() < 4096)
                {
                    line_.push_back(data[i]);
                }
            }
        }

        std::streambuf* destination_;
        std::mutex lineMutex_;
        std::string line_;
    };

    class ConsoleErrorCapture
    {
    public:
        ConsoleErrorCapture()
            : outBuffer_(std::cout.rdbuf()),
              errBuffer_(std::cerr.rdbuf())
        {
            previousOut_ = std::cout.rdbuf(&outBuffer_);
            previousErr_ = std::cerr.rdbuf(&errBuffer_);
        }

        ~ConsoleErrorCapture()
        {
            std::cout.flush();
            std::cerr.flush();
            std::cout.rdbuf(previousOut_);
            std::cerr.rdbuf(previousErr_);
        }

    private:
        ConsoleTeeBuffer outBuffer_;
        ConsoleTeeBuffer errBuffer_;
        std::streambuf* previousOut_ = nullptr;
        std::streambuf* previousErr_ = nullptr;
    };

    ConsoleErrorCapture& GetConsoleErrorCapture()
    {
        static ConsoleErrorCapture capture;
        return capture;
    }
}

struct ImGuiPreview::Impl
{
    HWND window = nullptr;
    HINSTANCE instance = nullptr;
    bool classRegistered = false;
    bool initialized = false;
    bool running = true;
    bool platformBackendInitialized = false;
    bool rendererBackendInitialized = false;
    bool receivedFirstImage = false;
    bool roiMovingExisting = false;
    float roiMoveOffsetX = 0.0f;
    float roiMoveOffsetY = 0.0f;
    cv::Point roiStartPoint;
    float controlsWidth = 250.0f;
    float logHeight = 150.0f;

    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* deviceContext = nullptr;
    IDXGISwapChain* swapChain = nullptr;
    ID3D11RenderTargetView* renderTarget = nullptr;
    ID3D11Texture2D* imageTexture = nullptr;
    ID3D11ShaderResourceView* imageView = nullptr;
    int textureWidth = 0;
    int textureHeight = 0;
    cv::Mat rgbaImage;
    std::deque<std::string> logEntries;

    void AddLog(const std::string& message)
    {
        const std::time_t now = std::time(nullptr);
        std::tm localTime = {};
        localtime_s(&localTime, &now);

        std::ostringstream entry;
        entry << std::put_time(&localTime, "%H:%M:%S") << "  " << message;
        logEntries.push_back(entry.str());
        if (logEntries.size() > 200)
        {
            logEntries.pop_front();
        }
    }

    static LRESULT WINAPI WindowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam)
    {
        Impl* self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (message == WM_NCCREATE)
        {
            const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
            self = static_cast<Impl*>(create->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }

        if (self && self->platformBackendInitialized && ImGui::GetCurrentContext() &&
            ImGui_ImplWin32_WndProcHandler(hwnd, message, wParam, lParam))
        {
            return 1;
        }

        if (self && message == WM_SIZE && self->swapChain && wParam != SIZE_MINIMIZED)
        {
            self->Resize(LOWORD(lParam), HIWORD(lParam));
            return 0;
        }

        if (message == WM_SYSCOMMAND && (wParam & 0xfff0) == SC_KEYMENU)
        {
            return 0;
        }

        if (message == WM_DESTROY)
        {
            if (self)
            {
                self->running = false;
                self->AddLog("Preview window closed.");
            }
            PostQuitMessage(0);
            return 0;
        }

        return DefWindowProcW(hwnd, message, wParam, lParam);
    }

    bool CreateDevice()
    {
        DXGI_SWAP_CHAIN_DESC swapChainDesc = {};
        swapChainDesc.BufferCount = 2;
        swapChainDesc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        swapChainDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        swapChainDesc.OutputWindow = window;
        swapChainDesc.SampleDesc.Count = 1;
        swapChainDesc.Windowed = TRUE;
        swapChainDesc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

        const D3D_FEATURE_LEVEL featureLevels[] = {
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_0
        };
        D3D_FEATURE_LEVEL featureLevel = D3D_FEATURE_LEVEL_10_0;

        HRESULT result = D3D11CreateDeviceAndSwapChain(
            nullptr,
            D3D_DRIVER_TYPE_HARDWARE,
            nullptr,
            0,
            featureLevels,
            ARRAYSIZE(featureLevels),
            D3D11_SDK_VERSION,
            &swapChainDesc,
            &swapChain,
            &device,
            &featureLevel,
            &deviceContext);
        if (FAILED(result))
        {
            LogHResult("Creating the Direct3D 11 device", result);
            return false;
        }

        return CreateRenderTarget();
    }

    bool CreateRenderTarget()
    {
        ID3D11Texture2D* backBuffer = nullptr;
        HRESULT result = swapChain->GetBuffer(
            0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&backBuffer));
        if (FAILED(result))
        {
            LogHResult("Getting the Direct3D back buffer", result);
            return false;
        }

        result = device->CreateRenderTargetView(backBuffer, nullptr, &renderTarget);
        backBuffer->Release();
        if (FAILED(result))
        {
            LogHResult("Creating the Direct3D render target", result);
            return false;
        }

        return true;
    }

    void Resize(UINT width, UINT height)
    {
        if (width == 0 || height == 0)
        {
            return;
        }

        if (renderTarget)
        {
            renderTarget->Release();
            renderTarget = nullptr;
        }

        const HRESULT result = swapChain->ResizeBuffers(
            0, width, height, DXGI_FORMAT_UNKNOWN, 0);
        if (FAILED(result))
        {
            LogHResult("Resizing the Direct3D swap chain", result);
            return;
        }

        CreateRenderTarget();
    }

    bool EnsureImageTexture(const cv::Mat& image)
    {
        if (imageTexture && textureWidth == image.cols && textureHeight == image.rows)
        {
            return true;
        }

        if (imageView)
        {
            imageView->Release();
            imageView = nullptr;
        }
        if (imageTexture)
        {
            imageTexture->Release();
            imageTexture = nullptr;
        }

        D3D11_TEXTURE2D_DESC textureDesc = {};
        textureDesc.Width = static_cast<UINT>(image.cols);
        textureDesc.Height = static_cast<UINT>(image.rows);
        textureDesc.MipLevels = 1;
        textureDesc.ArraySize = 1;
        textureDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        textureDesc.SampleDesc.Count = 1;
        textureDesc.Usage = D3D11_USAGE_DEFAULT;
        textureDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

        HRESULT result = device->CreateTexture2D(&textureDesc, nullptr, &imageTexture);
        if (FAILED(result))
        {
            LogHResult("Creating the image texture", result);
            return false;
        }

        result = device->CreateShaderResourceView(imageTexture, nullptr, &imageView);
        if (FAILED(result))
        {
            LogHResult("Creating the image texture view", result);
            imageTexture->Release();
            imageTexture = nullptr;
            return false;
        }

        textureWidth = image.cols;
        textureHeight = image.rows;
        return true;
    }

    void Cleanup()
    {
        if (ImGui::GetCurrentContext())
        {
            if (rendererBackendInitialized)
            {
                ImGui_ImplDX11_Shutdown();
                rendererBackendInitialized = false;
            }
            if (platformBackendInitialized)
            {
                ImGui_ImplWin32_Shutdown();
                platformBackendInitialized = false;
            }
            ImGui::DestroyContext();
        }

        if (imageView)
        {
            imageView->Release();
            imageView = nullptr;
        }
        if (imageTexture)
        {
            imageTexture->Release();
            imageTexture = nullptr;
        }
        if (renderTarget)
        {
            renderTarget->Release();
            renderTarget = nullptr;
        }
        if (swapChain)
        {
            swapChain->Release();
            swapChain = nullptr;
        }
        if (deviceContext)
        {
            deviceContext->Release();
            deviceContext = nullptr;
        }
        if (device)
        {
            device->Release();
            device = nullptr;
        }
        if (window)
        {
            DestroyWindow(window);
            window = nullptr;
        }
        if (classRegistered)
        {
            UnregisterClassW(WindowClassName, instance);
            classRegistered = false;
        }

        initialized = false;
    }
};

ImGuiPreview::ImGuiPreview()
    : impl_(new Impl())
{
}

ImGuiPreview::~ImGuiPreview()
{
    impl_->Cleanup();
    delete impl_;
}

void ImGuiPreview::StartConsoleErrorCapture()
{
    (void)GetConsoleErrorCapture();
}

bool ImGuiPreview::Initialize()
{
    Impl& state = *impl_;
    state.instance = GetModuleHandleW(nullptr);

    WNDCLASSEXW windowClass = {};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.style = CS_CLASSDC;
    windowClass.lpfnWndProc = Impl::WindowProc;
    windowClass.hInstance = state.instance;
    windowClass.lpszClassName = WindowClassName;
    if (!RegisterClassExW(&windowClass))
    {
        std::cerr << "RegisterClassExW failed with error " << GetLastError() << std::endl;
        return false;
    }
    state.classRegistered = true;

    state.window = CreateWindowW(
        WindowClassName,
        L"Perciva Camera Preview",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        1400,
        900,
        nullptr,
        nullptr,
        state.instance,
        &state);
    if (!state.window)
    {
        std::cerr << "CreateWindowW failed with error " << GetLastError() << std::endl;
        state.Cleanup();
        return false;
    }

    if (!state.CreateDevice())
    {
        state.Cleanup();
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    if (!ImGui_ImplWin32_Init(state.window))
    {
        std::cerr << "Failed to initialize the Dear ImGui Win32 backend." << std::endl;
        state.Cleanup();
        return false;
    }
    state.platformBackendInitialized = true;
    if (!ImGui_ImplDX11_Init(state.device, state.deviceContext))
    {
        std::cerr << "Failed to initialize the Dear ImGui Direct3D backend." << std::endl;
        state.Cleanup();
        return false;
    }
    state.rendererBackendInitialized = true;

    ShowWindow(state.window, SW_SHOW);
    UpdateWindow(state.window);
    state.initialized = true;
    state.AddLog("Preview started.");
    return true;
}

ImGuiPreviewResult ImGuiPreview::Render(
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
    const ImGuiPlotData& imagePlots,
    const ImGuiPlotData& depthPlots,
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
    int roiScale)
{
    Impl& state = *impl_;
    ImGuiPreviewResult result = { state.running, false, false, false };
    if (!state.initialized || !state.running)
    {
        result.open = false;
        return result;
    }

    MSG message;
    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE))
    {
        if (message.message == WM_QUIT)
        {
            state.running = false;
            result.open = false;
            return result;
        }
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    if (!state.running)
    {
        result.open = false;
        return result;
    }

    for (const std::string& message : DrainConsoleErrors())
    {
        state.AddLog("Terminal: " + message);
    }

    if (!image.empty())
    {
        if (image.type() != CV_8UC3)
        {
            std::cerr << "ImGui preview expects an 8-bit, 3-channel BGR image." << std::endl;
            result.open = false;
            return result;
        }

        if (!state.EnsureImageTexture(image))
        {
            result.open = false;
            return result;
        }

        if (!state.receivedFirstImage)
        {
            state.AddLog(
                "First camera frame received (" +
                std::to_string(image.cols) + "x" + std::to_string(image.rows) + ").");
            state.receivedFirstImage = true;
        }

        cv::cvtColor(image, state.rgbaImage, cv::COLOR_BGR2RGBA);
        state.deviceContext->UpdateSubresource(
            state.imageTexture,
            0,
            nullptr,
            state.rgbaImage.data,
            static_cast<UINT>(state.rgbaImage.step),
            0);
    }

    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize, ImGuiCond_Always);
    ImGui::Begin(
        "Perciva Camera",
        nullptr,
        ImGuiWindowFlags_NoDecoration |
        ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings);

    const ImVec2 available = ImGui::GetContentRegionAvail();
    constexpr float splitterSize = 6.0f;
    constexpr float minimumControlsWidth = 180.0f;
    constexpr float minimumImageWidth = 200.0f;
    constexpr float minimumLogHeight = 80.0f;
    const float maxControlsWidth = std::max(
        minimumControlsWidth,
        available.x - minimumImageWidth - splitterSize - ImGui::GetStyle().ItemSpacing.x);
    state.controlsWidth = std::clamp(
        state.controlsWidth,
        minimumControlsWidth,
        maxControlsWidth);
    const float maxLogHeight = std::max(
        minimumLogHeight,
        available.y - 120.0f - splitterSize - ImGui::GetStyle().ItemSpacing.y);
    state.logHeight = std::clamp(
        state.logHeight,
        minimumLogHeight,
        maxLogHeight);
    const float contentHeight = std::max(
        0.0f,
        available.y - state.logHeight - splitterSize - ImGui::GetStyle().ItemSpacing.y);
    const float imageWidth = std::max(
        minimumImageWidth,
        available.x - state.controlsWidth - splitterSize);

    ImGui::BeginChild("Camera controls", ImVec2(state.controlsWidth, contentHeight), true);
    ImGui::TextUnformatted("Camera");
    const char* depthModes[] = { "Sparse depth", "Dense depth" };
    int selectedDepthMode = denseDepthMode ? 1 : 0;
    if (ImGui::Combo("Depth mode", &selectedDepthMode, depthModes, 2))
    {
        denseDepthMode = selectedDepthMode == 1;
        result.depthModeChanged = true;
        state.AddLog(
            "Depth mode change requested: " +
            std::string(denseDepthMode ? "Dense" : "Sparse") +
            " (restarting video stream).");
    }

    ImGui::SliderInt("Exposure (us)", &exposure, 0, 100000);
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        result.cameraControlsChanged = true;
        state.AddLog("Exposure set to " + std::to_string(exposure) + " us.");
    }
    if (!analogGainNames.empty())
    {
        analogGain = std::clamp(analogGain, 0, static_cast<int>(analogGainNames.size()) - 1);
        const char* currentGain = analogGainNames[analogGain].c_str();
        if (ImGui::BeginCombo("Analog gain", currentGain))
        {
            for (int i = 0; i < static_cast<int>(analogGainNames.size()); ++i)
            {
                const bool selected = (analogGain == i);
                if (ImGui::Selectable(analogGainNames[i].c_str(), selected))
                {
                    analogGain = i;
                    result.cameraControlsChanged = true;
                    state.AddLog("Analog gain set to " + analogGainNames[i] + ".");
                }
                if (selected)
                {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }
    ImGui::SliderInt("Frame rate (fps)", &frameRate, 0, 15);
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        result.cameraControlsChanged = true;
        state.AddLog("Frame rate set to " + std::to_string(frameRate) + " fps.");
    }
    ImGui::SliderFloat("Gamma", &gamma, 0.0f, 2.5f, "%.2f");
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        result.cameraControlsChanged = true;
        state.AddLog("Gamma set to " + std::to_string(gamma) + ".");
    }

    ImGui::Separator();
    ImGui::TextUnformatted("Image");
    if (ImGui::Button(acquisitionFreeze ? "Unfreeze" : "Freeze"))
    {
        acquisitionFreeze = !acquisitionFreeze;
        state.AddLog(acquisitionFreeze ? "Image frozen." : "Image unfrozen.");
    }

    ImGui::SliderInt("Max depth (mm)", &maxDepth, 0, 2550);
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        result.imageParametersChanged = true;
        state.AddLog("Maximum depth set to " + std::to_string(maxDepth) + ".");
    }
    ImGui::SliderInt("Blend (%)", &alpha, 0, 100);
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        result.imageParametersChanged = true;
        state.AddLog("Image blend set to " + std::to_string(alpha) + "%.");
    }
    ImGui::Spacing();
    ImGui::BeginChild("Depth result", ImVec2(0.0f, 230.0f), true);
    ImGui::TextUnformatted(roiEnabled ? "Source: ROI" : "Source: full image");
    ImGui::Spacing();
    ImGui::TextUnformatted("Depth result:");
    // if (std::isfinite(depthValue))
    // {
    //     ImGui::Text("%.1f cm", depthValue);
    // }
    // else
    // {
    //     ImGui::TextUnformatted("Unavailable");
    // }
    if (std::isfinite(depthMean) && std::isfinite(depthStdDev) &&
        std::isfinite(depthMin) && std::isfinite(depthMax))
    {
        ImGui::Text("Mean: %.1f cm", depthMean);
        ImGui::Text("Std dev: %.1f cm", depthStdDev);
        ImGui::Text("Min / max: %.1f / %.1f cm", depthMin, depthMax);
    }
    else
    {
        ImGui::TextUnformatted("Depth statistics unavailable");
    }
    ImGui::Spacing();
    ImGui::TextUnformatted("Image result:");
    if (std::isfinite(imageMean) && std::isfinite(imageStdDev) &&
        std::isfinite(imageMin) && std::isfinite(imageMax))
    {
        ImGui::Text("Mean level: %.1f", imageMean);
        ImGui::Text("Std dev: %.1f", imageStdDev);
        ImGui::Text(
            "Min / max: %.1f / %.1f",
            imageMin,
            imageMax);
    }
    else
    {
        ImGui::TextUnformatted("Image statistics unavailable");
    }
    ImGui::EndChild();

    ImGui::Separator();
    ImGui::TextUnformatted(
        roiEnabled ? "Plots (selected ROI)" : "Plots (full image)");
    if (ImGui::BeginTabBar("Plot sources"))
    {
        if (ImGui::BeginTabItem("Image"))
        {
            DrawProfilePlot(
                "Horizontal profile: intensity level",
                "##image_horizontal_profile",
                imagePlots.horizontalProfile,
                IM_COL32(80, 190, 255, 255));
            DrawProfilePlot(
                "Vertical profile: intensity level",
                "##image_vertical_profile",
                imagePlots.verticalProfile,
                IM_COL32(80, 190, 255, 255));
            DrawHistogramPlot(
                "Intensity histogram",
                "##image_histogram",
                imagePlots,
                IM_COL32(80, 190, 255, 255));
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Depth"))
        {
            DrawProfilePlot(
                "Horizontal profile: depth (cm)",
                "##depth_horizontal_profile",
                depthPlots.horizontalProfile,
                IM_COL32(255, 170, 80, 255));
            DrawProfilePlot(
                "Vertical profile: depth (cm)",
                "##depth_vertical_profile",
                depthPlots.verticalProfile,
                IM_COL32(255, 170, 80, 255));
            DrawHistogramPlot(
                "Depth histogram (cm)",
                "##depth_histogram",
                depthPlots,
                IM_COL32(255, 170, 80, 255));
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::EndChild();

    ImGui::SameLine(0.0f, 0.0f);
    ImGui::InvisibleButton("##ControlsSplitter", ImVec2(splitterSize, contentHeight));
    const ImVec2 controlsSplitterMin = ImGui::GetItemRectMin();
    const ImVec2 controlsSplitterMax = ImGui::GetItemRectMax();
    const bool controlsSplitterHovered = ImGui::IsItemHovered();
    if (controlsSplitterHovered)
    {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }
    if (ImGui::IsItemActive())
    {
        state.controlsWidth = std::clamp(
            state.controlsWidth + ImGui::GetIO().MouseDelta.x,
            minimumControlsWidth,
            maxControlsWidth);
    }
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(
            (controlsSplitterMin.x + controlsSplitterMax.x) * 0.5f,
            controlsSplitterMin.y),
        ImVec2(
            (controlsSplitterMin.x + controlsSplitterMax.x) * 0.5f,
            controlsSplitterMax.y),
        controlsSplitterHovered ? IM_COL32(100, 160, 230, 255) : IM_COL32(90, 90, 90, 255),
        2.0f);

    ImGui::SameLine(0.0f, 0.0f);
    ImGui::BeginChild("Camera image", ImVec2(imageWidth, contentHeight), true);
    if (!image.empty() && state.imageView)
    {
        const ImVec2 available = ImGui::GetContentRegionAvail();
        const float scale = std::min(
            available.x / static_cast<float>(image.cols),
            available.y / static_cast<float>(image.rows));
        if (scale > 0.0f)
        {
            const ImVec2 displaySize(
                static_cast<float>(image.cols) * scale,
                static_cast<float>(image.rows) * scale);
            const ImVec2 imageOrigin = ImGui::GetCursorScreenPos();
            ImGui::Image(
                reinterpret_cast<ImTextureID>(state.imageView),
                displaySize);

            const ImVec2 mouse = ImGui::GetIO().MousePos;
            const float sourceWidth = static_cast<float>(image.cols) / roiScale;
            const float sourceHeight = static_cast<float>(image.rows) / roiScale;
            const float maxSourceX = std::max(0.0f, sourceWidth - 1.0f);
            const float maxSourceY = std::max(0.0f, sourceHeight - 1.0f);
            const float sourceX = std::clamp(
                (mouse.x - imageOrigin.x) * image.cols / displaySize.x / roiScale,
                0.0f,
                maxSourceX);
            const float sourceY = std::clamp(
                (mouse.y - imageOrigin.y) * image.rows / displaySize.y / roiScale,
                0.0f,
                maxSourceY);

            const cv::Point currentPoint(
                static_cast<int>(std::round(sourceX)),
                static_cast<int>(std::round(sourceY)));
            const bool imageClicked =
                ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
            const bool imageRightClicked =
                ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Right);
            bool startedInteraction = false;

            if (imageRightClicked)
            {
                roiEnabled = false;
                roiSelectionActive = false;
                state.roiMovingExisting = false;
                roiColor = cv::Scalar(0, 255, 0);
                state.AddLog("ROI removed; depth and image calculations use the whole image.");
            }
            else if (!roiSelectionActive && imageClicked)
            {
                roiSelectionActive = true;
                roiColor = cv::Scalar(0, 0, 255);
                if (roiEnabled &&
                    currentPoint.x >= roi.x && currentPoint.x < roi.x + roi.width &&
                    currentPoint.y >= roi.y && currentPoint.y < roi.y + roi.height)
                {
                    state.roiMovingExisting = true;
                    state.roiMoveOffsetX = roi.x - sourceX;
                    state.roiMoveOffsetY = roi.y - sourceY;
                    state.AddLog("ROI move started.");
                }
                else
                {
                    state.roiMovingExisting = false;
                    state.roiStartPoint = currentPoint;
                    state.AddLog(
                        "ROI first corner set to (" +
                        std::to_string(currentPoint.x) + ", " +
                        std::to_string(currentPoint.y) + ").");
                }
                startedInteraction = true;
            }

            if (roiSelectionActive && state.roiMovingExisting &&
                (ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
                    ImGui::IsMouseReleased(ImGuiMouseButton_Left)))
            {
                const int maxRoiX = std::max(0, static_cast<int>(sourceWidth) - roi.width);
                const int maxRoiY = std::max(0, static_cast<int>(sourceHeight) - roi.height);
                roi.x = std::clamp(
                    static_cast<int>(std::round(sourceX + state.roiMoveOffsetX)),
                    0,
                    maxRoiX);
                roi.y = std::clamp(
                    static_cast<int>(std::round(sourceY + state.roiMoveOffsetY)),
                    0,
                    maxRoiY);

                if (ImGui::IsMouseReleased(ImGuiMouseButton_Left))
                {
                    roiSelectionActive = false;
                    state.roiMovingExisting = false;
                    roiColor = cv::Scalar(0, 255, 0);
                    state.AddLog(
                        "ROI moved to (" + std::to_string(roi.x) +
                        ", " + std::to_string(roi.y) + ").");
                }
            }
            else if (roiSelectionActive && !state.roiMovingExisting &&
                imageClicked && !startedInteraction)
            {
                roi.x = std::min(state.roiStartPoint.x, currentPoint.x);
                roi.y = std::min(state.roiStartPoint.y, currentPoint.y);
                roi.width = std::abs(state.roiStartPoint.x - currentPoint.x) + 1;
                roi.height = std::abs(state.roiStartPoint.y - currentPoint.y) + 1;
                roiEnabled = true;
                roiSelectionActive = false;
                state.roiMovingExisting = false;
                roiColor = cv::Scalar(0, 255, 0);
                state.AddLog(
                    "ROI defined at (" + std::to_string(roi.x) +
                    ", " + std::to_string(roi.y) + "), size " +
                    std::to_string(roi.width) + "x" + std::to_string(roi.height) + ".");
            }

            if (roiEnabled || roiSelectionActive)
            {
                cv::Rect displayedRoi = roi;
                if (roiSelectionActive && !state.roiMovingExisting)
                {
                    displayedRoi.x = std::min(state.roiStartPoint.x, currentPoint.x);
                    displayedRoi.y = std::min(state.roiStartPoint.y, currentPoint.y);
                    displayedRoi.width = std::abs(state.roiStartPoint.x - currentPoint.x) + 1;
                    displayedRoi.height = std::abs(state.roiStartPoint.y - currentPoint.y) + 1;
                }
                const ImVec2 roiMin(
                    imageOrigin.x + displayedRoi.x * roiScale * displaySize.x / image.cols,
                    imageOrigin.y + displayedRoi.y * roiScale * displaySize.y / image.rows);
                const ImVec2 roiMax(
                    imageOrigin.x + (displayedRoi.x + displayedRoi.width) * roiScale * displaySize.x / image.cols,
                    imageOrigin.y + (displayedRoi.y + displayedRoi.height) * roiScale * displaySize.y / image.rows);
                ImGui::GetWindowDrawList()->AddRect(
                    roiMin,
                    roiMax,
                    IM_COL32(
                        static_cast<int>(roiColor[2]),
                        static_cast<int>(roiColor[1]),
                        static_cast<int>(roiColor[0]),
                        255),
                    0.0f,
                    0,
                    2.0f);
            }
        }
    }
    else
    {
        ImGui::TextUnformatted("Waiting for camera image...");
    }
    ImGui::EndChild();

    ImGui::InvisibleButton("##LogSplitter", ImVec2(available.x, splitterSize));
    const ImVec2 logSplitterMin = ImGui::GetItemRectMin();
    const ImVec2 logSplitterMax = ImGui::GetItemRectMax();
    const bool logSplitterHovered = ImGui::IsItemHovered();
    if (logSplitterHovered)
    {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    }
    if (ImGui::IsItemActive())
    {
        state.logHeight = std::clamp(
            state.logHeight - ImGui::GetIO().MouseDelta.y,
            minimumLogHeight,
            maxLogHeight);
    }
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(logSplitterMin.x, (logSplitterMin.y + logSplitterMax.y) * 0.5f),
        ImVec2(logSplitterMax.x, (logSplitterMin.y + logSplitterMax.y) * 0.5f),
        logSplitterHovered ? IM_COL32(100, 160, 230, 255) : IM_COL32(90, 90, 90, 255),
        2.0f);

    ImGui::BeginChild("Log", ImVec2(0.0f, 0.0f), true);
    ImGui::TextUnformatted("Log");
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear"))
    {
        state.logEntries.clear();
    }
    ImGui::BeginChild("Log entries", ImVec2(0.0f, 0.0f), false, ImGuiWindowFlags_HorizontalScrollbar);
    const bool scrollToBottom = ImGui::GetScrollY() >= ImGui::GetScrollMaxY();
    for (const std::string& entry : state.logEntries)
    {
        ImGui::TextUnformatted(entry.c_str());
    }
    if (scrollToBottom)
    {
        ImGui::SetScrollHereY(1.0f);
    }
    ImGui::EndChild();
    ImGui::EndChild();

    ImGui::End();

    if (ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsKeyPressed(ImGuiKey_Q))
    {
        state.AddLog("Preview closed by keyboard.");
        state.running = false;
        result.open = false;
    }

    ImGui::Render();
    if (!state.renderTarget)
    {
        result.open = false;
        return result;
    }

    const float clearColor[] = { 0.08f, 0.08f, 0.08f, 1.0f };
    state.deviceContext->OMSetRenderTargets(1, &state.renderTarget, nullptr);
    state.deviceContext->ClearRenderTargetView(state.renderTarget, clearColor);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

    const HRESULT presentResult = state.swapChain->Present(1, 0);
    if (FAILED(presentResult))
    {
        LogHResult("Presenting the ImGui preview", presentResult);
        result.open = false;
    }
    result.open = result.open && state.running;
    return result;
}
