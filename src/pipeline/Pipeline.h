#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <memory>
#include <vector>
#include "trt/TrtEngine.h"
#include "utils/JsonConfig.h"

namespace endodepth
{

  /**
   * @brief Pipeline configuration parameters
   */
  struct PipelineConfig
  {
    // Camera intrinsics
    float fx = 585.3f;
    float fy = 586.1f;

    // Depth points for scale/shift networks (meters)
    float depthPoints[3] = {0.04f, 0.04f, 0.04f};

    // Mask threshold for polyp size calculation
    float threshold = 0.5f;

    // PraNet grayscale threshold
    int maskThr = 25;

    // Base size for scale/shift networks
    int baseSize = 384;

    // Crop polyp region instead of mask
    bool polypCrop = false;

    // Save debug outputs
    bool saveDebug = false;

    // Fusion (boundary weight) options
    bool fusionEnable = false;
    int fusionInfluenceWidth = 15;
    std::string fusionMode = "gaussian";
    float fusionGamma = 2.0f;
    float fusionSigma = 10.0f;
    int fusionK = 3;

    // Models directory
    std::string modelsDir = "./models";

    // Debug output directory
    std::string debugDir = "./debug_out";
  };

  /**
   * @brief Pipeline result structure
   */
  struct PipelineResult
  {
    bool success = false;
    std::string errorMsg;

    // Final output
    float finalSizeMm = 0.0f;
    double elapsedMs = 0.0;

    // Intermediate info
    int origWidth = 0;
    int origHeight = 0;
    bool maskEmpty = false;
    float pScale = 0.0f;
    float pShift = 0.0f;
    float iScale = 0.0f;
    float iShift = 0.0f;
    float fxScaled = 0.0f;
    float fyScaled = 0.0f;
    float widthPx = 0.0f;
    float heightPx = 0.0f;
    float zCenterMm = 0.0f;
    float widthMm = 0.0f;
    float heightMm = 0.0f;

    // Debug images
    cv::Mat polypMask352;    // Binary mask (0/255)
    cv::Mat dMetricFull352;  // Depth map in meters (float32, may contain NaN)
    cv::Mat relDepthFull352; // Relative depth (float32)
  };

  /**
   * @brief Main inference pipeline
   *
   * Implements the complete Python pipeline:
   * Step 1: PraNet segmentation
   * Step 2: Polyp scale network
   * Step 3: Polyp shift network
   * Step 4: Intestinal scale network
   * Step 5: Intestinal shift network + DV2 depth
   * Step 6: Depth restoration and size calculation
   */
  class Pipeline
  {
  public:
    Pipeline();
    ~Pipeline();

    /**
     * @brief Initialize pipeline with configuration
     * @param config Pipeline configuration
     * @return true if successful
     */
    bool initialize(const PipelineConfig &config);

    /**
     * @brief Run inference pipeline on image
     * @param imagePath Path to input image
     * @param config Pipeline configuration (can override init config)
     * @return Pipeline result
     */
    PipelineResult run(const std::string &imagePath, const PipelineConfig &config);

    /**
     * @brief Check if pipeline is initialized
     */
    bool isInitialized() const { return m_initialized; }

  private:
    // Engine inference helpers
    bool runPraNet(const cv::Mat &rgb320, cv::Mat &prob352);
    bool runPolypScale(const cv::Mat &polypRgb, const float *depthPoints, float &scale);
    bool runPolypShift(const cv::Mat &polypRgb, const float *depthPoints, float &shift);
    bool runIntScale(const cv::Mat &intRgb, float pScale, float pShift, float &scale);
    bool runIntShift(const cv::Mat &intRgb, float pScale, float pShift, float &shift);
    bool runDV2(const cv::Mat &rgb336, cv::Mat &relDepth352);

    // Depth restoration (Step 5)
    cv::Mat restoreDepth(const cv::Mat &relDepth, const cv::Mat &polypMask,
                         const cv::Mat &intMask, float pScale, float pShift,
                         float iScale, float iShift);

    // Debug output
    void saveDebugOutputs(const cv::Mat &polypMask, const cv::Mat &dMetric,
                          const cv::Mat &relDepth, const std::string &debugDir);

    bool m_initialized = false;
    PipelineConfig m_config;

    // TensorRT engines
    std::unique_ptr<TrtEngine> m_pranetEngine;
    std::unique_ptr<TrtEngine> m_polypScaleEngine;
    std::unique_ptr<TrtEngine> m_polypShiftEngine;
    std::unique_ptr<TrtEngine> m_intScaleEngine;
    std::unique_ptr<TrtEngine> m_intShiftEngine;
    std::unique_ptr<TrtEngine> m_dv2Engine;

    // Normalization parameters
    NormParams m_normPolypScale;
    NormParams m_normPolypShift;
    NormParams m_normIntScale;
    NormParams m_normIntShift;

    // CUDA stream
    cudaStream_t m_stream = nullptr;
  };

} // namespace endodepth
