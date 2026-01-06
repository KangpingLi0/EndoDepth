#include "pipeline/Pipeline.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <iostream>

#include <opencv2/flann.hpp>

#include "pipeline/PolypSize.h"
#include "utils/ImagePreprocess.h"
#include "utils/MaskPostprocess.h"

namespace endodepth
{

  namespace
  {
    float getNaN()
    {
      return std::numeric_limits<float>::quiet_NaN();
    }

    bool hasForeground(const cv::Mat &mask)
    {
      return cv::countNonZero(mask) > 0;
    }

    bool getOutputHW(const BindingInfo &binding, int fallbackH, int fallbackW, int &outH, int &outW)
    {
      if (binding.dims.nbDims >= 2)
      {
        int h = binding.dims.d[binding.dims.nbDims - 2];
        int w = binding.dims.d[binding.dims.nbDims - 1];
        if (h > 0 && w > 0)
        {
          outH = h;
          outW = w;
          return true;
        }
      }
      outH = fallbackH;
      outW = fallbackW;
      return false;
    }

    bool extractSingleValue(const std::vector<float> &values, float &out)
    {
      if (values.empty())
      {
        return false;
      }
      out = values[0];
      return true;
    }

    std::vector<float> readOutput(TrtEngine &engine, const BindingInfo *binding, cudaStream_t stream)
    {
      std::vector<float> output;
      if (!binding)
      {
        return output;
      }

      size_t count = binding->byteSize / sizeof(float);
      output.resize(count);
      if (!engine.getOutput(binding->bindingIndex, output.data(), output.size() * sizeof(float), stream))
      {
        output.clear();
      }
      return output;
    }

    cv::Mat restoreRegion(const cv::Mat &relDepth, const cv::Mat &mask, float scale, float shift)
    {
      CV_Assert(relDepth.type() == CV_32FC1);
      CV_Assert(mask.type() == CV_8UC1);

      cv::Mat output(relDepth.size(), CV_32FC1, cv::Scalar(getNaN()));

      if (!hasForeground(mask))
      {
        return output;
      }

      float dMin = std::numeric_limits<float>::max();
      float dMax = std::numeric_limits<float>::lowest();

      for (int y = 0; y < relDepth.rows; ++y)
      {
        const float *depthRow = relDepth.ptr<float>(y);
        const uchar *maskRow = mask.ptr<uchar>(y);
        for (int x = 0; x < relDepth.cols; ++x)
        {
          if (maskRow[x] == 255)
          {
            float v = depthRow[x];
            dMin = std::min(dMin, v);
            dMax = std::max(dMax, v);
          }
        }
      }

      const float eps = 1e-6f;
      float denom = dMax - dMin + eps;
      bool useZero = (dMax - dMin) < eps;

      for (int y = 0; y < relDepth.rows; ++y)
      {
        const float *depthRow = relDepth.ptr<float>(y);
        const uchar *maskRow = mask.ptr<uchar>(y);
        float *outRow = output.ptr<float>(y);
        for (int x = 0; x < relDepth.cols; ++x)
        {
          if (maskRow[x] == 255)
          {
            float norm = useZero ? 0.0f : (depthRow[x] - dMin) / denom;
            outRow[x] = norm * scale + shift;
          }
        }
      }

      return output;
    }

    cv::Mat computePolypRefKnn(const cv::Mat &depthPolyp, const cv::Mat &mask255,
                               const cv::Mat &targetMask, int k)
    {
      cv::Mat polypRef = cv::Mat::zeros(depthPolyp.size(), CV_32FC1);

      std::vector<cv::Point> polypPoints;
      cv::findNonZero(mask255, polypPoints);
      if (polypPoints.empty())
      {
        return polypRef;
      }

      std::vector<cv::Point> targetPoints;
      cv::findNonZero(targetMask, targetPoints);
      if (targetPoints.empty())
      {
        return polypRef;
      }

      int kk = std::min(std::max(k, 1), static_cast<int>(polypPoints.size()));

      cv::Mat polypMat(static_cast<int>(polypPoints.size()), 2, CV_32F);
      std::vector<float> polypDepths;
      polypDepths.reserve(polypPoints.size());

      for (size_t i = 0; i < polypPoints.size(); ++i)
      {
        const cv::Point &pt = polypPoints[i];
        polypMat.at<float>(static_cast<int>(i), 0) = static_cast<float>(pt.y);
        polypMat.at<float>(static_cast<int>(i), 1) = static_cast<float>(pt.x);
        polypDepths.push_back(depthPolyp.at<float>(pt));
      }

      cv::Mat targetMat(static_cast<int>(targetPoints.size()), 2, CV_32F);
      for (size_t i = 0; i < targetPoints.size(); ++i)
      {
        const cv::Point &pt = targetPoints[i];
        targetMat.at<float>(static_cast<int>(i), 0) = static_cast<float>(pt.y);
        targetMat.at<float>(static_cast<int>(i), 1) = static_cast<float>(pt.x);
      }

      cv::flann::Index index(polypMat, cv::flann::KDTreeIndexParams(4));
      cv::Mat indices(targetMat.rows, kk, CV_32S);
      cv::Mat dists(targetMat.rows, kk, CV_32F);
      index.knnSearch(targetMat, indices, dists, kk, cv::flann::SearchParams(32));

      for (int i = 0; i < targetMat.rows; ++i)
      {
        float weightSum = 0.0f;
        float valueSum = 0.0f;
        for (int j = 0; j < kk; ++j)
        {
          int idx = indices.at<int>(i, j);
          float dist = std::sqrt(std::max(dists.at<float>(i, j), 0.0f));
          dist = std::max(dist, 1e-6f);
          float w = 1.0f / dist;
          weightSum += w;
          valueSum += polypDepths[idx] * w;
        }
        float polypVal = (weightSum > 1e-6f) ? (valueSum / weightSum) : 0.0f;
        const cv::Point &pt = targetPoints[static_cast<size_t>(i)];
        polypRef.at<float>(pt) = polypVal;
      }

      return polypRef;
    }

    cv::Mat boundaryWeightFusionAsymmetric(
        const cv::Mat &depthPolyp,
        const cv::Mat &depthIntestine,
        const cv::Mat &mask255,
        int influenceWidth,
        const std::string &mode,
        float gamma,
        float sigma,
        int k,
        cv::Mat &fusionWeight)
    {
      CV_Assert(depthPolyp.type() == CV_32FC1);
      CV_Assert(depthIntestine.type() == CV_32FC1);
      CV_Assert(mask255.type() == CV_8UC1);

      cv::Mat polypMask;
      cv::compare(mask255, 255, polypMask, cv::CMP_EQ);
      cv::Mat intestineMask;
      cv::compare(mask255, 0, intestineMask, cv::CMP_EQ);

      fusionWeight = cv::Mat::zeros(mask255.size(), CV_32FC1);
      fusionWeight.setTo(1.0f, polypMask);

      cv::Mat distOut;
      cv::distanceTransform(intestineMask, distOut, cv::DIST_L2, 5);

      const float infWidth = static_cast<float>(std::max(influenceWidth, 1));
      const float sig = std::max(sigma, 1e-6f);
      const float sig2 = 2.0f * sig * sig;
      const float gammaSafe = std::max(gamma, 1.0f);

      for (int y = 0; y < mask255.rows; ++y)
      {
        const uchar *intRow = intestineMask.ptr<uchar>(y);
        const float *distRow = distOut.ptr<float>(y);
        float *wRow = fusionWeight.ptr<float>(y);
        for (int x = 0; x < mask255.cols; ++x)
        {
          if (intRow[x] == 0)
          {
            continue;
          }

          float d = distRow[x];
          float w = 0.0f;
          if (mode == "linear")
          {
            w = (infWidth - d) / infWidth;
            w = std::min(1.0f, std::max(0.0f, w));
          }
          else if (mode == "exp")
          {
            w = std::exp(-d / sig);
          }
          else if (mode == "gaussian")
          {
            w = std::exp(-(d * d) / sig2);
          }
          else if (mode == "gamma")
          {
            float raw = (infWidth - d) / infWidth;
            raw = std::min(1.0f, std::max(0.0f, raw));
            w = std::pow(raw, gammaSafe);
          }
          else
          {
            w = 0.0f;
          }
          if (d > influenceWidth)
          {
            w = 0.0f;
          }
          wRow[x] = w;
        }
      }

      fusionWeight.setTo(1.0f, polypMask);

      cv::Mat influenceMask;
      cv::Mat wPositive;
      cv::compare(fusionWeight, 0.0f, wPositive, cv::CMP_GT);
      cv::bitwise_and(wPositive, intestineMask, influenceMask);

      cv::Mat polypRef = computePolypRefKnn(depthPolyp, mask255, influenceMask, k);

      cv::Mat fused = depthIntestine.clone();
      depthPolyp.copyTo(fused, polypMask);

      for (int y = 0; y < fused.rows; ++y)
      {
        const uchar *infRow = influenceMask.ptr<uchar>(y);
        const float *wRow = fusionWeight.ptr<float>(y);
        const float *intRow = depthIntestine.ptr<float>(y);
        const float *refRow = polypRef.ptr<float>(y);
        float *dstRow = fused.ptr<float>(y);
        for (int x = 0; x < fused.cols; ++x)
        {
          if (infRow[x] != 0)
          {
            float w = wRow[x];
            dstRow[x] = (1.0f - w) * intRow[x] + w * refRow[x];
          }
        }
      }

      return fused;
    }

    void saveFloatImageAsPng(const std::string &pngPath, const cv::Mat &mat)
    {
      if (mat.empty())
      {
        return;
      }

      cv::Mat floatMat = mat;
      if (floatMat.type() != CV_32FC1)
      {
        floatMat.convertTo(floatMat, CV_32FC1);
      }

      cv::Mat nanMask = (floatMat != floatMat);
      floatMat.setTo(0.0f, nanMask);

      double minVal = 0.0;
      double maxVal = 0.0;
      cv::minMaxLoc(floatMat, &minVal, &maxVal, nullptr, nullptr, ~nanMask);

      cv::Mat normalized8u;
      if (maxVal - minVal > 1e-6)
      {
        floatMat.convertTo(normalized8u, CV_8UC1, 255.0 / (maxVal - minVal),
                           -minVal * 255.0 / (maxVal - minVal));
      }
      else
      {
        floatMat.convertTo(normalized8u, CV_8UC1);
      }

      cv::imwrite(pngPath, normalized8u);
    }
  } // namespace

  Pipeline::Pipeline() = default;

  Pipeline::~Pipeline()
  {
    if (m_stream)
    {
      cudaStreamDestroy(m_stream);
      m_stream = nullptr;
    }
  }

  bool Pipeline::initialize(const PipelineConfig &config)
  {
    m_config = config;

    m_pranetEngine = std::make_unique<TrtEngine>();
    m_polypScaleEngine = std::make_unique<TrtEngine>();
    m_polypShiftEngine = std::make_unique<TrtEngine>();
    m_intScaleEngine = std::make_unique<TrtEngine>();
    m_intShiftEngine = std::make_unique<TrtEngine>();
    m_dv2Engine = std::make_unique<TrtEngine>();

    const std::string baseDir = config.modelsDir;

    if (!m_pranetEngine->loadEngine(baseDir + "/pranet.engine") || !m_pranetEngine->createContext())
    {
      return false;
    }
    if (!m_polypScaleEngine->loadEngine(baseDir + "/polyp_scale.engine") || !m_polypScaleEngine->createContext())
    {
      return false;
    }
    if (!m_polypShiftEngine->loadEngine(baseDir + "/polyp_shift.engine") || !m_polypShiftEngine->createContext())
    {
      return false;
    }
    if (!m_intScaleEngine->loadEngine(baseDir + "/int_scale.engine") || !m_intScaleEngine->createContext())
    {
      return false;
    }
    if (!m_intShiftEngine->loadEngine(baseDir + "/int_shift.engine") || !m_intShiftEngine->createContext())
    {
      return false;
    }
    if (!m_dv2Engine->loadEngine(baseDir + "/dv2.engine") || !m_dv2Engine->createContext())
    {
      return false;
    }

    m_normPolypScale = loadNormParams(baseDir + "/norm_polyp_scale.json");
    m_normPolypShift = loadNormParams(baseDir + "/norm_polyp_shift.json");
    m_normIntScale = loadNormParams(baseDir + "/norm_int_scale.json");
    m_normIntShift = loadNormParams(baseDir + "/norm_int_shift.json");

    if (!m_normPolypScale.valid || !m_normPolypShift.valid || !m_normIntScale.valid || !m_normIntShift.valid)
    {
      return false;
    }

    if (cudaStreamCreate(&m_stream) != cudaSuccess)
    {
      std::cerr << "Failed to create CUDA stream" << std::endl;
      return false;
    }

    m_initialized = true;
    return true;
  }

  PipelineResult Pipeline::run(const std::string &imagePath, const PipelineConfig &config)
  {
    PipelineResult result;
    if (!m_initialized)
    {
      result.errorMsg = "Pipeline is not initialized";
      return result;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // A) Read image and resize
    cv::Mat bgr = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (bgr.empty())
    {
      result.errorMsg = "Failed to read image: " + imagePath;
      return result;
    }

    result.origWidth = bgr.cols;
    result.origHeight = bgr.rows;

    cv::Mat rgb = bgrToRgb(bgr);
    cv::Mat rgb320 = resizeImage(rgb, 320, 320);
    cv::Mat rgb352 = resizeImage(rgb320, 352, 352);
    cv::Mat rgbDv2 = resizeImage(rgb, 336, 336);

    // B) PraNet segmentation
    cv::Mat prob352;
    if (!runPraNet(rgb320, prob352))
    {
      result.errorMsg = "PraNet inference failed";
      return result;
    }

    cv::Mat p8;
    prob352.convertTo(p8, CV_8UC1, 255.0);
    cv::Mat maskRaw(prob352.size(), CV_8UC1);
    for (int y = 0; y < p8.rows; ++y)
    {
      const uchar *srcRow = p8.ptr<uchar>(y);
      uchar *dstRow = maskRaw.ptr<uchar>(y);
      for (int x = 0; x < p8.cols; ++x)
      {
        dstRow[x] = (srcRow[x] >= config.maskThr) ? 255 : 0;
      }
    }

    MaskProcessParams maskParams;
    maskParams.minArea = 500;
    maskParams.keepLargest = true;
    maskParams.morph = true;
    cv::Mat polypMask = processMask(maskRaw, maskParams);
    cv::Mat intMask = invertMask(polypMask);

    result.maskEmpty = !hasForeground(polypMask);
    result.polypMask352 = polypMask.clone();

    // C) Build polyp_rgb_input
    cv::Mat polypRgbInput;
    if (config.polypCrop && hasForeground(polypMask))
    {
      polypRgbInput = cropAndResize(rgb352, polypMask, config.baseSize);
    }
    else
    {
      cv::Mat masked = applyMask(rgb352, polypMask);
      polypRgbInput = resizeImage(masked, config.baseSize, config.baseSize);
    }

    // D) Polyp scale
    float pScale = 0.0f;
    if (!runPolypScale(polypRgbInput, config.depthPoints, pScale))
    {
      result.errorMsg = "polyp_scale inference failed";
      return result;
    }

    // E) Polyp shift
    float pShift = 0.0f;
    if (!runPolypShift(polypRgbInput, config.depthPoints, pShift))
    {
      result.errorMsg = "polyp_shift inference failed";
      return result;
    }

    // F) Build int_rgb_input
    cv::Mat intRgbMasked = applyMask(rgb352, intMask);
    cv::Mat intRgbInput = resizeImage(intRgbMasked, config.baseSize, config.baseSize);

    // G) Int scale
    float iScale = 0.0f;
    if (!runIntScale(intRgbInput, pScale, pShift, iScale))
    {
      result.errorMsg = "int_scale inference failed";
      return result;
    }

    // H) Int shift
    float iShift = 0.0f;
    if (!runIntShift(intRgbInput, pScale, pShift, iShift))
    {
      result.errorMsg = "int_shift inference failed";
      return result;
    }

    // I) DV2
    cv::Mat relDepth352;
    if (!runDV2(rgbDv2, relDepth352))
    {
      result.errorMsg = "dv2 inference failed";
      return result;
    }

    result.relDepthFull352 = relDepth352.clone();

    // J) Depth restoration
    cv::Mat dPolyp = restoreRegion(relDepth352, polypMask, pScale, pShift);
    cv::Mat dInt = restoreRegion(relDepth352, intMask, iScale, iShift);

    cv::Mat dMetricFull;
    cv::Mat fusionWeight352;
    if (config.fusionEnable)
    {
      dMetricFull = boundaryWeightFusionAsymmetric(
          dPolyp, dInt, polypMask,
          config.fusionInfluenceWidth,
          config.fusionMode,
          config.fusionGamma,
          config.fusionSigma,
          config.fusionK,
          fusionWeight352);
    }
    else
    {
      dMetricFull = cv::Mat(relDepth352.size(), CV_32FC1, cv::Scalar(getNaN()));
      dPolyp.copyTo(dMetricFull, polypMask);
      dInt.copyTo(dMetricFull, intMask);
    }
    result.dMetricFull352 = dMetricFull.clone();

    // K) Resize depth and mask back to original size
    cv::Mat depthOrig;
    cv::resize(dMetricFull, depthOrig, cv::Size(result.origWidth, result.origHeight), 0, 0, cv::INTER_LINEAR);

    cv::Mat maskProb352;
    if (config.fusionEnable && !fusionWeight352.empty())
    {
      maskProb352 = fusionWeight352;
    }
    else
    {
      polypMask.convertTo(maskProb352, CV_32FC1, 1.0 / 255.0);
    }

    cv::Mat maskProbOrig;
    cv::resize(maskProb352, maskProbOrig, cv::Size(result.origWidth, result.origHeight), 0, 0, cv::INTER_LINEAR);

    // L) Calculate polyp size using scaled intrinsics
    float scaleX = static_cast<float>(result.origWidth) / static_cast<float>(dMetricFull.cols);
    float scaleY = static_cast<float>(result.origHeight) / static_cast<float>(dMetricFull.rows);
    float fxScaled = config.fx * scaleX;
    float fyScaled = config.fy * scaleY;

    result.fxScaled = fxScaled;
    result.fyScaled = fyScaled;

    PolypSizeResult sizeResult = calculatePolypSize(maskProbOrig, depthOrig, fxScaled, fyScaled, config.threshold);

    if (!sizeResult.valid)
    {
      result.errorMsg = "calculate_polyp_size failed (no valid contours or depth)";
      return result;
    }

    result.finalSizeMm = sizeResult.finalSizeMm;
    result.widthPx = sizeResult.widthPx;
    result.heightPx = sizeResult.heightPx;
    result.zCenterMm = sizeResult.zCenterMm;
    result.widthMm = sizeResult.widthMm;
    result.heightMm = sizeResult.heightMm;
    result.pScale = pScale;
    result.pShift = pShift;
    result.iScale = iScale;
    result.iShift = iShift;

    const auto t1 = std::chrono::steady_clock::now();
    result.elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    result.success = true;

    if (config.saveDebug)
    {
      saveDebugOutputs(polypMask, dMetricFull, relDepth352, config.debugDir);

      saveFloatImageAsPng(config.debugDir + "/mask_prob_orig.png", maskProbOrig);
      cv::Mat binaryMask(maskProbOrig.size(), CV_8UC1);
      for (int y = 0; y < maskProbOrig.rows; ++y)
      {
        const float *srcRow = maskProbOrig.ptr<float>(y);
        uchar *dstRow = binaryMask.ptr<uchar>(y);
        for (int x = 0; x < maskProbOrig.cols; ++x)
        {
          dstRow[x] = (srcRow[x] > config.threshold) ? 255 : 0;
        }
      }
      cv::imwrite(config.debugDir + "/binary_mask_orig.png", binaryMask);
    }

    return result;
  }

  bool Pipeline::runPraNet(const cv::Mat &rgb320, cv::Mat &prob352)
  {
    std::vector<float> input = preparePraNetInput(rgb320);

    auto inputs = m_pranetEngine->getInputBindings();
    auto outputs = m_pranetEngine->getOutputBindings();

    if (inputs.empty() || outputs.empty())
    {
      std::cerr << "PraNet bindings missing" << std::endl;
      return false;
    }

    // Binding index 0: input image (NCHW 1x3x320x320)
    if (!m_pranetEngine->setInput(inputs[0]->bindingIndex, input.data(), input.size() * sizeof(float), m_stream))
    {
      return false;
    }

    if (!m_pranetEngine->inferAsync(m_stream))
    {
      return false;
    }

    std::vector<float> sumLogits;
    int logitH = 320;
    int logitW = 320;

    for (size_t i = 0; i < outputs.size(); ++i)
    {
      const BindingInfo *binding = outputs[i];
      std::vector<float> out = readOutput(*m_pranetEngine, binding, m_stream);
      if (out.empty())
      {
        return false;
      }

      int curH = logitH;
      int curW = logitW;
      getOutputHW(*binding, 320, 320, curH, curW);

      if (sumLogits.empty())
      {
        sumLogits = out;
        logitH = curH;
        logitW = curW;
      }
      else
      {
        if (out.size() != sumLogits.size())
        {
          std::cerr << "PraNet output size mismatch" << std::endl;
          return false;
        }
        for (size_t k = 0; k < out.size(); ++k)
        {
          sumLogits[k] += out[k];
        }
      }
    }

    m_pranetEngine->synchronize(m_stream);

    prob352 = logitsToProb(sumLogits, logitH, logitW, 352, 352);
    return true;
  }

  bool Pipeline::runPolypScale(const cv::Mat &polypRgb, const float *depthPoints, float &scale)
  {
    std::vector<float> imgTensor = prepareDepthInput(polypRgb);
    float depthInput[3] = {depthPoints[0], depthPoints[1], depthPoints[2]};

    auto inputs = m_polypScaleEngine->getInputBindings();
    auto outputs = m_polypScaleEngine->getOutputBindings();
    if (inputs.size() < 2 || outputs.empty())
    {
      std::cerr << "polyp_scale bindings missing" << std::endl;
      return false;
    }

    // Binding index 0: image tensor, index 1: depth points (1x3)
    if (!m_polypScaleEngine->setInput(inputs[0]->bindingIndex, imgTensor.data(), imgTensor.size() * sizeof(float), m_stream))
    {
      return false;
    }
    if (!m_polypScaleEngine->setInput(inputs[1]->bindingIndex, depthInput, sizeof(depthInput), m_stream))
    {
      return false;
    }

    if (!m_polypScaleEngine->inferAsync(m_stream))
    {
      return false;
    }

    std::vector<float> out = readOutput(*m_polypScaleEngine, outputs[0], m_stream);
    m_polypScaleEngine->synchronize(m_stream);
    float zScale = 0.0f;
    if (!extractSingleValue(out, zScale))
    {
      return false;
    }
    scale = zScale * m_normPolypScale.std + m_normPolypScale.mean;
    return true;
  }

  bool Pipeline::runPolypShift(const cv::Mat &polypRgb, const float *depthPoints, float &shift)
  {
    std::vector<float> imgTensor = prepareDepthInput(polypRgb);
    float depthInput[3] = {depthPoints[0], depthPoints[1], depthPoints[2]};

    auto inputs = m_polypShiftEngine->getInputBindings();
    auto outputs = m_polypShiftEngine->getOutputBindings();
    if (inputs.size() < 2 || outputs.empty())
    {
      std::cerr << "polyp_shift bindings missing" << std::endl;
      return false;
    }

    // Binding index 0: image tensor, index 1: depth points (1x3)
    if (!m_polypShiftEngine->setInput(inputs[0]->bindingIndex, imgTensor.data(), imgTensor.size() * sizeof(float), m_stream))
    {
      return false;
    }
    if (!m_polypShiftEngine->setInput(inputs[1]->bindingIndex, depthInput, sizeof(depthInput), m_stream))
    {
      return false;
    }

    if (!m_polypShiftEngine->inferAsync(m_stream))
    {
      return false;
    }

    std::vector<float> out = readOutput(*m_polypShiftEngine, outputs[0], m_stream);
    m_polypShiftEngine->synchronize(m_stream);
    float zShift = 0.0f;
    if (!extractSingleValue(out, zShift))
    {
      return false;
    }
    shift = zShift * m_normPolypShift.std + m_normPolypShift.mean;
    return true;
  }

  bool Pipeline::runIntScale(const cv::Mat &intRgb, float pScale, float pShift, float &scale)
  {
    std::vector<float> imgTensor = prepareDepthInput(intRgb);
    float scalars[2] = {pScale, pShift};

    auto inputs = m_intScaleEngine->getInputBindings();
    auto outputs = m_intScaleEngine->getOutputBindings();
    if (inputs.size() < 2 || outputs.empty())
    {
      std::cerr << "int_scale bindings missing" << std::endl;
      return false;
    }

    // Binding index 0: image tensor, index 1: scalars (1x2)
    if (!m_intScaleEngine->setInput(inputs[0]->bindingIndex, imgTensor.data(), imgTensor.size() * sizeof(float), m_stream))
    {
      return false;
    }
    if (!m_intScaleEngine->setInput(inputs[1]->bindingIndex, scalars, sizeof(scalars), m_stream))
    {
      return false;
    }

    if (!m_intScaleEngine->inferAsync(m_stream))
    {
      return false;
    }

    std::vector<float> out = readOutput(*m_intScaleEngine, outputs[0], m_stream);
    m_intScaleEngine->synchronize(m_stream);
    float zScale = 0.0f;
    if (!extractSingleValue(out, zScale))
    {
      return false;
    }
    scale = zScale * m_normIntScale.std + m_normIntScale.mean;
    return true;
  }

  bool Pipeline::runIntShift(const cv::Mat &intRgb, float pScale, float pShift, float &shift)
  {
    std::vector<float> imgTensor = prepareDepthInput(intRgb);
    float scalars[2] = {pScale, pShift};

    auto inputs = m_intShiftEngine->getInputBindings();
    auto outputs = m_intShiftEngine->getOutputBindings();
    if (inputs.size() < 2 || outputs.empty())
    {
      std::cerr << "int_shift bindings missing" << std::endl;
      return false;
    }

    // Binding index 0: image tensor, index 1: scalars (1x2)
    if (!m_intShiftEngine->setInput(inputs[0]->bindingIndex, imgTensor.data(), imgTensor.size() * sizeof(float), m_stream))
    {
      return false;
    }
    if (!m_intShiftEngine->setInput(inputs[1]->bindingIndex, scalars, sizeof(scalars), m_stream))
    {
      return false;
    }

    if (!m_intShiftEngine->inferAsync(m_stream))
    {
      return false;
    }

    std::vector<float> out = readOutput(*m_intShiftEngine, outputs[0], m_stream);
    m_intShiftEngine->synchronize(m_stream);
    float zShift = 0.0f;
    if (!extractSingleValue(out, zShift))
    {
      return false;
    }
    shift = zShift * m_normIntShift.std + m_normIntShift.mean;
    return true;
  }

  bool Pipeline::runDV2(const cv::Mat &rgb336, cv::Mat &relDepth352)
  {
    std::vector<float> input = prepareDepthInput(rgb336);

    auto inputs = m_dv2Engine->getInputBindings();
    auto outputs = m_dv2Engine->getOutputBindings();
    if (inputs.empty() || outputs.empty())
    {
      std::cerr << "dv2 bindings missing" << std::endl;
      return false;
    }

    // Binding index 0: image tensor (NCHW 1x3x336x336)
    if (!m_dv2Engine->setInput(inputs[0]->bindingIndex, input.data(), input.size() * sizeof(float), m_stream))
    {
      return false;
    }

    if (!m_dv2Engine->inferAsync(m_stream))
    {
      return false;
    }

    std::vector<float> out = readOutput(*m_dv2Engine, outputs[0], m_stream);
    m_dv2Engine->synchronize(m_stream);
    if (out.empty())
    {
      return false;
    }

    int h = 336;
    int w = 336;
    getOutputHW(*outputs[0], 336, 336, h, w);

    cv::Mat relDepth(h, w, CV_32FC1);
    std::memcpy(relDepth.data, out.data(), out.size() * sizeof(float));

    if (h != 352 || w != 352)
    {
      cv::resize(relDepth, relDepth352, cv::Size(352, 352), 0, 0, cv::INTER_LINEAR);
    }
    else
    {
      relDepth352 = relDepth;
    }

    return true;
  }

  cv::Mat Pipeline::restoreDepth(const cv::Mat &relDepth, const cv::Mat &polypMask,
                                 const cv::Mat &intMask, float pScale, float pShift,
                                 float iScale, float iShift)
  {
    cv::Mat dPolyp = restoreRegion(relDepth, polypMask, pScale, pShift);
    cv::Mat dInt = restoreRegion(relDepth, intMask, iScale, iShift);

    cv::Mat fused(relDepth.size(), CV_32FC1, cv::Scalar(getNaN()));
    for (int y = 0; y < relDepth.rows; ++y)
    {
      const float *polypRow = dPolyp.ptr<float>(y);
      const float *intRow = dInt.ptr<float>(y);
      const uchar *polypMaskRow = polypMask.ptr<uchar>(y);
      const uchar *intMaskRow = intMask.ptr<uchar>(y);
      float *dstRow = fused.ptr<float>(y);
      for (int x = 0; x < relDepth.cols; ++x)
      {
        if (polypMaskRow[x] == 255)
        {
          dstRow[x] = polypRow[x];
        }
        else if (intMaskRow[x] == 255)
        {
          dstRow[x] = intRow[x];
        }
      }
    }

    return fused;
  }

  void Pipeline::saveDebugOutputs(const cv::Mat &polypMask, const cv::Mat &dMetric,
                                  const cv::Mat &relDepth, const std::string &debugDir)
  {
    std::filesystem::create_directories(debugDir);

    cv::imwrite(debugDir + "/polyp_mask_352.png", polypMask);

    if (!dMetric.empty())
    {
      saveFloatImageAsPng(debugDir + "/d_metric_full_352.png", dMetric);
    }

    if (!relDepth.empty())
    {
      saveFloatImageAsPng(debugDir + "/rel_depth_full_352.png", relDepth);
    }
  }

} // namespace endodepth
