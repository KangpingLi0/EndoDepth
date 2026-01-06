#include "MaskPostprocess.h"
#include <algorithm>

namespace endodepth
{

  cv::Mat processMask(const cv::Mat &mask, const MaskProcessParams &params)
  {
    CV_Assert(mask.type() == CV_8UC1);

    cv::Mat result = mask.clone();

    // Connected component analysis
    cv::Mat labels, stats, centroids;
    int numLabels = cv::connectedComponentsWithStats(result, labels, stats, centroids);

    if (numLabels <= 1)
    {
      // No foreground components
      return cv::Mat::zeros(mask.size(), CV_8UC1);
    }

    // Find areas of each component (skip background label 0)
    std::vector<std::pair<int, int>> componentAreas; // (label, area)
    for (int i = 1; i < numLabels; ++i)
    {
      int area = stats.at<int>(i, cv::CC_STAT_AREA);
      if (area >= params.minArea)
      {
        componentAreas.push_back({i, area});
      }
    }

    if (componentAreas.empty())
    {
      // All components are too small
      return cv::Mat::zeros(mask.size(), CV_8UC1);
    }

    // Create output mask
    result = cv::Mat::zeros(mask.size(), CV_8UC1);

    if (params.keepLargest)
    {
      // Keep only the largest component
      auto maxIt = std::max_element(componentAreas.begin(), componentAreas.end(),
                                    [](const auto &a, const auto &b)
                                    { return a.second < b.second; });

      int largestLabel = maxIt->first;
      result.setTo(255, labels == largestLabel);
    }
    else
    {
      // Keep all components >= minArea
      for (const auto &[label, area] : componentAreas)
      {
        result.setTo(255, labels == label);
      }
    }

    // Apply morphological operations
    if (params.morph && params.morphKernelSize > 0)
    {
      cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                                 cv::Size(params.morphKernelSize, params.morphKernelSize));

      // Close operation (dilate then erode) - fills small holes
      cv::morphologyEx(result, result, cv::MORPH_CLOSE, kernel,
                       cv::Point(-1, -1), params.morphIterations);

      // Open operation (erode then dilate) - removes small noise
      cv::morphologyEx(result, result, cv::MORPH_OPEN, kernel,
                       cv::Point(-1, -1), params.morphIterations);
    }

    // Ensure output is strictly 0 or 255
    cv::threshold(result, result, 127, 255, cv::THRESH_BINARY);

    return result;
  }

  cv::Mat probToMask(const cv::Mat &prob, float threshold, int scale)
  {
    CV_Assert(prob.type() == CV_32FC1);

    cv::Mat mask(prob.size(), CV_8UC1);

    for (int y = 0; y < prob.rows; ++y)
    {
      const float *srcRow = prob.ptr<float>(y);
      uchar *dstRow = mask.ptr<uchar>(y);
      for (int x = 0; x < prob.cols; ++x)
      {
        dstRow[x] = (srcRow[x] > threshold) ? static_cast<uchar>(scale) : 0;
      }
    }

    return mask;
  }

  cv::Mat invertMask(const cv::Mat &mask)
  {
    CV_Assert(mask.type() == CV_8UC1);

    cv::Mat inverted;
    cv::bitwise_not(mask, inverted);

    return inverted;
  }

  bool isMaskEmpty(const cv::Mat &mask)
  {
    CV_Assert(mask.type() == CV_8UC1);
    return cv::countNonZero(mask) == 0;
  }

  int getMaskArea(const cv::Mat &mask)
  {
    CV_Assert(mask.type() == CV_8UC1);
    return cv::countNonZero(mask);
  }

} // namespace endodepth
