#include "PolypSize.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <iostream>

namespace endodepth
{

  float getMedianDepth(const cv::Mat &depthMm, const cv::Mat &mask)
  {
    CV_Assert(depthMm.type() == CV_32FC1);
    CV_Assert(mask.type() == CV_8UC1);
    CV_Assert(depthMm.size() == mask.size());

    std::vector<float> validValues;
    validValues.reserve(1000);

    for (int y = 0; y < depthMm.rows; ++y)
    {
      const float *depthRow = depthMm.ptr<float>(y);
      const uchar *maskRow = mask.ptr<uchar>(y);

      for (int x = 0; x < depthMm.cols; ++x)
      {
        if (maskRow[x] == 255)
        {
          float v = depthRow[x];
          if (isValidDepth(v))
          {
            validValues.push_back(v);
          }
        }
      }
    }

    if (validValues.empty())
    {
      return -1.0f;
    }

    // Sort and get median
    std::sort(validValues.begin(), validValues.end());
    size_t mid = validValues.size() / 2;

    if (validValues.size() % 2 == 0)
    {
      return (validValues[mid - 1] + validValues[mid]) / 2.0f;
    }
    else
    {
      return validValues[mid];
    }
  }

  PolypSizeResult calculatePolypSize(
      const cv::Mat &maskProb,
      const cv::Mat &depthMeters,
      float fx,
      float fy,
      float threshold)
  {
    PolypSizeResult result;

    // Validate inputs
    if (maskProb.empty() || depthMeters.empty())
    {
      std::cerr << "calculatePolypSize: Empty input" << std::endl;
      return result;
    }

    CV_Assert(maskProb.type() == CV_32FC1);
    CV_Assert(depthMeters.type() == CV_32FC1);

    // Ensure same size
    cv::Mat maskProbResized = maskProb;
    cv::Mat depthResized = depthMeters;

    if (maskProb.size() != depthMeters.size())
    {
      cv::resize(maskProb, maskProbResized, depthMeters.size(), 0, 0, cv::INTER_LINEAR);
    }

    // Step 1: Binary threshold
    // binary_mask = mask_prob_orig > threshold -> uint8 0/255
    cv::Mat binaryMask(maskProbResized.size(), CV_8UC1);
    for (int y = 0; y < maskProbResized.rows; ++y)
    {
      const float *srcRow = maskProbResized.ptr<float>(y);
      uchar *dstRow = binaryMask.ptr<uchar>(y);
      for (int x = 0; x < maskProbResized.cols; ++x)
      {
        dstRow[x] = (srcRow[x] > threshold) ? 255 : 0;
      }
    }

    // Step 2: Convert depth to mm
    // depth_map_mm = depth_map_meters_orig * 1000
    cv::Mat depthMm = depthResized * 1000.0f;

    // Step 3: Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binaryMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty())
    {
      std::cerr << "calculatePolypSize: No contours found" << std::endl;
      return result;
    }

    // Step 4: Find largest contour
    size_t largestIdx = 0;
    double largestArea = 0;
    for (size_t i = 0; i < contours.size(); ++i)
    {
      double area = cv::contourArea(contours[i]);
      if (area > largestArea)
      {
        largestArea = area;
        largestIdx = i;
      }
    }

    const std::vector<cv::Point> &largestContour = contours[largestIdx];

    // Step 5: Get minAreaRect
    cv::RotatedRect rect = cv::minAreaRect(largestContour);

    float widthPx = rect.size.width;
    float heightPx = rect.size.height;
    cv::Point2f center = rect.center;

    result.widthPx = widthPx;
    result.heightPx = heightPx;
    result.center = center;
    result.angle = rect.angle;

    // Step 6: Get z_center_mm at center point
    int cx = static_cast<int>(std::round(center.x));
    int cy = static_cast<int>(std::round(center.y));

    // Clamp to valid range
    cx = std::max(0, std::min(cx, depthMm.cols - 1));
    cy = std::max(0, std::min(cy, depthMm.rows - 1));

    float zCenterMm = depthMm.at<float>(cy, cx);

    // Fallback: if NaN or <= 0, use median depth in mask region
    if (!isValidDepth(zCenterMm))
    {
      std::cout << "calculatePolypSize: Center depth invalid, using median fallback" << std::endl;
      zCenterMm = getMedianDepth(depthMm, binaryMask);

      if (zCenterMm < 0)
      {
        std::cerr << "calculatePolypSize: No valid depth values in mask" << std::endl;
        return result;
      }
    }

    result.zCenterMm = zCenterMm;

    // Step 7: Calculate real size
    // real_width_mm = width_px * z_center_mm / fx
    // real_height_mm = height_px * z_center_mm / fy
    float realWidthMm = widthPx * zCenterMm / fx;
    float realHeightMm = heightPx * zCenterMm / fy;

    result.widthMm = realWidthMm;
    result.heightMm = realHeightMm;

    // Step 8: final_size_mm = max(real_width_mm, real_height_mm)
    result.finalSizeMm = std::max(realWidthMm, realHeightMm);
    result.valid = true;

    std::cout << "==== Polyp Size Result ====" << std::endl;
    std::cout << "1) Pixel size: " << widthPx << " x " << heightPx << " pixels" << std::endl;
    std::cout << "2) Polyp depth (Z): " << zCenterMm << " mm" << std::endl;
    std::cout << "3) Real width: " << realWidthMm << " mm" << std::endl;
    std::cout << "4) Real height: " << realHeightMm << " mm" << std::endl;
    std::cout << "Final size: " << result.finalSizeMm << " mm" << std::endl;

    return result;
  }

} // namespace endodepth
