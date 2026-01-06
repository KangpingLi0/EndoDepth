#pragma once

#include <opencv2/opencv.hpp>

namespace endodepth
{

  /**
   * @brief Result of polyp size calculation
   */
  struct PolypSizeResult
  {
    bool valid = false;
    float finalSizeMm = 0.0f;
    float widthMm = 0.0f;
    float heightMm = 0.0f;
    float zCenterMm = 0.0f;
    float widthPx = 0.0f;
    float heightPx = 0.0f;
    cv::Point2f center;
    float angle = 0.0f;
  };

  /**
   * @brief Calculate polyp size from mask and depth map
   *
   * Implements the Python calculate_polyp_size function:
   * 1. Binary threshold mask
   * 2. Find contours (external)
   * 3. Get largest contour minAreaRect
   * 4. Get center depth (or median fallback)
   * 5. Calculate real size using camera intrinsics
   *
   * @param maskProb Probability mask [0,1] float32 at original resolution
   * @param depthMeters Depth map in meters (float32) at original resolution
   * @param fx Camera focal length x (pixels)
   * @param fy Camera focal length y (pixels)
   * @param threshold Threshold for mask binarization (default 0.5)
   * @return PolypSizeResult with calculated size
   */
  PolypSizeResult calculatePolypSize(
      const cv::Mat &maskProb,
      const cv::Mat &depthMeters,
      float fx,
      float fy,
      float threshold = 0.5f);

  /**
   * @brief Get median value from depth map within mask
   *
   * @param depthMm Depth map in mm
   * @param mask Binary mask (255 for valid regions)
   * @return Median depth value, or -1 if no valid values
   */
  float getMedianDepth(const cv::Mat &depthMm, const cv::Mat &mask);

  /**
   * @brief Check if value is NaN
   */
  inline bool isNaN(float v) { return v != v; }

  /**
   * @brief Check if value is valid (not NaN and > 0)
   */
  inline bool isValidDepth(float v) { return !isNaN(v) && v > 0.0f; }

} // namespace endodepth
