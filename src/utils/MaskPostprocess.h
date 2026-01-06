#pragma once

#include <opencv2/opencv.hpp>

namespace endodepth
{

  /**
   * @brief Parameters for mask post-processing
   */
  struct MaskProcessParams
  {
    int minArea = 500;       // Minimum connected component area
    bool keepLargest = true; // Keep only the largest component
    bool morph = true;       // Apply morphological operations
    int morphKernelSize = 5; // Morphological kernel size
    int morphIterations = 2; // Number of morphological iterations
  };

  /**
   * @brief Process binary mask: remove small components, keep largest, apply morphology
   *
   * @param mask Input mask (0 or 255)
   * @param params Processing parameters
   * @return Processed mask (0 or 255)
   */
  cv::Mat processMask(const cv::Mat &mask, const MaskProcessParams &params);

  /**
   * @brief Convert probability map to binary mask with threshold
   *
   * @param prob Probability map [0,1] float32
   * @param threshold Threshold for binarization
   * @param scale Scale factor (255 for uint8)
   * @return Binary mask (0 or scale) uint8
   */
  cv::Mat probToMask(const cv::Mat &prob, float threshold = 0.5f, int scale = 255);

  /**
   * @brief Invert binary mask
   *
   * @param mask Input mask (0 or 255)
   * @return Inverted mask (255 or 0)
   */
  cv::Mat invertMask(const cv::Mat &mask);

  /**
   * @brief Check if mask is empty (all zeros)
   *
   * @param mask Binary mask
   * @return true if mask has no foreground pixels
   */
  bool isMaskEmpty(const cv::Mat &mask);

  /**
   * @brief Get area of foreground pixels in mask
   *
   * @param mask Binary mask (0 or 255)
   * @return Number of foreground pixels
   */
  int getMaskArea(const cv::Mat &mask);

} // namespace endodepth
