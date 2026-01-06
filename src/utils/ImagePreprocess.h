#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

namespace endodepth
{

  /**
   * @brief ImageNet normalization constants
   */
  constexpr float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
  constexpr float IMAGENET_STD[3] = {0.229f, 0.224f, 0.225f};

  /**
   * @brief Convert BGR cv::Mat to RGB
   * @param bgr Input BGR image
   * @return RGB image
   */
  cv::Mat bgrToRgb(const cv::Mat &bgr);

  /**
   * @brief Resize image with INTER_LINEAR interpolation
   * @param src Source image
   * @param width Target width
   * @param height Target height
   * @return Resized image
   */
  cv::Mat resizeImage(const cv::Mat &src, int width, int height);

  /**
   * @brief Convert RGB uint8 image to NCHW float32 tensor (0-1 normalized)
   *
   * @param rgb RGB uint8 image (HWC)
   * @param output Output buffer (must be pre-allocated: 1 * 3 * H * W floats)
   * @param applyImageNet If true, apply ImageNet normalization
   */
  void rgbToNCHW(const cv::Mat &rgb, float *output, bool applyImageNet = false);

  /**
   * @brief Prepare image tensor for PraNet: /255 + ImageNet normalize + NCHW
   *
   * @param rgb RGB uint8 image
   * @return Float tensor in NCHW format [1, 3, H, W]
   */
  std::vector<float> preparePraNetInput(const cv::Mat &rgb);

  /**
   * @brief Prepare image tensor for depth/scale/shift networks: /255 + NCHW (no ImageNet)
   *
   * @param rgb RGB uint8 image
   * @return Float tensor in NCHW format [1, 3, H, W]
   */
  std::vector<float> prepareDepthInput(const cv::Mat &rgb);

  /**
   * @brief Apply sigmoid function to array
   * @param data Input/output array
   * @param size Array size
   */
  void applySigmoid(float *data, size_t size);

  /**
   * @brief Convert logits to probability map with sigmoid and resize
   *
   * @param logits Raw logits from network (may be multiple outputs to sum)
   * @param srcH Source height
   * @param srcW Source width
   * @param dstH Destination height
   * @param dstW Destination width
   * @return Probability map [0,1] float32 at destination size
   */
  cv::Mat logitsToProb(const std::vector<float> &logits, int srcH, int srcW, int dstH, int dstW);

  /**
   * @brief Crop region from image based on mask bounding box and resize
   *
   * @param image Source image
   * @param mask Binary mask (255 for foreground)
   * @param targetSize Target size after resize
   * @return Cropped and resized image
   */
  cv::Mat cropAndResize(const cv::Mat &image, const cv::Mat &mask, int targetSize);

  /**
   * @brief Apply mask to RGB image (bitwise AND with 3-channel mask)
   *
   * @param rgb RGB image
   * @param mask Single channel mask (0 or 255)
   * @return Masked RGB image
   */
  cv::Mat applyMask(const cv::Mat &rgb, const cv::Mat &mask);

} // namespace endodepth
