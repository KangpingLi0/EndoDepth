#include "ImagePreprocess.h"
#include <cmath>

namespace endodepth
{

  cv::Mat bgrToRgb(const cv::Mat &bgr)
  {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return rgb;
  }

  cv::Mat resizeImage(const cv::Mat &src, int width, int height)
  {
    cv::Mat dst;
    cv::resize(src, dst, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
    return dst;
  }

  void rgbToNCHW(const cv::Mat &rgb, float *output, bool applyImageNet)
  {
    CV_Assert(rgb.type() == CV_8UC3);

    const int H = rgb.rows;
    const int W = rgb.cols;
    const int channelSize = H * W;

    // Pointers to each channel in output (NCHW: [1, 3, H, W])
    float *rChannel = output;
    float *gChannel = output + channelSize;
    float *bChannel = output + 2 * channelSize;

    for (int y = 0; y < H; ++y)
    {
      const uchar *row = rgb.ptr<uchar>(y);
      for (int x = 0; x < W; ++x)
      {
        int idx = y * W + x;
        float r = row[x * 3 + 0] / 255.0f;
        float g = row[x * 3 + 1] / 255.0f;
        float b = row[x * 3 + 2] / 255.0f;

        if (applyImageNet)
        {
          // ImageNet normalization: (x - mean) / std
          r = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
          g = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
          b = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
        }

        rChannel[idx] = r;
        gChannel[idx] = g;
        bChannel[idx] = b;
      }
    }
  }

  std::vector<float> preparePraNetInput(const cv::Mat &rgb)
  {
    CV_Assert(rgb.type() == CV_8UC3);

    const int H = rgb.rows;
    const int W = rgb.cols;
    std::vector<float> output(1 * 3 * H * W);

    rgbToNCHW(rgb, output.data(), true); // Apply ImageNet normalization

    return output;
  }

  std::vector<float> prepareDepthInput(const cv::Mat &rgb)
  {
    CV_Assert(rgb.type() == CV_8UC3);

    const int H = rgb.rows;
    const int W = rgb.cols;
    std::vector<float> output(1 * 3 * H * W);

    rgbToNCHW(rgb, output.data(), false); // No ImageNet normalization

    return output;
  }

  void applySigmoid(float *data, size_t size)
  {
    for (size_t i = 0; i < size; ++i)
    {
      data[i] = 1.0f / (1.0f + std::exp(-data[i]));
    }
  }

  cv::Mat logitsToProb(const std::vector<float> &logits, int srcH, int srcW, int dstH, int dstW)
  {
    // Create Mat from logits
    cv::Mat logitMat(srcH, srcW, CV_32FC1);
    std::memcpy(logitMat.data, logits.data(), logits.size() * sizeof(float));

    // Resize to destination size
    cv::Mat resized;
    cv::resize(logitMat, resized, cv::Size(dstW, dstH), 0, 0, cv::INTER_LINEAR);

    // Apply sigmoid
    cv::Mat prob(dstH, dstW, CV_32FC1);
    for (int y = 0; y < dstH; ++y)
    {
      float *srcRow = resized.ptr<float>(y);
      float *dstRow = prob.ptr<float>(y);
      for (int x = 0; x < dstW; ++x)
      {
        dstRow[x] = 1.0f / (1.0f + std::exp(-srcRow[x]));
      }
    }

    return prob;
  }

  cv::Mat cropAndResize(const cv::Mat &image, const cv::Mat &mask, int targetSize)
  {
    // Find bounding box of mask
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);

    if (points.empty())
    {
      // No mask, return resized original
      return resizeImage(image, targetSize, targetSize);
    }

    cv::Rect bbox = cv::boundingRect(points);

    // Crop and resize
    cv::Mat cropped = image(bbox).clone();
    return resizeImage(cropped, targetSize, targetSize);
  }

  cv::Mat applyMask(const cv::Mat &rgb, const cv::Mat &mask)
  {
    CV_Assert(rgb.type() == CV_8UC3);
    CV_Assert(mask.type() == CV_8UC1);
    CV_Assert(rgb.size() == mask.size());

    cv::Mat result;
    cv::Mat mask3ch;
    cv::merge(std::vector<cv::Mat>{mask, mask, mask}, mask3ch);
    cv::bitwise_and(rgb, mask3ch, result);

    return result;
  }

} // namespace endodepth
