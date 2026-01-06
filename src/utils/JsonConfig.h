#pragma once

#include <string>

namespace endodepth
{

  /**
   * @brief Normalization parameters loaded from JSON
   */
  struct NormParams
  {
    float mean = 0.0f;
    float std = 1.0f;
    bool valid = false;
  };

  /**
   * @brief Load normalization parameters from JSON file
   *
   * Expected JSON format:
   * {
   *   "mean": 0.123,
   *   "std": 0.456
   * }
   *
   * @param jsonPath Path to JSON file
   * @return NormParams with valid=true if successful
   */
  NormParams loadNormParams(const std::string &jsonPath);

} // namespace endodepth
