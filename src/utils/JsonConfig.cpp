#include "JsonConfig.h"
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>

namespace endodepth
{

  NormParams loadNormParams(const std::string &jsonPath)
  {
    NormParams params;

    std::ifstream file(jsonPath);
    if (!file.is_open())
    {
      std::cerr << "Failed to open JSON file: " << jsonPath << std::endl;
      return params;
    }

    // Read entire file
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    file.close();

    // Simple JSON parsing for {"mean": X, "std": Y}
    // Using regex for simplicity (no external JSON library dependency)
    std::regex meanRegex(R"("mean"\s*:\s*(-?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))");
    std::regex stdRegex(R"("std"\s*:\s*(-?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))");

    std::smatch match;

    bool hasMean = false;
    bool hasStd = false;

    if (std::regex_search(content, match, meanRegex) && match.size() > 1)
    {
      try
      {
        params.mean = std::stof(match[1].str());
        hasMean = true;
      }
      catch (...)
      {
        std::cerr << "Failed to parse mean value in: " << jsonPath << std::endl;
      }
    }

    if (std::regex_search(content, match, stdRegex) && match.size() > 1)
    {
      try
      {
        params.std = std::stof(match[1].str());
        hasStd = true;
      }
      catch (...)
      {
        std::cerr << "Failed to parse std value in: " << jsonPath << std::endl;
      }
    }

    if (hasMean && hasStd)
    {
      params.valid = true;
      std::cout << "Loaded norm params from " << jsonPath
                << ": mean=" << params.mean << ", std=" << params.std << std::endl;
    }
    else
    {
      std::cerr << "Missing mean or std in JSON: " << jsonPath << std::endl;
    }

    return params;
  }

} // namespace endodepth
