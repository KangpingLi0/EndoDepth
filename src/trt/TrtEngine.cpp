#include "TrtEngine.h"
#include <cuda_fp16.h>
#include <fstream>
#include <iostream>
#include <cstring>

namespace endodepth
{

  void TrtLogger::log(Severity severity, const char *msg) noexcept
  {
    if (severity == Severity::kERROR || severity == Severity::kINTERNAL_ERROR)
    {
      std::cerr << "[TRT ERROR] " << msg << std::endl;
    }
    else if (m_verbose && severity == Severity::kWARNING)
    {
      std::cerr << "[TRT WARNING] " << msg << std::endl;
    }
    else if (m_verbose && severity == Severity::kINFO)
    {
      std::cout << "[TRT INFO] " << msg << std::endl;
    }
  }

  TrtEngine::TrtEngine() = default;

  TrtEngine::~TrtEngine()
  {
    freeBuffers();
  }

  bool TrtEngine::loadEngine(const std::string &enginePath)
  {
    // Read engine file
    std::ifstream file(enginePath, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
      std::cerr << "Failed to open engine file: " << enginePath << std::endl;
      return false;
    }

    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> engineData(fileSize);
    if (!file.read(engineData.data(), fileSize))
    {
      std::cerr << "Failed to read engine file: " << enginePath << std::endl;
      return false;
    }
    file.close();

    // Create runtime and deserialize engine
    m_runtime.reset(nvinfer1::createInferRuntime(m_logger));
    if (!m_runtime)
    {
      std::cerr << "Failed to create TensorRT runtime" << std::endl;
      return false;
    }

    m_engine.reset(m_runtime->deserializeCudaEngine(engineData.data(), fileSize));
    if (!m_engine)
    {
      std::cerr << "Failed to deserialize engine: " << enginePath << std::endl;
      return false;
    }

    // Parse bindings
    m_bindings.clear();
    m_nameToIndex.clear();

    int numBindings = m_engine->getNbIOTensors();
    for (int i = 0; i < numBindings; ++i)
    {
      const char *name = m_engine->getIOTensorName(i);
      BindingInfo info;
      info.name = name;
      info.dims = m_engine->getTensorShape(name);
      info.dataType = m_engine->getTensorDataType(name);
      info.isInput = (m_engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT);
      info.bindingIndex = i;
      info.byteSize = calculateBindingSize(info.dims, info.dataType);

      m_bindings.push_back(info);
      m_nameToIndex[info.name] = i;
    }

    std::cout << "Loaded engine: " << enginePath << " with " << numBindings << " bindings" << std::endl;
    return true;
  }

  bool TrtEngine::createContext()
  {
    if (!m_engine)
    {
      std::cerr << "Engine not loaded" << std::endl;
      return false;
    }

    m_context.reset(m_engine->createExecutionContext());
    if (!m_context)
    {
      std::cerr << "Failed to create execution context" << std::endl;
      return false;
    }

    // Allocate device buffers
    return allocateBuffers();
  }

  size_t TrtEngine::calculateBindingSize(const nvinfer1::Dims &dims, nvinfer1::DataType dtype) const
  {
    size_t size = 1;
    for (int i = 0; i < dims.nbDims; ++i)
    {
      // Handle dynamic dimensions (-1) as 1 for now
      size *= (dims.d[i] > 0) ? dims.d[i] : 1;
    }

    switch (dtype)
    {
    case nvinfer1::DataType::kFLOAT:
      size *= sizeof(float);
      break;
    case nvinfer1::DataType::kHALF:
      size *= sizeof(uint16_t);
      break;
    case nvinfer1::DataType::kINT8:
      size *= sizeof(int8_t);
      break;
    case nvinfer1::DataType::kINT32:
      size *= sizeof(int32_t);
      break;
    default:
      break;
    }
    return size;
  }

  bool TrtEngine::allocateBuffers()
  {
    freeBuffers();

    m_deviceBuffers.resize(m_bindings.size(), nullptr);
    m_hostBuffers.resize(m_bindings.size(), nullptr);

    for (size_t i = 0; i < m_bindings.size(); ++i)
    {
      const auto &binding = m_bindings[i];

      // Allocate device buffer
      cudaError_t err = cudaMalloc(&m_deviceBuffers[i], binding.byteSize);
      if (err != cudaSuccess)
      {
        std::cerr << "Failed to allocate device buffer for " << binding.name
                  << ": " << cudaGetErrorString(err) << std::endl;
        return false;
      }

      // Set tensor address in context
      if (!m_context->setTensorAddress(binding.name.c_str(), m_deviceBuffers[i]))
      {
        std::cerr << "Failed to set tensor address for " << binding.name << std::endl;
        return false;
      }
    }

    return true;
  }

  void TrtEngine::freeBuffers()
  {
    for (auto &buf : m_deviceBuffers)
    {
      if (buf)
      {
        cudaFree(buf);
        buf = nullptr;
      }
    }
    for (auto &buf : m_hostBuffers)
    {
      if (buf)
      {
        free(buf);
        buf = nullptr;
      }
    }
    m_deviceBuffers.clear();
    m_hostBuffers.clear();
  }

  const BindingInfo *TrtEngine::getBinding(const std::string &name) const
  {
    auto it = m_nameToIndex.find(name);
    if (it != m_nameToIndex.end())
    {
      return &m_bindings[it->second];
    }
    return nullptr;
  }

  const BindingInfo *TrtEngine::getBindingByIndex(int index) const
  {
    if (index >= 0 && index < static_cast<int>(m_bindings.size()))
    {
      return &m_bindings[index];
    }
    return nullptr;
  }

  std::vector<const BindingInfo *> TrtEngine::getInputBindings() const
  {
    std::vector<const BindingInfo *> inputs;
    for (const auto &b : m_bindings)
    {
      if (b.isInput)
      {
        inputs.push_back(&b);
      }
    }
    return inputs;
  }

  std::vector<const BindingInfo *> TrtEngine::getOutputBindings() const
  {
    std::vector<const BindingInfo *> outputs;
    for (const auto &b : m_bindings)
    {
      if (!b.isInput)
      {
        outputs.push_back(&b);
      }
    }
    return outputs;
  }

  bool TrtEngine::setInput(int bindingIndex, const void *data, size_t byteSize, cudaStream_t stream)
  {
    if (bindingIndex < 0 || bindingIndex >= static_cast<int>(m_deviceBuffers.size()))
    {
      std::cerr << "Invalid binding index: " << bindingIndex << std::endl;
      return false;
    }

    if (!m_bindings[bindingIndex].isInput)
    {
      std::cerr << "Binding " << bindingIndex << " is not an input" << std::endl;
      return false;
    }

    const BindingInfo &binding = m_bindings[bindingIndex];
    const void *srcPtr = data;
    size_t copyBytes = byteSize;

    if (binding.dataType == nvinfer1::DataType::kHALF)
    {
      size_t count = byteSize / sizeof(float);
      size_t halfBytes = count * sizeof(__half);
      if (m_hostBuffers[bindingIndex] == nullptr || binding.byteSize != halfBytes)
      {
        if (m_hostBuffers[bindingIndex])
        {
          free(m_hostBuffers[bindingIndex]);
        }
        m_hostBuffers[bindingIndex] = malloc(halfBytes);
      }

      const float *src = static_cast<const float *>(data);
      __half *dst = static_cast<__half *>(m_hostBuffers[bindingIndex]);
      for (size_t i = 0; i < count; ++i)
      {
        dst[i] = __float2half(src[i]);
      }
      srcPtr = m_hostBuffers[bindingIndex];
      copyBytes = halfBytes;
    }

    cudaError_t err = cudaMemcpyAsync(m_deviceBuffers[bindingIndex], srcPtr, copyBytes,
                                      cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess)
    {
      std::cerr << "Failed to copy input to device: " << cudaGetErrorString(err) << std::endl;
      return false;
    }

    return true;
  }

  bool TrtEngine::setInput(const std::string &name, const void *data, size_t byteSize, cudaStream_t stream)
  {
    auto it = m_nameToIndex.find(name);
    if (it == m_nameToIndex.end())
    {
      std::cerr << "Input binding not found: " << name << std::endl;
      return false;
    }
    return setInput(it->second, data, byteSize, stream);
  }

  bool TrtEngine::inferAsync(cudaStream_t stream)
  {
    if (!m_context)
    {
      std::cerr << "Context not created" << std::endl;
      return false;
    }

    bool success = m_context->enqueueV3(stream);
    if (!success)
    {
      std::cerr << "Inference failed" << std::endl;
      return false;
    }

    return true;
  }

  bool TrtEngine::getOutput(int bindingIndex, void *data, size_t byteSize, cudaStream_t stream)
  {
    if (bindingIndex < 0 || bindingIndex >= static_cast<int>(m_deviceBuffers.size()))
    {
      std::cerr << "Invalid binding index: " << bindingIndex << std::endl;
      return false;
    }

    if (m_bindings[bindingIndex].isInput)
    {
      std::cerr << "Binding " << bindingIndex << " is not an output" << std::endl;
      return false;
    }

    const BindingInfo &binding = m_bindings[bindingIndex];
    void *dstPtr = data;
    size_t copyBytes = byteSize;

    if (binding.dataType == nvinfer1::DataType::kHALF)
    {
      size_t count = byteSize / sizeof(float);
      size_t halfBytes = count * sizeof(__half);
      if (m_hostBuffers[bindingIndex] == nullptr || binding.byteSize != halfBytes)
      {
        if (m_hostBuffers[bindingIndex])
        {
          free(m_hostBuffers[bindingIndex]);
        }
        m_hostBuffers[bindingIndex] = malloc(halfBytes);
      }
      dstPtr = m_hostBuffers[bindingIndex];
      copyBytes = halfBytes;
    }

    cudaError_t err = cudaMemcpyAsync(dstPtr, m_deviceBuffers[bindingIndex], copyBytes,
                                      cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess)
    {
      std::cerr << "Failed to copy output from device: " << cudaGetErrorString(err) << std::endl;
      return false;
    }

    if (binding.dataType == nvinfer1::DataType::kHALF)
    {
      cudaStreamSynchronize(stream);
      size_t count = byteSize / sizeof(float);
      const __half *src = static_cast<const __half *>(m_hostBuffers[bindingIndex]);
      float *dst = static_cast<float *>(data);
      for (size_t i = 0; i < count; ++i)
      {
        dst[i] = __half2float(src[i]);
      }
    }

    return true;
  }

  bool TrtEngine::getOutput(const std::string &name, void *data, size_t byteSize, cudaStream_t stream)
  {
    auto it = m_nameToIndex.find(name);
    if (it == m_nameToIndex.end())
    {
      std::cerr << "Output binding not found: " << name << std::endl;
      return false;
    }
    return getOutput(it->second, data, byteSize, stream);
  }

  void TrtEngine::synchronize(cudaStream_t stream)
  {
    cudaStreamSynchronize(stream);
  }

  int TrtEngine::getNumBindings() const
  {
    return static_cast<int>(m_bindings.size());
  }

  void TrtEngine::printInfo() const
  {
    std::cout << "=== TensorRT Engine Info ===" << std::endl;
    std::cout << "Number of bindings: " << m_bindings.size() << std::endl;

    for (const auto &b : m_bindings)
    {
      std::cout << "  [" << b.bindingIndex << "] " << b.name
                << " (" << (b.isInput ? "INPUT" : "OUTPUT") << ")" << std::endl;
      std::cout << "      Dims: ";
      for (int i = 0; i < b.dims.nbDims; ++i)
      {
        std::cout << b.dims.d[i];
        if (i < b.dims.nbDims - 1)
          std::cout << "x";
      }
      std::cout << std::endl;
      std::cout << "      DataType: ";
      switch (b.dataType)
      {
      case nvinfer1::DataType::kFLOAT:
        std::cout << "FP32";
        break;
      case nvinfer1::DataType::kHALF:
        std::cout << "FP16";
        break;
      case nvinfer1::DataType::kINT8:
        std::cout << "INT8";
        break;
      case nvinfer1::DataType::kINT32:
        std::cout << "INT32";
        break;
      default:
        std::cout << "Unknown";
        break;
      }
      std::cout << std::endl;
      std::cout << "      ByteSize: " << b.byteSize << std::endl;
    }
  }

} // namespace endodepth
