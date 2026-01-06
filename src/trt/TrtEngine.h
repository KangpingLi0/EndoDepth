#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>

namespace endodepth
{

  /**
   * @brief Custom TensorRT logger
   */
  class TrtLogger : public nvinfer1::ILogger
  {
  public:
    void log(Severity severity, const char *msg) noexcept override;
    void setVerbose(bool verbose) { m_verbose = verbose; }

  private:
    bool m_verbose = false;
  };

  /**
   * @brief Binding information for TensorRT engine
   */
  struct BindingInfo
  {
    std::string name;
    nvinfer1::Dims dims;
    nvinfer1::DataType dataType;
    size_t byteSize;
    bool isInput;
    int bindingIndex;
  };

  /**
   * @brief TensorRT engine wrapper with multi-input/multi-output support
   *
   * Supports:
   * - Loading serialized engine files
   * - Multiple inputs and outputs
   * - FP32 input with FP16 engine (auto conversion)
   * - Async inference with CUDA streams
   */
  class TrtEngine
  {
  public:
    TrtEngine();
    ~TrtEngine();

    // Disable copy
    TrtEngine(const TrtEngine &) = delete;
    TrtEngine &operator=(const TrtEngine &) = delete;

    /**
     * @brief Load a serialized TensorRT engine from file
     * @param enginePath Path to .engine file
     * @return true if successful
     */
    bool loadEngine(const std::string &enginePath);

    /**
     * @brief Create execution context (call after loadEngine)
     * @return true if successful
     */
    bool createContext();

    /**
     * @brief Get binding information by name
     * @param name Binding name
     * @return BindingInfo or nullptr if not found
     */
    const BindingInfo *getBinding(const std::string &name) const;

    /**
     * @brief Get binding information by index
     * @param index Binding index (0-based)
     * @return BindingInfo or nullptr if invalid
     */
    const BindingInfo *getBindingByIndex(int index) const;

    /**
     * @brief Get all input bindings
     */
    std::vector<const BindingInfo *> getInputBindings() const;

    /**
     * @brief Get all output bindings
     */
    std::vector<const BindingInfo *> getOutputBindings() const;

    /**
     * @brief Set input data (copies to device)
     * @param bindingIndex Binding index
     * @param data Host pointer to input data (float32)
     * @param byteSize Size in bytes
     * @param stream CUDA stream (0 for default)
     * @return true if successful
     */
    bool setInput(int bindingIndex, const void *data, size_t byteSize, cudaStream_t stream = 0);

    /**
     * @brief Set input data by name
     */
    bool setInput(const std::string &name, const void *data, size_t byteSize, cudaStream_t stream = 0);

    /**
     * @brief Run inference asynchronously
     * @param stream CUDA stream
     * @return true if successful
     */
    bool inferAsync(cudaStream_t stream = 0);

    /**
     * @brief Get output data (copies from device to host)
     * @param bindingIndex Binding index
     * @param data Host pointer to receive output
     * @param byteSize Size in bytes
     * @param stream CUDA stream
     * @return true if successful
     */
    bool getOutput(int bindingIndex, void *data, size_t byteSize, cudaStream_t stream = 0);

    /**
     * @brief Get output data by name
     */
    bool getOutput(const std::string &name, void *data, size_t byteSize, cudaStream_t stream = 0);

    /**
     * @brief Synchronize CUDA stream
     */
    void synchronize(cudaStream_t stream = 0);

    /**
     * @brief Get number of bindings
     */
    int getNumBindings() const;

    /**
     * @brief Print engine information for debugging
     */
    void printInfo() const;

    /**
     * @brief Check if engine is loaded and ready
     */
    bool isReady() const { return m_context != nullptr; }

  private:
    size_t calculateBindingSize(const nvinfer1::Dims &dims, nvinfer1::DataType dtype) const;
    bool allocateBuffers();
    void freeBuffers();

    TrtLogger m_logger;
    std::unique_ptr<nvinfer1::IRuntime> m_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> m_context;

    std::vector<BindingInfo> m_bindings;
    std::unordered_map<std::string, int> m_nameToIndex;

    std::vector<void *> m_deviceBuffers; // GPU buffers
    std::vector<void *> m_hostBuffers;   // CPU buffers for FP16->FP32 conversion if needed
  };

} // namespace endodepth
