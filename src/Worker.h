#pragma once

#include <QObject>
#include <QString>
#include <memory>

#include "pipeline/Pipeline.h"

namespace endodepth
{


  /**
   * @brief Worker class for background inference processing
   *
   * Runs the inference pipeline in a separate thread to avoid blocking the UI.
   * Communicates results back to main thread via signals.
   */
  class Worker : public QObject
  {
    Q_OBJECT

  public:
    explicit Worker(std::shared_ptr<Pipeline> pipeline, QObject *parent = nullptr);
    ~Worker() = default;

  public slots:
    /**
     * @brief Process an image through the pipeline
     * @param imagePath Path to input image
     * @param config Pipeline configuration
     */
    void process(const QString &imagePath, const endodepth::PipelineConfig &config);

  signals:
    /**
     * @brief Emitted when processing completes successfully
     * @param result Pipeline result containing size and debug data
     */
    void finished(const endodepth::PipelineResult &result);

    /**
     * @brief Emitted when an error occurs
     * @param errorMessage Error description
     */
    void error(const QString &errorMessage);

    /**
     * @brief Emitted to report progress
     * @param message Progress message
     */
    void progress(const QString &message);

  private:
    std::shared_ptr<Pipeline> m_pipeline;
    bool m_initialized;
  };

} // namespace endodepth

// Register types for signals/slots
Q_DECLARE_METATYPE(endodepth::PipelineConfig)
Q_DECLARE_METATYPE(endodepth::PipelineResult)
