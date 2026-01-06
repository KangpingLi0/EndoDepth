#include "Worker.h"
#include <QDebug>

namespace endodepth
{

  Worker::Worker(std::shared_ptr<Pipeline> pipeline, QObject *parent)
      : QObject(parent), m_pipeline(pipeline), m_initialized(false)
  {
    // Register metatypes for signal/slot connections
    qRegisterMetaType<endodepth::PipelineConfig>("endodepth::PipelineConfig");
    qRegisterMetaType<endodepth::PipelineResult>("endodepth::PipelineResult");
  }

  void Worker::process(const QString &imagePath, const endodepth::PipelineConfig &config)
  {
    try
    {
      // Initialize pipeline if not already done
      if (!m_initialized)
      {
        emit progress("Initializing pipeline (loading engines)...");

        if (!m_pipeline->initialize(config))
        {
          emit error("Failed to initialize pipeline. Check if model files exist.");
          return;
        }
        m_initialized = true;
        emit progress("Pipeline initialized successfully.");
      }

      emit progress("Starting inference pipeline...");

      // Run the pipeline
      PipelineResult result = m_pipeline->run(imagePath.toStdString(), config);

      if (result.success)
      {
        emit finished(result);
      }
      else
      {
        emit error(QString::fromStdString(result.errorMsg));
      }
    }
    catch (const std::exception &e)
    {
      emit error(QString("Exception: %1").arg(e.what()));
    }
    catch (...)
    {
      emit error("Unknown exception occurred during inference.");
    }
  }

} // namespace endodepth
