#pragma once

#include <QMainWindow>
#include <QLabel>
#include <QPushButton>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QCheckBox>
#include <QPlainTextEdit>
#include <QLineEdit>
#include <QTabWidget>
#include <QThread>
#include <QImage>
#include <memory>

#include "Worker.h"
#include "pipeline/Pipeline.h"

namespace endodepth
{

  /**
   * @brief Main window for Endodepth polyp size measurement application
   *
   * UI contains:
   * - Open Image button to select jpg/png
   * - Original image preview
   * - Parameter inputs (fx, fy, depth_points, threshold, etc.)
   * - Run button to start inference
   * - Output area showing final_size_mm and elapsed time
   * - Debug preview tabs for mask and depth visualization
   */
  class MainWindow : public QMainWindow
  {
    Q_OBJECT

  public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow();

  private slots:
    void onOpenImage();
    void onRunInference();
    void onWorkerFinished(const PipelineResult &result);
    void onWorkerError(const QString &error);
    void onWorkerProgress(const QString &message);

  private:
    void setupUi();
    void createMenuBar();
    void createControlPanel(QWidget *parent);
    void createPreviewPanel(QWidget *parent);
    void createOutputPanel(QWidget *parent);
    void setRunningState(bool running);
    void displayDebugImages(const PipelineResult &result);
    void appendLog(const QString &message);
    QImage cvMatToQImage(const cv::Mat &mat);
    QImage createDepthColormap(const cv::Mat &depth);

    // UI Components
    QLabel *m_imagePreview;
    QPushButton *m_openButton;
    QPushButton *m_runButton;

    // Parameter inputs
    QDoubleSpinBox *m_fxSpin;
    QDoubleSpinBox *m_fySpin;
    QDoubleSpinBox *m_d1Spin;
    QDoubleSpinBox *m_d2Spin;
    QDoubleSpinBox *m_d3Spin;
    QDoubleSpinBox *m_thresholdSpin;
    QSpinBox *m_baseSizeSpin;
    QSpinBox *m_maskThrSpin;
    QCheckBox *m_polypCropCheck;
    QCheckBox *m_saveDebugCheck;
    QCheckBox *m_fusionEnableCheck;

    // Output
    QPlainTextEdit *m_logOutput;
    QLabel *m_resultLabel;

    // Debug previews
    QTabWidget *m_debugTabs;
    QLabel *m_maskPreview;
    QLabel *m_depthPreview;

    // Worker thread
    QThread *m_workerThread;
    Worker *m_worker;

    // Current image path
    QString m_currentImagePath;

    // Pipeline (shared with worker)
    std::shared_ptr<Pipeline> m_pipeline;
    bool m_pipelineInitialized;
  };

} // namespace endodepth
