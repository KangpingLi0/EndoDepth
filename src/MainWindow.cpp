#include "MainWindow.h"

#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QSplitter>
#include <QFileDialog>
#include <QMessageBox>
#include <QMenuBar>
#include <QMenu>
#include <QAction>
#include <QScrollArea>
#include <QDateTime>
#include <opencv2/opencv.hpp>

namespace endodepth
{

  MainWindow::MainWindow(QWidget *parent)
      : QMainWindow(parent), m_workerThread(nullptr), m_worker(nullptr), m_pipelineInitialized(false)
  {
    setWindowTitle("Endodepth - Polyp Size Measurement");
    setMinimumSize(1200, 800);

    setupUi();
    createMenuBar();

    // Initialize pipeline
    m_pipeline = std::make_shared<Pipeline>();

    // Initialize worker thread
    m_workerThread = new QThread(this);
    m_worker = new Worker(m_pipeline);
    m_worker->moveToThread(m_workerThread);

    // Connect signals
    connect(m_worker, &Worker::finished, this, &MainWindow::onWorkerFinished);
    connect(m_worker, &Worker::error, this, &MainWindow::onWorkerError);
    connect(m_worker, &Worker::progress, this, &MainWindow::onWorkerProgress);

    m_workerThread->start();

    appendLog("Application started. Please open an image to begin.");
  }

  MainWindow::~MainWindow()
  {
    if (m_workerThread)
    {
      m_workerThread->quit();
      m_workerThread->wait();
    }
  }

  void MainWindow::setupUi()
  {
    QWidget *centralWidget = new QWidget(this);
    setCentralWidget(centralWidget);

    QHBoxLayout *mainLayout = new QHBoxLayout(centralWidget);

    // Create splitter for resizable panels
    QSplitter *splitter = new QSplitter(Qt::Horizontal, this);

    // Left panel: Controls and preview
    QWidget *leftPanel = new QWidget();
    QVBoxLayout *leftLayout = new QVBoxLayout(leftPanel);

    createControlPanel(leftPanel);
    createPreviewPanel(leftPanel);

    leftLayout->addStretch();

    // Right panel: Output and debug
    QWidget *rightPanel = new QWidget();
    QVBoxLayout *rightLayout = new QVBoxLayout(rightPanel);

    createOutputPanel(rightPanel);

    splitter->addWidget(leftPanel);
    splitter->addWidget(rightPanel);
    splitter->setSizes({400, 800});

    mainLayout->addWidget(splitter);
  }

  void MainWindow::createMenuBar()
  {
    QMenuBar *menuBar = new QMenuBar(this);
    setMenuBar(menuBar);

    QMenu *fileMenu = menuBar->addMenu("&File");

    QAction *openAction = fileMenu->addAction("&Open Image...");
    openAction->setShortcut(QKeySequence::Open);
    connect(openAction, &QAction::triggered, this, &MainWindow::onOpenImage);

    fileMenu->addSeparator();

    QAction *exitAction = fileMenu->addAction("E&xit");
    exitAction->setShortcut(QKeySequence::Quit);
    connect(exitAction, &QAction::triggered, this, &QMainWindow::close);

    QMenu *helpMenu = menuBar->addMenu("&Help");
    QAction *aboutAction = helpMenu->addAction("&About");
    connect(aboutAction, &QAction::triggered, [this]()
            { QMessageBox::about(this, "About Endodepth",
                                 "Endodepth v1.0.0\n\n"
                                 "Polyp Size Measurement using TensorRT\n"
                                 "For Jetson AGX Orin\n\n"
                                 "6 Engine Pipeline:\n"
                                 "- PraNet (Segmentation)\n"
                                 "- Polyp Scale/Shift\n"
                                 "- Intestinal Scale/Shift\n"
                                 "- DV2 (Depth Estimation)"); });
  }

  void MainWindow::createControlPanel(QWidget *parent)
  {
    QGroupBox *controlGroup = new QGroupBox("Controls", parent);
    QVBoxLayout *controlLayout = new QVBoxLayout(controlGroup);

    // Buttons
    QHBoxLayout *buttonLayout = new QHBoxLayout();
    m_openButton = new QPushButton("Open Image");
    m_runButton = new QPushButton("Run Inference");
    m_runButton->setEnabled(false);

    connect(m_openButton, &QPushButton::clicked, this, &MainWindow::onOpenImage);
    connect(m_runButton, &QPushButton::clicked, this, &MainWindow::onRunInference);

    buttonLayout->addWidget(m_openButton);
    buttonLayout->addWidget(m_runButton);
    controlLayout->addLayout(buttonLayout);

    // Camera intrinsics
    QGroupBox *cameraGroup = new QGroupBox("Camera Intrinsics");
    QGridLayout *cameraLayout = new QGridLayout(cameraGroup);

    cameraLayout->addWidget(new QLabel("fx:"), 0, 0);
    m_fxSpin = new QDoubleSpinBox();
    m_fxSpin->setRange(1.0, 10000.0);
    m_fxSpin->setDecimals(1);
    m_fxSpin->setValue(585.3);
    cameraLayout->addWidget(m_fxSpin, 0, 1);

    cameraLayout->addWidget(new QLabel("fy:"), 0, 2);
    m_fySpin = new QDoubleSpinBox();
    m_fySpin->setRange(1.0, 10000.0);
    m_fySpin->setDecimals(1);
    m_fySpin->setValue(586.1);
    cameraLayout->addWidget(m_fySpin, 0, 3);

    controlLayout->addWidget(cameraGroup);

    // Depth points
    QGroupBox *depthGroup = new QGroupBox("Depth Points (meters)");
    QHBoxLayout *depthLayout = new QHBoxLayout(depthGroup);

    m_d1Spin = new QDoubleSpinBox();
    m_d1Spin->setRange(0.001, 10.0);
    m_d1Spin->setDecimals(3);
    m_d1Spin->setSingleStep(0.01);
    m_d1Spin->setValue(0.04);

    m_d2Spin = new QDoubleSpinBox();
    m_d2Spin->setRange(0.001, 10.0);
    m_d2Spin->setDecimals(3);
    m_d2Spin->setSingleStep(0.01);
    m_d2Spin->setValue(0.04);

    m_d3Spin = new QDoubleSpinBox();
    m_d3Spin->setRange(0.001, 10.0);
    m_d3Spin->setDecimals(3);
    m_d3Spin->setSingleStep(0.01);
    m_d3Spin->setValue(0.04);

    depthLayout->addWidget(new QLabel("d1:"));
    depthLayout->addWidget(m_d1Spin);
    depthLayout->addWidget(new QLabel("d2:"));
    depthLayout->addWidget(m_d2Spin);
    depthLayout->addWidget(new QLabel("d3:"));
    depthLayout->addWidget(m_d3Spin);

    controlLayout->addWidget(depthGroup);

    // Processing parameters
    QGroupBox *procGroup = new QGroupBox("Processing Parameters");
    QGridLayout *procLayout = new QGridLayout(procGroup);

    procLayout->addWidget(new QLabel("Threshold:"), 0, 0);
    m_thresholdSpin = new QDoubleSpinBox();
    m_thresholdSpin->setRange(0.0, 1.0);
    m_thresholdSpin->setDecimals(2);
    m_thresholdSpin->setSingleStep(0.05);
    m_thresholdSpin->setValue(0.5);
    procLayout->addWidget(m_thresholdSpin, 0, 1);

    procLayout->addWidget(new QLabel("Base Size:"), 0, 2);
    m_baseSizeSpin = new QSpinBox();
    m_baseSizeSpin->setRange(64, 1024);
    m_baseSizeSpin->setSingleStep(32);
    m_baseSizeSpin->setValue(384);
    procLayout->addWidget(m_baseSizeSpin, 0, 3);

    procLayout->addWidget(new QLabel("Mask Thr:"), 1, 0);
    m_maskThrSpin = new QSpinBox();
    m_maskThrSpin->setRange(0, 255);
    m_maskThrSpin->setValue(25);
    procLayout->addWidget(m_maskThrSpin, 1, 1);

    controlLayout->addWidget(procGroup);

    // Options
    QGroupBox *optGroup = new QGroupBox("Options");
    QHBoxLayout *optLayout = new QHBoxLayout(optGroup);

    m_polypCropCheck = new QCheckBox("Polyp Crop");
    m_polypCropCheck->setChecked(false);

    m_saveDebugCheck = new QCheckBox("Save Debug");
    m_saveDebugCheck->setChecked(false);

    optLayout->addWidget(m_polypCropCheck);
    optLayout->addWidget(m_saveDebugCheck);

    m_fusionEnableCheck = new QCheckBox("Fusion Enable");
    m_fusionEnableCheck->setChecked(false);
    optLayout->addWidget(m_fusionEnableCheck);

    controlLayout->addWidget(optGroup);

    parent->layout()->addWidget(controlGroup);
  }

  void MainWindow::createPreviewPanel(QWidget *parent)
  {
    QGroupBox *previewGroup = new QGroupBox("Image Preview", parent);
    QVBoxLayout *previewLayout = new QVBoxLayout(previewGroup);

    m_imagePreview = new QLabel("No image loaded");
    m_imagePreview->setMinimumSize(300, 300);
    m_imagePreview->setAlignment(Qt::AlignCenter);
    m_imagePreview->setStyleSheet("QLabel { background-color: #2d2d2d; border: 1px solid #555; }");
    m_imagePreview->setScaledContents(false);

    QScrollArea *scrollArea = new QScrollArea();
    scrollArea->setWidget(m_imagePreview);
    scrollArea->setWidgetResizable(true);

    previewLayout->addWidget(scrollArea);

    parent->layout()->addWidget(previewGroup);
  }

  void MainWindow::createOutputPanel(QWidget *parent)
  {
    QVBoxLayout *layout = qobject_cast<QVBoxLayout *>(parent->layout());

    // Result display
    QGroupBox *resultGroup = new QGroupBox("Result", parent);
    QVBoxLayout *resultLayout = new QVBoxLayout(resultGroup);

    m_resultLabel = new QLabel("Final Size: -- mm\nElapsed: -- ms");
    m_resultLabel->setStyleSheet("QLabel { font-size: 18pt; font-weight: bold; padding: 10px; }");
    m_resultLabel->setAlignment(Qt::AlignCenter);

    resultLayout->addWidget(m_resultLabel);
    layout->addWidget(resultGroup);

    // Debug previews
    QGroupBox *debugGroup = new QGroupBox("Debug Previews", parent);
    QVBoxLayout *debugLayout = new QVBoxLayout(debugGroup);

    m_debugTabs = new QTabWidget();

    // Mask preview tab
    QWidget *maskTab = new QWidget();
    QVBoxLayout *maskLayout = new QVBoxLayout(maskTab);
    m_maskPreview = new QLabel("No mask available");
    m_maskPreview->setMinimumSize(352, 352);
    m_maskPreview->setAlignment(Qt::AlignCenter);
    m_maskPreview->setStyleSheet("QLabel { background-color: #1a1a1a; }");
    maskLayout->addWidget(m_maskPreview);
    m_debugTabs->addTab(maskTab, "Polyp Mask (352x352)");

    // Depth preview tab
    QWidget *depthTab = new QWidget();
    QVBoxLayout *depthLayout = new QVBoxLayout(depthTab);
    m_depthPreview = new QLabel("No depth map available");
    m_depthPreview->setMinimumSize(352, 352);
    m_depthPreview->setAlignment(Qt::AlignCenter);
    m_depthPreview->setStyleSheet("QLabel { background-color: #1a1a1a; }");
    depthLayout->addWidget(m_depthPreview);
    m_debugTabs->addTab(depthTab, "Depth Map (352x352)");

    debugLayout->addWidget(m_debugTabs);
    layout->addWidget(debugGroup);

    // Log output
    QGroupBox *logGroup = new QGroupBox("Log Output", parent);
    QVBoxLayout *logLayout = new QVBoxLayout(logGroup);

    m_logOutput = new QPlainTextEdit();
    m_logOutput->setReadOnly(true);
    m_logOutput->setMaximumBlockCount(1000);
    m_logOutput->setStyleSheet("QPlainTextEdit { font-family: monospace; font-size: 10pt; }");

    logLayout->addWidget(m_logOutput);
    layout->addWidget(logGroup);
  }

  void MainWindow::onOpenImage()
  {
    QString filePath = QFileDialog::getOpenFileName(
        this,
        "Open Image",
        QString(),
        "Images (*.jpg *.jpeg *.png *.bmp);;All Files (*)");

    if (filePath.isEmpty())
    {
      return;
    }

    // Load and display image
    cv::Mat img = cv::imread(filePath.toStdString());
    if (img.empty())
    {
      QMessageBox::warning(this, "Error", "Failed to load image: " + filePath);
      return;
    }

    m_currentImagePath = filePath;

    // Convert BGR to RGB for display
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

    QImage qimg = cvMatToQImage(rgb);

    // Scale to fit preview while maintaining aspect ratio
    QPixmap pixmap = QPixmap::fromImage(qimg);
    pixmap = pixmap.scaled(m_imagePreview->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation);
    m_imagePreview->setPixmap(pixmap);

    m_runButton->setEnabled(true);

    appendLog(QString("Loaded image: %1 (%2x%3)")
                  .arg(filePath)
                  .arg(img.cols)
                  .arg(img.rows));
  }

  void MainWindow::onRunInference()
  {
    if (m_currentImagePath.isEmpty())
    {
      QMessageBox::warning(this, "Error", "Please open an image first.");
      return;
    }

    // Build configuration
    PipelineConfig config;
    config.fx = static_cast<float>(m_fxSpin->value());
    config.fy = static_cast<float>(m_fySpin->value());
    config.depthPoints[0] = static_cast<float>(m_d1Spin->value());
    config.depthPoints[1] = static_cast<float>(m_d2Spin->value());
    config.depthPoints[2] = static_cast<float>(m_d3Spin->value());
    config.threshold = static_cast<float>(m_thresholdSpin->value());
    config.baseSize = m_baseSizeSpin->value();
    config.maskThr = m_maskThrSpin->value();
    config.polypCrop = m_polypCropCheck->isChecked();
    config.saveDebug = m_saveDebugCheck->isChecked();
    config.fusionEnable = m_fusionEnableCheck->isChecked();

    setRunningState(true);
    appendLog("Starting inference...");

    // Start worker
    QMetaObject::invokeMethod(m_worker, "process",
                              Qt::QueuedConnection,
                              Q_ARG(QString, m_currentImagePath),
                              Q_ARG(endodepth::PipelineConfig, config));
  }

  void MainWindow::onWorkerFinished(const PipelineResult &result)
  {
    setRunningState(false);

    if (result.success)
    {
      // Update result display
      m_resultLabel->setText(QString("Final Size: %1 mm\nElapsed: %2 ms")
                                 .arg(result.finalSizeMm, 0, 'f', 2)
                                 .arg(result.elapsedMs, 0, 'f', 1));
      m_resultLabel->setStyleSheet("QLabel { font-size: 18pt; font-weight: bold; padding: 10px; color: #00ff00; }");

      // Log details
      appendLog(QString("=== Inference Complete ==="));
      appendLog(QString("Original size: %1 x %2").arg(result.origWidth).arg(result.origHeight));
      appendLog(QString("Mask empty: %1").arg(result.maskEmpty ? "YES" : "NO"));
      appendLog(QString("p_scale: %1, p_shift: %2").arg(result.pScale).arg(result.pShift));
      appendLog(QString("i_scale: %1, i_shift: %2").arg(result.iScale).arg(result.iShift));
      appendLog(QString("Scaled fx: %1, fy: %2").arg(result.fxScaled).arg(result.fyScaled));
      appendLog(QString("Polyp size (pixels): %1 x %2").arg(result.widthPx).arg(result.heightPx));
      appendLog(QString("Polyp depth (Z): %1 mm").arg(result.zCenterMm));
      appendLog(QString("Real width: %1 mm, Real height: %2 mm").arg(result.widthMm).arg(result.heightMm));
      appendLog(QString("Final polyp size: %1 mm").arg(result.finalSizeMm, 0, 'f', 2));
      appendLog(QString("Total elapsed: %1 ms").arg(result.elapsedMs, 0, 'f', 1));

      // Display debug images
      displayDebugImages(result);
    }
    else
    {
      m_resultLabel->setText("Inference Failed");
      m_resultLabel->setStyleSheet("QLabel { font-size: 18pt; font-weight: bold; padding: 10px; color: #ff0000; }");
      appendLog(QString("ERROR: %1").arg(result.errorMsg.c_str()));
    }
  }

  void MainWindow::onWorkerError(const QString &error)
  {
    setRunningState(false);
    QMessageBox::critical(this, "Error", error);
    appendLog(QString("ERROR: %1").arg(error));

    m_resultLabel->setText("Error Occurred");
    m_resultLabel->setStyleSheet("QLabel { font-size: 18pt; font-weight: bold; padding: 10px; color: #ff0000; }");
  }

  void MainWindow::onWorkerProgress(const QString &message)
  {
    appendLog(message);
  }

  void MainWindow::setRunningState(bool running)
  {
    m_openButton->setEnabled(!running);
    m_runButton->setEnabled(!running);
    m_fxSpin->setEnabled(!running);
    m_fySpin->setEnabled(!running);
    m_d1Spin->setEnabled(!running);
    m_d2Spin->setEnabled(!running);
    m_d3Spin->setEnabled(!running);
    m_thresholdSpin->setEnabled(!running);
    m_baseSizeSpin->setEnabled(!running);
    m_maskThrSpin->setEnabled(!running);
    m_polypCropCheck->setEnabled(!running);
    m_saveDebugCheck->setEnabled(!running);
    m_fusionEnableCheck->setEnabled(!running);

    if (running)
    {
      m_runButton->setText("Running...");
      setCursor(Qt::WaitCursor);
    }
    else
    {
      m_runButton->setText("Run Inference");
      setCursor(Qt::ArrowCursor);
    }
  }

  void MainWindow::displayDebugImages(const PipelineResult &result)
  {
    // Display polyp mask (grayscale)
    if (!result.polypMask352.empty())
    {
      QImage maskImg = cvMatToQImage(result.polypMask352);
      QPixmap maskPixmap = QPixmap::fromImage(maskImg);
      m_maskPreview->setPixmap(maskPixmap.scaled(352, 352, Qt::KeepAspectRatio));
    }

    // Display depth map (colormap)
    if (!result.dMetricFull352.empty())
    {
      QImage depthImg = createDepthColormap(result.dMetricFull352);
      QPixmap depthPixmap = QPixmap::fromImage(depthImg);
      m_depthPreview->setPixmap(depthPixmap.scaled(352, 352, Qt::KeepAspectRatio));
    }
  }

  void MainWindow::appendLog(const QString &message)
  {
    QString timestamp = QDateTime::currentDateTime().toString("hh:mm:ss.zzz");
    m_logOutput->appendPlainText(QString("[%1] %2").arg(timestamp).arg(message));
  }

  QImage MainWindow::cvMatToQImage(const cv::Mat &mat)
  {
    if (mat.empty())
    {
      return QImage();
    }

    switch (mat.type())
    {
    case CV_8UC1:
    {
      // Grayscale
      QImage img(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8);
      return img.copy();
    }
    case CV_8UC3:
    {
      // RGB
      QImage img(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_RGB888);
      return img.copy();
    }
    case CV_32FC1:
    {
      // Float32 grayscale - normalize to 0-255
      cv::Mat normalized;
      cv::normalize(mat, normalized, 0, 255, cv::NORM_MINMAX, CV_8UC1);
      QImage img(normalized.data, normalized.cols, normalized.rows,
                 static_cast<int>(normalized.step), QImage::Format_Grayscale8);
      return img.copy();
    }
    default:
      return QImage();
    }
  }

  QImage MainWindow::createDepthColormap(const cv::Mat &depth)
  {
    if (depth.empty() || depth.type() != CV_32FC1)
    {
      return QImage();
    }

    // Replace NaN with 0
    cv::Mat depthClean = depth.clone();
    cv::Mat nanMask = (depth != depth); // NaN check
    depthClean.setTo(0, nanMask);

    // Normalize to 0-255
    cv::Mat normalized;
    double minVal, maxVal;
    cv::minMaxLoc(depthClean, &minVal, &maxVal, nullptr, nullptr, ~nanMask);

    if (maxVal - minVal > 1e-6)
    {
      depthClean.convertTo(normalized, CV_8UC1, 255.0 / (maxVal - minVal), -minVal * 255.0 / (maxVal - minVal));
    }
    else
    {
      depthClean.convertTo(normalized, CV_8UC1);
    }

    // Apply colormap
    cv::Mat colormap;
    cv::applyColorMap(normalized, colormap, cv::COLORMAP_JET);

    // Set NaN regions to black
    colormap.setTo(cv::Scalar(0, 0, 0), nanMask);

    // Convert BGR to RGB
    cv::cvtColor(colormap, colormap, cv::COLOR_BGR2RGB);

    return cvMatToQImage(colormap);
  }

} // namespace endodepth
