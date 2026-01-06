#include <QApplication>
#include "MainWindow.h"

int main(int argc, char *argv[])
{
  QApplication app(argc, argv);

  app.setApplicationName("Endodepth");
  app.setApplicationVersion("1.0.0");
  app.setOrganizationName("Endodepth");

  endodepth::MainWindow mainWindow;
  mainWindow.show();

  return app.exec();
}
