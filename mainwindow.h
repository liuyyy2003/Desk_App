#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QProcess>
#include "ImageView.h"
#include "YoloOnnxDetector.h"

QT_BEGIN_NAMESPACE
namespace Ui {
class MainWindow;
}
QT_END_NAMESPACE

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

private:
    Ui::MainWindow *ui;
    ImageView *imageView;
    QString currentImagePath;

    QProcess *trainProcess;
    QProcess *detectProcess;
    QProcess *datasetProcess;

    QString detectOutputBuffer;
    QString detectErrorBuffer;

    QString trainBuffer;
    bool epochHeaderShown = false;

    QString cleanTrainLine(const QString &line);
    bool shouldKeepTrainLine(const QString &line);

    QProcess *quantizeProcess;
    QString quantBuffer;
    QString lastQuantizedModelPath;
    YoloOnnxDetector cppDetector;

    QString annotationItemText(const BBox &box) const;
    void refreshAnnotationList();

    QString categoryConfigPath() const;
    void loadClassNames();
    void saveClassNames() const;
    void refreshCategoryList();

    void resetLossCurveVisualization();
    void updateLossCurveVisualization(const QString &saveDir);

private slots:
    void openImage();
    void saveAnnotations();
    void runYOLO(QString imagePath);
    void detectWholeImage();

    void browseDataFile();
    void browseDetectModelFile();
    void startTraining();
    void readTrainOutput();
    void readTrainError();
    void onTrainFinished(int exitCode, QProcess::ExitStatus exitStatus);

    void generateDataset();
    void readDatasetOutput();
    void readDatasetError();
    void onDatasetFinished(int exitCode, QProcess::ExitStatus exitStatus);

    void browseQuantModelFile();
    void browseQuantDataFile();
    void startQuantization();
    void readQuantOutput();
    void readQuantError();
    void onQuantFinished(int exitCode, QProcess::ExitStatus exitStatus);

    void runCppOnnxDetection();

    void addCategory();
    void deleteCategory();

    void readDetectOutput();
    void readDetectError();
    void onDetectFinished(int exitCode, QProcess::ExitStatus exitStatus);

};

#endif // MAINWINDOW_H
