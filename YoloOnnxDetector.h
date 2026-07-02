#ifndef YOLOONNXDETECTOR_H
#define YOLOONNXDETECTOR_H

#include <QImage>
#include <QList>
#include <QRect>
#include <QString>
#include <QStringList>

struct YoloDetection {
    QRect rect;
    QString className;
    int classId = -1;
    float confidence = 0.0f;
};

class YoloOnnxDetector
{
public:
    struct Config {
        QString modelPath;
        QStringList classNames;
        int inputSize = 640;
        float confThreshold = 0.25f;
        float iouThreshold = 0.45f;
    };

    static bool isRuntimeEnabled();
    static QString runtimeStatus();

    QList<YoloDetection> detect(const QImage &image, const Config &config) const;
};

#endif // YOLOONNXDETECTOR_H
