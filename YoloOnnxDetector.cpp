#include "YoloOnnxDetector.h"

#include <QColor>
#include <QImage>
#include <QPoint>
#include <QPointF>
#include <QRectF>
#include <QSize>
#include <QtGlobal>

#include <algorithm>
#include <cmath>
#include <cstring>
// #include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

// 只有在 CMake 中启用了 USE_ONNXRUNTIME，才会编译 ONNX Runtime 相关代码。
#ifdef USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace {

//记录图片缩放和补边信息
// 原图按比例缩放
// 不足的地方用灰色补边
// 变成 640 × 640
struct LetterboxInfo {
    float scale = 1.0f;
    float padX = 0.0f;
    float padY = 0.0f;
};

// 模型输出解析后的候选检测框。
struct Candidate {
    QRectF rect;
    int classId = -1;
    float score = 0.0f;
};

// sigmoid 用于把可能是 logit 形式的分数压到 0~1 区间。
float sigmoid(float value)
{
    return 1.0f / (1.0f + std::exp(-value));
}

// 计算两个矩形框的 IoU。
// IoU = 两框交集面积 / 两框并集面积，计算两个框的重叠程度。
float intersectionOverUnion(const QRectF &a, const QRectF &b)
{
    QRectF inter = a.intersected(b);
    if (inter.isEmpty()) {
        return 0.0f;
    }

    const float interArea = static_cast<float>(inter.width() * inter.height());
    const float unionArea = static_cast<float>(a.width() * a.height() + b.width() * b.height() - interArea);
    if (unionArea <= 0.0f) {
        return 0.0f;
    }

    return interArea / unionArea;
}

//图片缩放补边
QImage letterboxImage(const QImage &source, int inputSize, LetterboxInfo &info)
{
    if (source.isNull()) {
        throw std::runtime_error("image is empty");
    }
    if (inputSize <= 0) {
        throw std::runtime_error("input size must be positive");
    }

    //转成 RGB888 YOLO 模型需要
    QImage rgb = source.convertToFormat(QImage::Format_RGB888);

    //计算缩放比例
    const float scale = std::min(
        static_cast<float>(inputSize) / static_cast<float>(rgb.width()),
        static_cast<float>(inputSize) / static_cast<float>(rgb.height())
    );

    // 计算缩放后的宽高和补边
    const int resizedW = std::max(1, static_cast<int>(std::round(rgb.width() * scale)));
    const int resizedH = std::max(1, static_cast<int>(std::round(rgb.height() * scale)));
    const int padX = (inputSize - resizedW) / 2;
    const int padY = (inputSize - resizedH) / 2;

    //创建灰色画布，并补边
    QImage canvas(inputSize, inputSize, QImage::Format_RGB888);
    canvas.fill(QColor(114, 114, 114));

    QImage resized = rgb.scaled(resizedW, resizedH, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    // 逐行复制到 canvas 中间
    for (int y = 0; y < resized.height(); ++y) {
        std::memcpy(
            canvas.scanLine(y + padY) + padX * 3,
            resized.constScanLine(y),
            static_cast<size_t>(resized.width() * 3)
        );
    }

    //保存缩放和补边信息
    info.scale = scale;
    info.padX = static_cast<float>(padX);
    info.padY = static_cast<float>(padY);
    return canvas;
}

//把 QImage 转成模型输入 tensor
std::vector<float> imageToTensor(const QImage &image)
{
    const int width = image.width();
    const int height = image.height();
    std::vector<float> tensor(static_cast<size_t>(3 * width * height));

    const int channelSize = width * height;
    for (int y = 0; y < height; ++y) {
        const uchar *line = image.constScanLine(y);
        for (int x = 0; x < width; ++x) {
            const int pixelOffset = x * 3;
            const int tensorOffset = y * width + x;
            tensor[0 * channelSize + tensorOffset] = line[pixelOffset + 0] / 255.0f;
            tensor[1 * channelSize + tensorOffset] = line[pixelOffset + 1] / 255.0f;
            tensor[2 * channelSize + tensorOffset] = line[pixelOffset + 2] / 255.0f;
        }
    }

    return tensor;
}

//把检测框坐标还原回原图
QRectF restoreRect(float cx,
                   float cy,
                   float w,
                   float h,
                   const LetterboxInfo &info,
                   const QSize &originalSize)
{
    // 需要先减去补边，再除以缩放比例
    float x1 = (cx - w / 2.0f - info.padX) / info.scale;
    float y1 = (cy - h / 2.0f - info.padY) / info.scale;
    float x2 = (cx + w / 2.0f - info.padX) / info.scale;
    float y2 = (cy + h / 2.0f - info.padY) / info.scale;

    //限制坐标范围
    x1 = std::clamp(x1, 0.0f, static_cast<float>(originalSize.width()));
    y1 = std::clamp(y1, 0.0f, static_cast<float>(originalSize.height()));
    x2 = std::clamp(x2, 0.0f, static_cast<float>(originalSize.width()));
    y2 = std::clamp(y2, 0.0f, static_cast<float>(originalSize.height()));

    //正常化后的矩形
    return QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized();
}

//nms：非极大值抑制 删除重复框
QList<YoloDetection> nms(const std::vector<Candidate> &candidates,
                         const QStringList &classNames,
                         float iouThreshold)
{
    std::vector<int> order(candidates.size());
    std::iota(order.begin(), order.end(), 0);
    //按置信度从高到低排序
    std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
        return candidates[lhs].score > candidates[rhs].score;
    });

    std::vector<bool> suppressed(candidates.size(), false);
    QList<YoloDetection> results;

    for (size_t oi = 0; oi < order.size(); ++oi) {
        int idx = order[oi];
        if (suppressed[idx]) {
            continue;
        }

        //依次选择最高分的框
        const Candidate &selected = candidates[idx];
        if (selected.rect.width() < 1.0 || selected.rect.height() < 1.0) {
            continue;
        }

        //生成 YoloDetection,从内部的 Candidate 转成外部使用的 YoloDetection
        YoloDetection detection;
        detection.rect = selected.rect.toAlignedRect();
        detection.classId = selected.classId;
        detection.confidence = selected.score;
        //类别名通过 classNames 获取
        detection.className = selected.classId >= 0 && selected.classId < classNames.size()
                                  ? classNames[selected.classId]
                                  : QString("class_%1").arg(selected.classId);
        results.append(detection);

        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            int otherIdx = order[oj];
            if (suppressed[otherIdx]) {
                continue;
            }
            //删除同类别、高重叠的框
            if (candidates[otherIdx].classId != selected.classId) {
                continue;
            }
            //只对同一类别的框做 NMS
            if (intersectionOverUnion(selected.rect, candidates[otherIdx].rect) > iouThreshold) {
                suppressed[otherIdx] = true;
            }
        }
    }

    return results;
}

#ifdef USE_ONNXRUNTIME
//创建 ONNX Runtime 环境
Ort::Env &ortEnv()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "Desk_App_YOLO_ONNX");
    return env;
}

//
std::vector<const char *> namesToPointers(const std::vector<std::string> &names)
{
    std::vector<const char *> pointers;
    pointers.reserve(names.size());
    for (const std::string &name : names) {
        pointers.push_back(name.c_str());
    }
    return pointers;
}

//读取模型输入输出节点名
std::vector<std::string> getInputNames(Ort::Session &session)
{
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> names;
    const size_t count = session.GetInputCount();
    names.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        Ort::AllocatedStringPtr name = session.GetInputNameAllocated(i, allocator);
        names.emplace_back(name.get());
    }
    return names;
}

std::vector<std::string> getOutputNames(Ort::Session &session)
{
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> names;
    const size_t count = session.GetOutputCount();
    names.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        Ort::AllocatedStringPtr name = session.GetOutputNameAllocated(i, allocator);
        names.emplace_back(name.get());
    }
    return names;
}

std::vector<Candidate> parseYoloOutput(const float *output,
                                       const std::vector<int64_t> &shape,
                                       const LetterboxInfo &letterbox,
                                       const QSize &originalSize,
                                       const QStringList &classNames,
                                       float confThreshold)
{
    // YOLOv8 常见输出格式：[1, attributes, boxes]
    // 例如：[1, 84, 8400]
    const int64_t attributes = shape[1];
    const int64_t boxes = shape[2];

    const int classStart = 4;
    const int classCount = static_cast<int>(attributes - classStart);

    std::vector<Candidate> candidates;
    candidates.reserve(static_cast<size_t>(boxes));

    for (int64_t i = 0; i < boxes; ++i) {
        // 读取检测框：cx, cy, w, h
        float cx = output[0 * boxes + i];
        float cy = output[1 * boxes + i];
        float w  = output[2 * boxes + i];
        float h  = output[3 * boxes + i];

        // 找到分数最高的类别
        int bestClass = -1;
        float bestScore = 0.0f;

        for (int c = 0; c < classCount; ++c) {
            float score = output[(classStart + c) * boxes + i];

            if (score > bestScore) {
                bestScore = score;
                bestClass = c;
            }
        }

        // 低于置信度阈值的框不要
        if (bestScore < confThreshold) {
            continue;
        }

        Candidate candidate;
        candidate.rect = restoreRect(cx, cy, w, h, letterbox, originalSize);
        candidate.classId = bestClass;
        candidate.score = bestScore;

        candidates.push_back(candidate);
    }

    return candidates;
}
#endif

} // namespace

bool YoloOnnxDetector::isRuntimeEnabled()
{
#ifdef USE_ONNXRUNTIME
    return true;
#else
    return false;
#endif
}

QString YoloOnnxDetector::runtimeStatus()
{
#ifdef USE_ONNXRUNTIME
    return "ONNX Runtime C++ 已启用";
#else
    return "ONNX Runtime C++ 未启用：请在 CMake 中设置 ONNXRUNTIME_DIR 后重新构建";
#endif
}

QList<YoloDetection> YoloOnnxDetector::detect(const QImage &image, const Config &config) const
{
#ifndef USE_ONNXRUNTIME
    Q_UNUSED(image);
    Q_UNUSED(config);
    throw std::runtime_error("ONNX Runtime C++ is not enabled in this build");
#else
    if (config.modelPath.trimmed().isEmpty()) {
        throw std::runtime_error("model path is empty");
    }
    if (config.classNames.isEmpty()) {
        throw std::runtime_error("class names are empty");
    }

    //进行图片预处理
    // 缩放补边
    // 记录缩放信息;
    // 转成 float tensor
    LetterboxInfo letterbox;
    QImage inputImage = letterboxImage(image, config.inputSize, letterbox);
    std::vector<float> inputTensorValues = imageToTensor(inputImage);
    std::vector<int64_t> inputShape{
        1,
        3,
        static_cast<int64_t>(config.inputSize),
        static_cast<int64_t>(config.inputSize)
    };

    //创建 ONNX Runtime Session 配置
    Ort::SessionOptions sessionOptions;
    sessionOptions.SetIntraOpNumThreads(1); //单线程执行算子
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);  //开启扩展图优化，提高推理效率

//C++ 加载量化后的 ONNX 模型
#ifdef _WIN32
    std::wstring modelPath = config.modelPath.toStdWString();
    Ort::Session session(ortEnv(), modelPath.c_str(), sessionOptions);
#else
    std::string modelPath = config.modelPath.toStdString();
    Ort::Session session(ortEnv(), modelPath.c_str(), sessionOptions);
#endif

    //读取输入输出节点名
    std::vector<std::string> inputNames = getInputNames(session);
    std::vector<std::string> outputNames = getOutputNames(session);
    if (inputNames.empty() || outputNames.empty()) {
        throw std::runtime_error("model has no valid input or output");
    }

    //创建输入 tensor
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo,
        inputTensorValues.data(),   //输入数据的首地址
        inputTensorValues.size(),   //输入数据总长度
        inputShape.data(),  //输入张量形状的首地址
        inputShape.size()   //输入张量有几个维度
    );

    std::vector<const char *> inputNamePtrs = namesToPointers(inputNames);
    std::vector<const char *> outputNamePtrs = namesToPointers(outputNames);

    //执行模型推理
    std::vector<Ort::Value> outputTensors = session.Run(
        Ort::RunOptions{nullptr},
        inputNamePtrs.data(),
        &inputTensor,
        1,
        outputNamePtrs.data(),
        outputNamePtrs.size()
    );

    //检查输出是否有效
    if (outputTensors.empty() || !outputTensors[0].IsTensor()) {
        throw std::runtime_error("model output is empty or not a tensor");
    }

    Ort::TensorTypeAndShapeInfo outputInfo = outputTensors[0].GetTensorTypeAndShapeInfo();
    ONNXTensorElementDataType elementType = outputInfo.GetElementType();
    //检查输出类型
    if (elementType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("only float YOLO output tensors are supported");
    }

    //输出 数据
    std::vector<int64_t> outputShape = outputInfo.GetShape();
    const float *outputData = outputTensors[0].GetTensorData<float>();

    //解析 YOLO 输出
    std::vector<Candidate> candidates = parseYoloOutput(
        outputData,
        outputShape,
        letterbox,
        image.size(),
        config.classNames,
        config.confThreshold
    );

    return nms(candidates, config.classNames, config.iouThreshold);
#endif
}
