#include "MainWindow.h"
#include "ui_MainWindow.h"
#include "LossCurveWidget.h"
#include <QTextStream>

#include <QFileDialog>        // 文件选择对话框，用于打开/保存文件路径选择
#include <QJsonArray>         // JSON 数组类型，用于处理 JSON 中的数组数据
#include <QJsonObject>        // JSON 对象类型，用于处理键值对形式的 JSON 数据
#include <QJsonDocument>      // JSON 文档类型，用于 JSON 数据和字符串/字节流之间转换
#include <QFile>              // 文件读写操作
#include <QMenuBar>           // 菜单栏控件
#include <QDebug>             // 调试输出，用于 qDebug() 打印信息
#include <QMessageBox>        // 消息提示框，用于显示提示、警告、错误等信息
#include <QDir>               // 目录操作，用于路径、文件夹处理
#include <QFileInfo>          // 文件信息类，用于获取文件名、路径、后缀等信息
#include <QRegularExpression> // 正则表达式，用于字符串匹配、提取和校验
#include <QSignalBlocker>     // 临时阻塞对象信号，避免控件值变化触发信号
#include <QCoreApplication>   // Qt 核心应用类，常用于获取程序路径等全局信息
#include <QInputDialog>       // 输入对话框，用于让用户输入文本、数字等
#include <QListWidgetItem>    // QListWidget 的列表项类型
#include <QLineEdit>          // 单行文本输入框控件
#include <QSpinBox>           // 整数输入框控件
#include <QElapsedTimer>      // 计时器，用于统计代码运行耗时
// 调用yolo
#include <QProcess>

#include <exception>

#include <QScrollArea>
//格式化训练结果里的数字
static QString formatJsonNumber(const QJsonObject &obj,
                                const QString &key,
                                int decimals = 4,
                                bool percent = false)
{
    if (!obj.contains(key) || !obj.value(key).isDouble()) {
        return "--";
    }
    //把 JSON 值转成数字
    double value = obj.value(key).toDouble();
    //变成百分比形式
    if (percent) {
        return QString::number(value * 100.0, 'f', 2) + "%";
    }

    return QString::number(value, 'f', decimals);
}

//解析csv，可能有引号、逗号
static QStringList parseCsvLine(const QString &line)
{
    QStringList fields;
    QString field;
    bool inQuote = false;

    for (int i = 0; i < line.size(); ++i) {
        QChar ch = line.at(i);

        if (ch == '"') {
            if (inQuote && i + 1 < line.size() && line.at(i + 1) == '"') {
                field.append('"');
                ++i;
            } else {
                inQuote = !inQuote;
            }
        } else if (ch == ',' && !inQuote) {
            fields.append(field.trimmed());
            field.clear();
        } else {
            field.append(ch);
        }
    }

    fields.append(field.trimmed());
    return fields;
}

//把 Ultralytics 原始训练日志变得更适合界面显示
static QString formatTrainingProgressLine(const QString &line)
{
    QString text = line.trimmed();

    if (text.contains("Starting training for", Qt::CaseInsensitive)) {
        return "\n===== 训练过程 =====\n" + text;
    }

    if (text.contains("epochs completed", Qt::CaseInsensitive)) {
        return "训练耗时: " + text;
    }

    if (text.startsWith("Validating", Qt::CaseInsensitive)) {
        return "正在验证最佳模型...";
    }

    // Ultralytics 每轮训练行，在匹配 YOLO 每一轮训练输出，例如：
    // 1/5 0.65G 1.168 2.091 1.279 12 640
    static QRegularExpression epochLine(
        "^(\\d+)/(\\d+)\\s+\\S+\\s+(\\S+)\\s+(\\S+)\\s+(\\S+)\\s+(\\S+)\\s+(\\S+).*$"
        );
    QRegularExpressionMatch match = epochLine.match(text);
    //取出 epoch、loss、图片尺寸等信息
    if (match.hasMatch()) {
        return QString("Epoch %1/%2 | box_loss=%3 | cls_loss=%4 | dfl_loss=%5 | instances=%6 | imgsz=%7")
            .arg(match.captured(1))
            .arg(match.captured(2))
            .arg(match.captured(3))
            .arg(match.captured(4))
            .arg(match.captured(5))
            .arg(match.captured(6))
            .arg(match.captured(7));
    }

    return QString();
}


MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
    , trainProcess(new QProcess(this))  //训练 Python 进程
    , detectProcess(new QProcess(this))  //目标检测 Python 进程
    , datasetProcess(new QProcess(this))    //生成数据集 Python 进程
    , quantizeProcess(new QProcess(this))   //模型量化 Python 进程

{
    ui->setupUi(this);

    resetLossCurveVisualization();
    //滚轮
    QScrollArea *rightScrollArea = new QScrollArea(this);
    rightScrollArea->setWidgetResizable(true);
    rightScrollArea->setFrameShape(QFrame::NoFrame);
    rightScrollArea->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    rightScrollArea->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);

    ui->horizontalLayout_4->removeWidget(ui->rightPanel);
    rightScrollArea->setWidget(ui->rightPanel);

    ui->horizontalLayout_4->addWidget(rightScrollArea);
    ui->horizontalLayout_4->setStretch(0, 5);
    ui->horizontalLayout_4->setStretch(1, 3);

    //量化页面控件设置
    ui->quantLogEdit->setReadOnly(true);
    ui->quantProgressBar->setValue(0);  //进度条

    ui->quantFormatComboBox->clear();
    ui->quantFormatComboBox->addItem("onnxruntime");    //量化途径

    ui->quantImgszSpinBox->setMinimum(32);
    ui->quantImgszSpinBox->setMaximum(2048);
    ui->quantImgszSpinBox->setSingleStep(32);
    ui->quantImgszSpinBox->setValue(640);   //量化尺寸设置，默认640

    ui->quantBatchSpinBox->setMinimum(1);
    ui->quantBatchSpinBox->setMaximum(64);
    ui->quantBatchSpinBox->setValue(1); //量化batch设置，默认1

    ui->quantDeviceEdit->setText("cpu");

    //量化页面按钮绑定
    connect(ui->browseQuantModelBtn, &QPushButton::clicked,
            this, &MainWindow::browseQuantModelFile);

    connect(ui->browseQuantDataBtn, &QPushButton::clicked,
            this, &MainWindow::browseQuantDataFile);

    connect(ui->startQuantBtn, &QPushButton::clicked,
            this, &MainWindow::startQuantization);

    connect(quantizeProcess, &QProcess::readyReadStandardOutput,
            this, &MainWindow::readQuantOutput);

    connect(quantizeProcess, &QProcess::readyReadStandardError,
            this, &MainWindow::readQuantError);

    connect(quantizeProcess,
            QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this,
            &MainWindow::onQuantFinished);


    ui->imageView->setScaledContents(false);    //不能让 QLabel 自动拉伸图片
    ui->plainTextEdit->setReadOnly(true);   //训练/数据集生成日志只读

    ui->detectBackendComboBox->clear();
    ui->detectBackendComboBox->addItem("Python加载模型(.pt)", "python");
    ui->detectBackendComboBox->addItem("C++加载量化ONNX(.onnx)", "cpp_onnx");

    ui->detectModelPathEdit->setText("D:/Study/projects/VOC2007/yolov8n.pt");

    // ===== 图像视图操作 =====
    connect(ui->zoomInBtn, &QPushButton::clicked,
            ui->imageView, &ImageView::zoomIn); //放大
    connect(ui->zoomOutBtn, &QPushButton::clicked,
            ui->imageView, &ImageView::zoomOut); //缩小
    connect(ui->resetViewBtn, &QPushButton::clicked,
            ui->imageView, &ImageView::resetView); //恢复
    connect(ui->rotateLeftBtn, &QPushButton::clicked,
            ui->imageView, &ImageView::rotateLeft); //左旋
    connect(ui->rotateRightBtn, &QPushButton::clicked,
            ui->imageView, &ImageView::rotateRight); //右旋

    // ===== 类别管理：加载 categories.json，没有则使用默认 VOC 20 类 =====
    loadClassNames();   //从 categories.json 读类别
    refreshCategoryList();  //把类别显示到右侧列表

    connect(ui->addCategoryBtn, &QPushButton::clicked,
            this, &MainWindow::addCategory);

    connect(ui->deleteCategoryBtn, &QPushButton::clicked,
            this, &MainWindow::deleteCategory);

    // ===== 数据集划分比例：训练集和验证集保持互补，总和为 100% =====
    //训练集比例变了 -> 验证集比例自动变成 100 - 训练集比例
    connect(ui->trainRatioSpinBox, qOverload<int>(&QSpinBox::valueChanged),
            this, [=](int value){
                QSignalBlocker blocker(ui->valRatioSpinBox);//发出信号
                ui->valRatioSpinBox->setValue(100 - value);
            });

    connect(ui->valRatioSpinBox, qOverload<int>(&QSpinBox::valueChanged),
            this, [=](int value){
                QSignalBlocker blocker(ui->trainRatioSpinBox);
                ui->trainRatioSpinBox->setValue(100 - value);
            });

    // ===== 菜单 =====
    QMenu *fileMenu = menuBar()->addMenu("File");

    QAction *openAct = new QAction("Open Image", this);
    // QAction *saveAct = new QAction("Save Annotation", this);

    fileMenu->addAction(openAct);
    // fileMenu->addAction(saveAct);

    connect(openAct, &QAction::triggered, this, &MainWindow::openImage);
    // connect(saveAct, &QAction::triggered, this, &MainWindow::saveAnnotations);

    // ===== 训练参数相关 =====
    connect(ui->browseDataBtn, &QPushButton::clicked,
            this, &MainWindow::browseDataFile);

    connect(ui->trainBtn, &QPushButton::clicked,
            this, &MainWindow::startTraining);

    connect(trainProcess, &QProcess::readyReadStandardOutput,
            this, &MainWindow::readTrainOutput);

    connect(trainProcess, &QProcess::readyReadStandardError,
            this, &MainWindow::readTrainError);

    connect(trainProcess,
            QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this,
            &MainWindow::onTrainFinished);

    // ===== 标注框同步：新增、移动、缩放、改类别后，刷新右侧列表并保存 =====
    connect(ui->imageView, &ImageView::boxCreated, this, [=](BBox){
        refreshAnnotationList();    //刷新标注列表
        refreshCategoryList();  //刷新类别列表
        saveAnnotations();  //自动保存标注
    });

    connect(ui->imageView, &ImageView::boxesChanged, this, [=](){
        refreshAnnotationList();
        refreshCategoryList();
        saveAnnotations();
    });

    //图中选中某框
    connect(ui->imageView, &ImageView::boxSelected, this, [=](int index){
        QSignalBlocker blocker(ui->listWidget);
        if (index >= 0) {
            for (int row = 0; row < ui->listWidget->count(); ++row) {
                QListWidgetItem *item = ui->listWidget->item(row);
                if (item && item->data(Qt::UserRole).toInt() == index) {
                    ui->listWidget->setCurrentRow(row); //列表也同步选中对应那一条
                    return;
                }
            }
        }

        ui->listWidget->clearSelection();
        ui->listWidget->setCurrentRow(-1);
    });

    // 列表选中某一条标注时，同步选中图片中的框。图像信息行不对应标注框。
    connect(ui->listWidget, &QListWidget::currentRowChanged, this, [=](int row){
        QListWidgetItem *item = ui->listWidget->item(row);
        if (!item) {
            ui->imageView->setSelectedIndex(-1);
            return;
        }

        int boxIndex = item->data(Qt::UserRole).toInt();
        ui->imageView->setSelectedIndex(boxIndex);
    });

    // ===== 生成数据集 =====
    connect(ui->data, &QPushButton::clicked,
            this, &MainWindow::generateDataset);

    connect(datasetProcess, &QProcess::readyReadStandardOutput,
            this, &MainWindow::readDatasetOutput);

    connect(datasetProcess, &QProcess::readyReadStandardError,
            this, &MainWindow::readDatasetError);

    connect(datasetProcess,
            QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this,
            &MainWindow::onDatasetFinished);

    //目标检测
    connect(ui->detectBtn, &QPushButton::clicked,
            this, &MainWindow::detectWholeImage);

    connect(detectProcess, &QProcess::readyReadStandardOutput,
            this, &MainWindow::readDetectOutput);

    connect(detectProcess, &QProcess::readyReadStandardError,
            this, &MainWindow::readDetectError);

    connect(detectProcess,
            QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this,
            &MainWindow::onDetectFinished);

    // ===== 删除标注 =====
    connect(ui->deleteBtn, &QPushButton::clicked, this, [=](){
        int row = ui->listWidget->currentRow();
        QListWidgetItem *item = ui->listWidget->item(row);
        if (!item) {
            return;
        }

        int boxIndex = item->data(Qt::UserRole).toInt();    //取出它对应的 boxIndex
        if (boxIndex >= 0) {
            ui->imageView->removeBox(boxIndex); //删除，发出 boxesChanged() 信号
        } else {
            QMessageBox::information(this, "提示", "请选择一条标注信息后再删除。");
        }
    });

    // this->resize(1280, 800);
    ui->imageView->setMaximumSize(16777215, 780);

    // ===== 检测模型选择 =====
    connect(ui->pushButton, &QPushButton::clicked,
            this, &MainWindow::browseDetectModelFile);
}

MainWindow::~MainWindow()
{
    delete ui;
}
//清空曲线
void MainWindow::resetLossCurveVisualization()
{
    ui->lossCurveWidget->clearCurves();
}

void MainWindow::updateLossCurveVisualization(const QString &saveDir)
{
    QString csvPath = QDir(saveDir).filePath("results.csv");
    QFile file(csvPath);

    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        ui->plainTextEdit->appendPlainText("未找到 results.csv，无法绘制损失曲线: " + csvPath);
        resetLossCurveVisualization();
        return;
    }

    //读取表头，空则返回
    QTextStream in(&file);
    if (in.atEnd()) {
        resetLossCurveVisualization();
        return;
    }

    //读取表头，并解析
    QStringList headers = parseCsvLine(in.readLine());
    for (QString &header : headers) {
        header = header.trimmed();
    }

    //查找列索引，列名找到它在 CSV 中是第几列
    auto columnIndex = [&](const QString &name) {
        for (int i = 0; i < headers.size(); ++i) {
            if (headers[i].compare(name, Qt::CaseInsensitive) == 0) {
                return i;
            }
        }
        return -1;
    };

    const int trainBoxIndex = columnIndex("train/box_loss");
    const int trainClsIndex = columnIndex("train/cls_loss");
    const int trainDflIndex = columnIndex("train/dfl_loss");
    const int valBoxIndex = columnIndex("val/box_loss");
    const int valClsIndex = columnIndex("val/cls_loss");
    const int valDflIndex = columnIndex("val/dfl_loss");

    // 准备loss数组
    QVector<double> trainBoxLoss, trainClsLoss, trainDflLoss;
    QVector<double> valBoxLoss, valClsLoss, valDflLoss;

    //从某一行csv取值
    auto appendValue = [](const QStringList &fields, int index, QVector<double> &values) {
        if (index < 0 || index >= fields.size()) return;

        bool ok = false;
        double value = fields[index].trimmed().toDouble(&ok);//字符串变数字
        if (ok) values.append(value);
    };

    //逐行读取
    while (!in.atEnd()) {
        QString line = in.readLine().trimmed();
        if (line.isEmpty()) continue;

        QStringList fields = parseCsvLine(line);//解析一行
        appendValue(fields, trainBoxIndex, trainBoxLoss);
        appendValue(fields, trainClsIndex, trainClsLoss);
        appendValue(fields, trainDflIndex, trainDflLoss);
        appendValue(fields, valBoxIndex, valBoxLoss);
        appendValue(fields, valClsIndex, valClsLoss);
        appendValue(fields, valDflIndex, valDflLoss);
    }

    //构造曲线数据 curves
    QVector<LossCurveWidget::Curve> curves;

    if (!trainBoxLoss.isEmpty()) curves.append(LossCurveWidget::Curve{"train box", trainBoxLoss, QColor(220, 70, 70), Qt::SolidLine});
    if (!trainClsLoss.isEmpty()) curves.append(LossCurveWidget::Curve{"train cls", trainClsLoss, QColor(70, 150, 90), Qt::SolidLine});
    if (!trainDflLoss.isEmpty()) curves.append(LossCurveWidget::Curve{"train dfl", trainDflLoss, QColor(70, 110, 220), Qt::SolidLine});

    if (!valBoxLoss.isEmpty()) curves.append(LossCurveWidget::Curve{"val box", valBoxLoss, QColor(220, 70, 70), Qt::DashLine});
    if (!valClsLoss.isEmpty()) curves.append(LossCurveWidget::Curve{"val cls", valClsLoss, QColor(70, 150, 90), Qt::DashLine});
    if (!valDflLoss.isEmpty()) curves.append(LossCurveWidget::Curve{"val dfl", valDflLoss, QColor(70, 110, 220), Qt::DashLine});

    if (curves.isEmpty()) {
        ui->plainTextEdit->appendPlainText("results.csv 中未找到 loss 列，无法绘制损失曲线。");
        resetLossCurveVisualization();
        return;
    }

    ui->lossCurveWidget->setCurves(curves);
    ui->plainTextEdit->appendPlainText("已绘制训练损失曲线: " + csvPath);
}

//  类别
QString MainWindow::categoryConfigPath() const
{
    return QCoreApplication::applicationDirPath() + "/categories.json";
}

void MainWindow::loadClassNames()
{
    QStringList names;
    QFile file(categoryConfigPath());   //找到类别配置文件

    if (file.exists() && file.open(QIODevice::ReadOnly)) {
        QJsonParseError err;
        QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &err); // 读取整个 JSON 文件，并解析成 QJsonDocument
        file.close();
        //不报错继续
        if (err.error == QJsonParseError::NoError && doc.isArray()) {
            QJsonArray arr = doc.array();
            for (const QJsonValue &value : arr) {
                QString name = value.toString().trimmed();
                if (!name.isEmpty() && !names.contains(name, Qt::CaseInsensitive)) {
                    names.append(name);
                }
            }
        }
    }

    // 如果没有配置文件，ImageView 会保留默认 VOC 20 类
    if (!names.isEmpty()) {
        ui->imageView->setClassNames(names);
    }
}

void MainWindow::saveClassNames() const
{
    QJsonArray arr;
    for (const QString &name : ui->imageView->getClassNames()) {
        arr.append(name);
    }

    QFile file(categoryConfigPath());
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {   //如果原来有内容，先清空再写新内容
        QMessageBox::warning(nullptr, "提示", "类别配置文件保存失败。\n" + categoryConfigPath());
        return;
    }

    QJsonDocument doc(arr);
    file.write(doc.toJson(QJsonDocument::Indented));
    file.close();
}

void MainWindow::refreshCategoryList()
{
    QSignalBlocker blocker(ui->categoryListWidget);
    QString current;

    //先记住当前选中的类别，后面刷新完恢复选中
    if (ui->categoryListWidget->currentItem()) {
        current = ui->categoryListWidget->currentItem()->text();
    }

    ui->categoryListWidget->clear();    //清空
    QStringList names = ui->imageView->getClassNames();

    for (const QString &name : names) {
        int usedCount = ui->imageView->countBoxesByLabel(name); //统计当前图片中有多少个框用了这个类别
        QListWidgetItem *item = new QListWidgetItem(name);
        if (usedCount > 0) {
            item->setToolTip(QString("当前图片中有 %1 个标注框使用该类别").arg(usedCount));
        }
        ui->categoryListWidget->addItem(item);
    }

    int row = names.indexOf(current);
    if (row >= 0) {
        ui->categoryListWidget->setCurrentRow(row);
    } else if (ui->categoryListWidget->count() > 0) {
        ui->categoryListWidget->setCurrentRow(0);
    }
}

void MainWindow::addCategory()
{
    bool ok = false;
    QString name = QInputDialog::getText(
        this,
        "增加类别",
        "请输入新的类别名称：",
        QLineEdit::Normal,
        "",
        &ok
        ).trimmed();

    if (!ok) {
        return;
    }

    if (name.isEmpty()) {
        QMessageBox::warning(this, "提示", "类别名称不能为空。\n例如：person、car、helmet。");
        return;
    }

    if (!ui->imageView->addClassName(name)) {
        QMessageBox::warning(this, "提示", "该类别已经存在，不能重复添加。");
        return;
    }

    saveClassNames();
    refreshCategoryList();
    statusBar()->showMessage("已增加类别：" + name, 3000);    //状态栏提示 3 秒
}

void MainWindow::deleteCategory()
{
    QListWidgetItem *item = ui->categoryListWidget->currentItem();
    if (!item) {
        QMessageBox::warning(this, "提示", "请先在类别列表中选择要删除的类别。");
        return;
    }

    if (ui->imageView->getClassNames().size() <= 1) {
        QMessageBox::warning(this, "提示", "至少需要保留一个类别，不能删除最后一个类别。");
        return;
    }

    QString name = item->text().trimmed();
    int usedCount = ui->imageView->countBoxesByLabel(name);

    QString message = "确定要删除类别 [" + name + "] 吗？\n\n"
                      "删除后，新建标注和修改类别时将不再显示该类别。";

    if (usedCount > 0) {
        message += QString("\n\n注意：当前图片中有 %1 个标注框正在使用该类别。删除类别不会自动删除这些标注框，已有标注仍会保留在 JSON 中。")
                       .arg(usedCount);
    }

    // 弹出确认框
    QMessageBox::StandardButton ret = QMessageBox::question(
        this,
        "删除类别",
        message,
        QMessageBox::Yes | QMessageBox::No,
        QMessageBox::No
        );

    if (ret != QMessageBox::Yes) {
        return;
    }

    if (!ui->imageView->removeClassName(name)) {
        QMessageBox::warning(this, "提示", "类别删除失败，可能已经不存在。");
        return;
    }

    saveClassNames();
    refreshCategoryList();
    statusBar()->showMessage("已删除类别：" + name, 3000);
}

//生成标注列表显示文本
QString MainWindow::annotationItemText(const BBox &box) const
{
    return QString("%1 | x=%2, y=%3, w=%4, h=%5")
        .arg(box.label)
        .arg(box.rect.x())
        .arg(box.rect.y())
        .arg(box.rect.width())
        .arg(box.rect.height());
}

void MainWindow::refreshAnnotationList()
{
    QSignalBlocker blocker(ui->listWidget);

    int selected = ui->imageView->getSelectedIndex();
    QList<BBox> boxes = ui->imageView->getBoxes();  //BBox 是在 ImageView.h 里定义的结构体，获取框信息

    ui->listWidget->clear();

    //如果当前已经打开图片，就先添加一行图片信息
    if (!currentImagePath.isEmpty()) {
        QFileInfo imgInfo(currentImagePath);
        QPixmap pix(currentImagePath);

        QString imageText;
        if (!pix.isNull()) {
            imageText = QString("图像 | %1 | 尺寸: %2 x %3 | 标注数: %4")
                            .arg(imgInfo.fileName())
                            .arg(pix.width())
                            .arg(pix.height())
                            .arg(boxes.size());
        } else {
            imageText = QString("图像 | %1 | 标注数: %2")
                            .arg(imgInfo.fileName())
                            .arg(boxes.size());
        }

        QListWidgetItem *imageItem = new QListWidgetItem(imageText);
        imageItem->setData(Qt::UserRole, -1);   //图片信息行不对应任何标注框，所以存 -1
        imageItem->setFlags(imageItem->flags() & ~Qt::ItemIsSelectable);    //它不可选中
        ui->listWidget->addItem(imageItem);
    }

    for (int i = 0; i < boxes.size(); ++i) {
        QListWidgetItem *item = new QListWidgetItem(
            QString("标注 %1 | %2").arg(i + 1).arg(annotationItemText(boxes[i]))
            );
        item->setData(Qt::UserRole, i);
        ui->listWidget->addItem(item);
    }

    //恢复选中状态
    if (selected >= 0) {
        for (int row = 0; row < ui->listWidget->count(); ++row) {
            QListWidgetItem *item = ui->listWidget->item(row);
            if (item && item->data(Qt::UserRole).toInt() == selected) {
                ui->listWidget->setCurrentRow(row);
                break;
            }
        }
    }
}

void MainWindow::openImage()
{
    QString file = QFileDialog::getOpenFileName(
        this,
        "Open Image",
        "D:/Study/projects/VOC2007/VOCdevkit_train/VOC2007/JPEGImages",
        "Images (*.png *.jpg *.jpeg)"
        );

    if (file.isEmpty()) return;

    currentImagePath = file;

    qDebug() << "打开：" << file;

    QPixmap pix(file);

    if (pix.isNull()) {
        qDebug() << "加载失败";
        return;
    }

    ui->listWidget->clear();   // 清空右侧列表
    ui->imageView->setImage(pix);
    refreshAnnotationList();
    refreshCategoryList();
}

void MainWindow::saveAnnotations()
{
    if (currentImagePath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先打开一张图片。");
        return;
    }

    auto boxes = ui->imageView->getBoxes();

    //获取图片信息
    QFileInfo imgInfo(currentImagePath);
    QPixmap pix(currentImagePath);

    if (pix.isNull()) {
        QMessageBox::critical(this, "错误", "当前图片读取失败，无法保存标注。");
        return;
    }

    // 固定保存目录
    QString annotationsDir = "D:/Study/projects/VOC2007/annotations";

    QDir dir;
    if (!dir.exists(annotationsDir)) {
        if (!dir.mkpath(annotationsDir)) {
            QMessageBox::critical(this, "错误", "annotations 文件夹创建失败。");
            return;
        }
    }

    // 图片保存路径：D:/Study/projects/VOC2007/annotations/原图片名
    QString targetImagePath = annotationsDir + "/" + imgInfo.fileName();

    // 如果原图不在 annotations 文件夹里，则复制过去
    if (QDir::toNativeSeparators(currentImagePath) != QDir::toNativeSeparators(targetImagePath)) {
        if (QFile::exists(targetImagePath)) {
            QFile::remove(targetImagePath);
        }

        if (!QFile::copy(currentImagePath, targetImagePath)) {
            QMessageBox::critical(this, "错误", "图片复制到 annotations 文件夹失败。");
            return;
        }
    }

    // JSON 保存路径：D:/Study/projects/VOC2007/annotations/原图片名.json
    QString jsonPath = annotationsDir + "/" + imgInfo.completeBaseName() + ".json";

    QJsonArray arr;

    //写成 JSON
    for (const auto &box : boxes) {
        QRect rect = box.rect;

        QJsonObject obj;
        obj["x"] = rect.x();
        obj["y"] = rect.y();
        obj["w"] = rect.width();
        obj["h"] = rect.height();
        obj["label"] = box.label;

        arr.append(obj);
    }

    QJsonObject root;
    root["image"] = imgInfo.fileName();
    root["imagePath"] = targetImagePath;
    root["imageWidth"] = pix.width();
    root["imageHeight"] = pix.height();
    root["annotations"] = arr;

    QJsonDocument doc(root);

    QFile f(jsonPath);
    if (f.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        f.write(doc.toJson(QJsonDocument::Indented));
        f.close();

        statusBar()->showMessage("标注已自动保存: " + jsonPath, 5000);

        qDebug() << "标注已自动保存:" << jsonPath;
        qDebug() << "图片已保存到:" << targetImagePath;
    } else {
        QMessageBox::critical(this, "错误", "JSON 文件保存失败。");
    }
}

void MainWindow::runYOLO(QString imagePath)
{
    if (detectProcess->state() != QProcess::NotRunning) {
        QMessageBox::warning(this, "提示", "检测正在进行中，请勿重复启动。");
        return;
    }

    if (imagePath.isEmpty()) {
        QMessageBox::warning(this, "提示", "图片路径为空。");
        return;
    }

    QString modelPath = ui->detectModelPathEdit->text().trimmed();

    if (modelPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择检测模型文件(.pt)。");
        return;
    }

    if (!QFile::exists(modelPath)) {
        QMessageBox::warning(this, "提示", "检测模型文件不存在，请重新选择。");
        return;
    }

    detectOutputBuffer.clear();
    detectErrorBuffer.clear();

    QString program = "D:/Study/Anaconda/envs/Yolo/python.exe";

    QStringList arguments;
    arguments << "D:/Study/projects/VOC2007/detect.py"
              << imagePath
              << modelPath;

    detectProcess->setProgram(program);
    detectProcess->setArguments(arguments);
    detectProcess->setWorkingDirectory("D:/Study/projects/VOC2007");

    detectProcess->start();

    if (!detectProcess->waitForStarted(3000)) {
        QMessageBox::critical(this, "错误", "YOLO检测进程启动失败。");
        return;
    }

    statusBar()->showMessage("Python目标检测正在运行...", 3000);
}

void MainWindow::readDetectOutput()
{
    detectOutputBuffer += QString::fromUtf8(detectProcess->readAllStandardOutput());
}

void MainWindow::readDetectError()
{
    detectErrorBuffer += QString::fromUtf8(detectProcess->readAllStandardError());
}

void MainWindow::onDetectFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    if (exitStatus != QProcess::NormalExit || exitCode != 0) {
        QMessageBox::critical(this, "检测失败",
                              "模型推理失败，请检查模型路径或Python报错信息。\n\n"
                                  + detectErrorBuffer);
        return;
    }

    QList<QByteArray> lines = detectOutputBuffer.toUtf8().split('\n');

    QByteArray jsonLine;
    for (int i = lines.size() - 1; i >= 0; --i) {
        QByteArray line = lines[i].trimmed();
        if (line.startsWith("[") && line.endsWith("]")) {
            jsonLine = line;
            break;
        }
    }

    QJsonDocument doc = QJsonDocument::fromJson(jsonLine);

    if (doc.isNull() || !doc.isArray()) {
        QMessageBox::warning(this, "提示", "检测结果解析失败，Python输出不是标准JSON。");
        return;
    }

    QJsonArray arr = doc.array();

    QList<BBox> detectedBoxes;

    for (const auto &value : arr) {
        QJsonObject obj = value.toObject();

        double x1 = obj["x1"].toDouble();
        double y1 = obj["y1"].toDouble();
        double x2 = obj["x2"].toDouble();
        double y2 = obj["y2"].toDouble();

        QString label = obj["class"].toString();
        double conf = obj["conf"].toDouble();

        BBox box;
        box.rect = QRect(
            static_cast<int>(x1),
            static_cast<int>(y1),
            static_cast<int>(x2 - x1),
            static_cast<int>(y2 - y1)
            );
        box.label = QString("%1 (%2)").arg(label).arg(conf, 0, 'f', 2);

        detectedBoxes.append(box);
    }

    ui->imageView->setBoxes(detectedBoxes);
    refreshAnnotationList();
    refreshCategoryList();

    if (detectedBoxes.isEmpty()) {
        QMessageBox::information(this, "检测结果", "没有检测到目标。");
    } else {
        statusBar()->showMessage(QString("检测完成，共检测到 %1 个目标").arg(detectedBoxes.size()), 5000);
    }
}

void MainWindow::browseDataFile()
{
    QString file = QFileDialog::getOpenFileName(
        this,
        "选择 data.yaml",
        "D:/Study/projects/VOC2007/dataset",
        "YAML Files (*.yaml *.yml)"
        );

    if (file.isEmpty()) return;

    ui->dataPathEdit->setText(file);
}

void MainWindow::startTraining()
{
    if (trainProcess->state() != QProcess::NotRunning) {
        QMessageBox::warning(this, "提示", "训练正在进行中，请勿重复启动。");
        return;
    }

    //从界面控件中读取参数
    QString dataPath = ui->dataPathEdit->text().trimmed();
    QString modelPath = ui->modelComboBox->currentText().trimmed();
    int epochs = ui->epochsSpinBox->value();
    int imgsz = ui->imgszSpinBox->value();
    int batch = ui->batchSpinBox->value();
    QString project = ui->projectEdit->text().trimmed();
    QString name = ui->nameEdit->text().trimmed();

    if (dataPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择 data.yaml 文件。");
        return;
    }

    if (project.isEmpty()) {
        QMessageBox::warning(this, "提示", "请填写训练输出目录。");
        return;
    }

    if (name.isEmpty()) {
        QMessageBox::warning(this, "提示", "请填写实验名称。");
        return;
    }

    ui->plainTextEdit->clear();
    resetLossCurveVisualization();
    trainBuffer.clear();
    epochHeaderShown = false;

    //启动信息输入
    ui->plainTextEdit->appendPlainText("===== 训练任务 =====");
    ui->plainTextEdit->appendPlainText("数据集: " + dataPath);
    ui->plainTextEdit->appendPlainText("模型: " + modelPath);
    ui->plainTextEdit->appendPlainText(QString("参数: epochs=%1, imgsz=%2, batch=%3")
                                           .arg(epochs)
                                           .arg(imgsz)
                                           .arg(batch));
    ui->plainTextEdit->appendPlainText("输出目录: " + project + "/" + name);
    ui->plainTextEdit->appendPlainText("\n正在启动训练进程...");

    QString program = "D:/Study/Anaconda/envs/Yolo/python.exe";

    //构建参数列表
    QStringList arguments;
    arguments << "D:/Study/projects/VOC2007/train.py"
              << dataPath
              << modelPath
              << QString::number(epochs)
              << QString::number(imgsz)
              << QString::number(batch)
              << project
              << name;

    //设置到 trainProcess
    trainProcess->setProgram(program);
    trainProcess->setArguments(arguments);
    trainProcess->setWorkingDirectory("D:/Study/projects/VOC2007");

    trainProcess->start();

    //3秒内没启动成功则出问题
    if (!trainProcess->waitForStarted(3000)) {
        ui->plainTextEdit->appendPlainText("训练进程启动失败！");
        QMessageBox::critical(this, "错误", "训练进程启动失败。");
        return;
    }

    ui->plainTextEdit->appendPlainText("训练进程已启动。");
}

void MainWindow::readTrainOutput()
{
    //从 Python 子进程的标准输出中读取全部新内容
    QByteArray data = trainProcess->readAllStandardOutput();

    // 按 UTF-8 解码
    QString text = QString::fromUtf8(data);
    if (text.isEmpty()) return;

    // 追加到缓存，按行处理
    trainBuffer += text;

    //只要缓存中有换行符，就取出一整行来处理
    while (trainBuffer.contains('\n')) {
        int index = trainBuffer.indexOf('\n');
        QString line = trainBuffer.left(index);
        trainBuffer.remove(0, index + 1);

        //函数会去掉 ANSI 控制字符、回车符，并压缩空格
        line = cleanTrainLine(line);

        if (line.isEmpty()) continue;

        // 识别训练结束 JSON
        if (line.contains("TRAIN_FINISHED:")) {
            int pos = line.indexOf("TRAIN_FINISHED:");
            QString jsonPart = line.mid(pos + QString("TRAIN_FINISHED:").length()).trimmed();

            QJsonParseError err;
            QJsonDocument doc = QJsonDocument::fromJson(jsonPart.toUtf8(), &err);

            if (err.error == QJsonParseError::NoError && doc.isObject()) {
                QJsonObject obj = doc.object();
                QString status = obj["status"].toString();

                if (status == "success") {  //读取结果目录、最佳模型、最后模型、性能指标
                    QString saveDir = obj["save_dir"].toString();
                    QString bestModel = obj["best_model"].toString();
                    QString lastModel = obj["last_model"].toString();
                    QJsonObject metrics = obj["metrics"].toObject();
                    QJsonObject database = obj["database"].toObject();

                    updateLossCurveVisualization(saveDir);

                    ui->plainTextEdit->appendPlainText("\n===== 最终性能指标 =====");

                    if (!metrics.isEmpty()) {
                        ui->plainTextEdit->appendPlainText("Precision: " + formatJsonNumber(metrics, "precision", 4, true));
                        ui->plainTextEdit->appendPlainText("Recall: " + formatJsonNumber(metrics, "recall", 4, true));
                        ui->plainTextEdit->appendPlainText("mAP@0.5: " + formatJsonNumber(metrics, "map50", 4, true));
                        ui->plainTextEdit->appendPlainText("mAP@0.5:0.95: " + formatJsonNumber(metrics, "map50_95", 4, true));

                        ui->plainTextEdit->appendPlainText("\n===== 最后一轮 Loss =====");
                        ui->plainTextEdit->appendPlainText("Train box/cls/dfl: "
                                                           + formatJsonNumber(metrics, "train_box_loss") + " / "
                                                           + formatJsonNumber(metrics, "train_cls_loss") + " / "
                                                           + formatJsonNumber(metrics, "train_dfl_loss"));
                        ui->plainTextEdit->appendPlainText("Val box/cls/dfl: "
                                                           + formatJsonNumber(metrics, "val_box_loss") + " / "
                                                           + formatJsonNumber(metrics, "val_cls_loss") + " / "
                                                           + formatJsonNumber(metrics, "val_dfl_loss"));
                    } else {
                        ui->plainTextEdit->appendPlainText("未读取到 results.csv 中的性能指标。");
                    }

                    ui->plainTextEdit->appendPlainText("\n===== 输出文件 =====");
                    ui->plainTextEdit->appendPlainText("结果目录: " + saveDir);
                    if (!bestModel.isEmpty()) {
                        ui->plainTextEdit->appendPlainText("最佳模型: " + bestModel);
                    }
                    if (!lastModel.isEmpty()) {
                        ui->plainTextEdit->appendPlainText("最后模型: " + lastModel);
                    }

                    ui->plainTextEdit->appendPlainText("\n===== 数据库保存 =====");
                    QString dbStatus = database["status"].toString();
                    if (dbStatus == "success") {
                        QString tableName = database["table"].toString();
                        int recordId = database["id"].toInt();
                        ui->plainTextEdit->appendPlainText("保存状态: 成功");
                        ui->plainTextEdit->appendPlainText("数据表: " + tableName);
                        ui->plainTextEdit->appendPlainText("记录ID: " + QString::number(recordId));
                    } else if (dbStatus == "failed") {
                        ui->plainTextEdit->appendPlainText("保存状态: 失败");
                        ui->plainTextEdit->appendPlainText("错误信息: " + database["error"].toString());
                    } else {
                        ui->plainTextEdit->appendPlainText("保存状态: 未返回数据库保存结果");
                    }
                } else {
                    QString error = obj["error"].toString();
                    ui->plainTextEdit->appendPlainText("\n===== 训练失败 =====");
                    ui->plainTextEdit->appendPlainText("错误信息：" + error);
                }
            }

            continue;
        }

        // 如果不是训练结束 JSON，就格式化 epoch 行
        QString formattedLine = formatTrainingProgressLine(line);
        if (!formattedLine.isEmpty()) {
            ui->plainTextEdit->appendPlainText(formattedLine);
            continue;
        }

        if (shouldKeepTrainLine(line)) {
            ui->plainTextEdit->appendPlainText(line);
        }
    }
}

void MainWindow::readTrainError()
{
    QByteArray data = trainProcess->readAllStandardError();
    QString text = QString::fromUtf8(data);

    if (text.isEmpty()) return;

    text = cleanTrainLine(text);

    //显示到训练日志框
    if (!text.isEmpty()) {
        ui->plainTextEdit->appendPlainText("[Error] " + text);
    }
}

//只要 Python 进程结束，都会触发
void MainWindow::onTrainFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    ui->plainTextEdit->appendPlainText("\n===== 训练进程结束 =====");
    ui->plainTextEdit->appendPlainText("exitCode = " + QString::number(exitCode));

    if (exitStatus == QProcess::NormalExit) {
        ui->plainTextEdit->appendPlainText("进程正常结束。");
        statusBar()->showMessage("训练已结束", 5000);
    } else {
        ui->plainTextEdit->appendPlainText("进程异常结束。");
        statusBar()->showMessage("训练异常结束", 5000);
    }
}

QString MainWindow::cleanTrainLine(const QString &line)
{
    QString text = line;

    // 去掉 ANSI 转义序列
    static QRegularExpression ansiEscape("\\x1B\\[[0-9;]*[A-Za-z]");
    text.remove(ansiEscape);

    // 去掉回车符
    text.remove('\r');

    // 把连续空白压成一个空格，便于匹配
    text = text.simplified();

    return text;
}
bool MainWindow::shouldKeepTrainLine(const QString &line)
{
    QString text = line.trimmed();

    if (text.isEmpty()) return false;

    // ===== 丢弃下载/刷新/无意义行 =====
    if (text.contains("Downloading", Qt::CaseInsensitive)) return false;
    if (text.contains("AMP: running", Qt::CaseInsensitive)) return false;
    if (text.contains("Fast image access", Qt::CaseInsensitive)) return false;
    if (text.contains("Scanning", Qt::CaseInsensitive)) return false;
    if (text.contains("optimizer:", Qt::CaseInsensitive)) return false;
    if (text.contains("Transferred ", Qt::CaseInsensitive)) return false;
    if (text.contains("Freezing layer", Qt::CaseInsensitive)) return false;
    if (text.contains("Plotting labels", Qt::CaseInsensitive)) return false;
    if (text.contains("Image sizes", Qt::CaseInsensitive)) return false;
    if (text.contains("Using ") && text.contains("dataloader")) return false;
    if (text.contains("Logging results to", Qt::CaseInsensitive)) return false;
    if (text.contains("New https://pypi.org", Qt::CaseInsensitive)) return false;

    //过滤进度条或乱码边框字符
    if (text.contains("鈹") || text.contains("━") || text.contains("─") || text.contains("╸")) return false;

    static QRegularExpression percentLine("^\\d+%.*$");
    if (percentLine.match(text).hasMatch()) return false;

    // ===== 保留少量额外警告信息，其余训练过程由 formatTrainingProgressLine 和 TRAIN_FINISHED JSON 统一展示 =====
    if (text.contains("WARNING", Qt::CaseInsensitive)) return true;
    if (text.contains("Error", Qt::CaseInsensitive)) return true;

    return false;
}

void MainWindow::generateDataset()
{
    if (datasetProcess->state() != QProcess::NotRunning) {
        QMessageBox::warning(this, "提示", "数据集正在生成中，请勿重复启动。");
        return;
    }

    ui->plainTextEdit->appendPlainText("\n===== 开始生成数据集 =====");

    QString program = "D:/Study/Anaconda/envs/Yolo/python.exe";
    QString scriptPath = "D:/Study/projects/VOC2007/convert_dataset.py";
    QString categoryPath = categoryConfigPath();
    int trainRatioPercent = ui->trainRatioSpinBox->value();
    double trainRatio = trainRatioPercent / 100.0;

    saveClassNames();

    datasetProcess->setProgram(program);
    datasetProcess->setArguments({scriptPath, categoryPath, QString::number(trainRatio, 'f', 4)});
    datasetProcess->setWorkingDirectory("D:/Study/projects/VOC2007");

    datasetProcess->start();

    if (!datasetProcess->waitForStarted(3000)) {
        ui->plainTextEdit->appendPlainText("数据集生成进程启动失败！");
        QMessageBox::critical(this, "错误", "数据集生成进程启动失败。");
        return;
    }

    ui->plainTextEdit->appendPlainText("数据集生成进程已启动。");
}

void MainWindow::readDatasetOutput()
{
    QByteArray data = datasetProcess->readAllStandardOutput();
    QString text = QString::fromLocal8Bit(data);

    if (text.isEmpty()) return;

    ui->plainTextEdit->appendPlainText(text.trimmed());
}

void MainWindow::readDatasetError()
{
    QByteArray data = datasetProcess->readAllStandardError();
    QString text = QString::fromLocal8Bit(data);

    if (text.isEmpty()) return;

    ui->plainTextEdit->appendPlainText("[Dataset Error] " + text.trimmed());
}

void MainWindow::onDatasetFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    ui->plainTextEdit->appendPlainText("===== 数据集生成结束 =====");
    ui->plainTextEdit->appendPlainText("exitCode = " + QString::number(exitCode));

    QString yamlPath = "D:/Study/projects/VOC2007/dataset/data.yaml";

    if (exitStatus == QProcess::NormalExit && exitCode == 0) {
        ui->plainTextEdit->appendPlainText("数据集生成成功。");
        statusBar()->showMessage("数据集生成完成", 5000);

        if (QFile::exists(yamlPath)) {
            ui->dataPathEdit->setText(yamlPath);
            ui->plainTextEdit->appendPlainText("已自动填入 data.yaml:");
            ui->plainTextEdit->appendPlainText(yamlPath);
        } else {
            ui->plainTextEdit->appendPlainText("未找到 data.yaml，请手动检查输出目录。");
        }
    } else {
        ui->plainTextEdit->appendPlainText("数据集生成失败。");
        statusBar()->showMessage("数据集生成失败", 5000);
    }
}

void MainWindow::browseDetectModelFile()
{
    QString file = QFileDialog::getOpenFileName(
        this,
        "选择检测模型",
        "D:/Study/projects/VOC2007/runs/train",
        "Model Files (*.pt *.onnx *.engine *.xml);;All Files (*.*)"
        );

    if (file.isEmpty()) return;

    ui->detectModelPathEdit->setText(file);

    QFileInfo modelInfo(file);
    if (modelInfo.suffix().compare("onnx", Qt::CaseInsensitive) == 0) {
        ui->detectBackendComboBox->setCurrentIndex(
            ui->detectBackendComboBox->findData("cpp_onnx")
            );
    } else if (modelInfo.suffix().compare("pt", Qt::CaseInsensitive) == 0) {
        ui->detectBackendComboBox->setCurrentIndex(
            ui->detectBackendComboBox->findData("python")
            );
    }
}

void MainWindow::detectWholeImage()
{
    if (currentImagePath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先打开一张图片。");
        return;
    }

    QString modelPath = ui->detectModelPathEdit->text().trimmed();
    if (modelPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择检测模型文件。");
        return;
    }

    QString backend = ui->detectBackendComboBox->currentData().toString();
    if (backend == "cpp_onnx") {
        QFileInfo modelInfo(modelPath);
        if (modelInfo.suffix().compare("onnx", Qt::CaseInsensitive) != 0) {
            QMessageBox::warning(this, "提示", "C++量化推理需要选择 .onnx 模型文件。");
            return;
        }
        runCppOnnxDetection();
    } else {
        QFileInfo modelInfo(modelPath);
        if (modelInfo.suffix().compare("onnx", Qt::CaseInsensitive) == 0) {
            QMessageBox::warning(this, "提示", "当前选择的是 Python 推理方式，请选择 .pt 模型，或将推理方式切换为 C++加载量化ONNX。");
            return;
        }
        runYOLO(currentImagePath);
    }
}

void MainWindow::browseQuantModelFile()
{
    QString file = QFileDialog::getOpenFileName(
        this,
        "选择需要量化的模型",
        "D:/Study/projects/VOC2007/runs/train",
        "PyTorch Model (*.pt);;All Files (*.*)"
        );

    if (file.isEmpty()) return;

    ui->quantModelPathEdit->setText(file);
}

void MainWindow::browseQuantDataFile()
{
    QString file = QFileDialog::getOpenFileName(
        this,
        "选择 data.yaml",
        "D:/Study/projects/VOC2007/dataset",
        "YAML Files (*.yaml *.yml)"
        );

    if (file.isEmpty()) return;

    ui->quantDataPathEdit->setText(file);
}

void MainWindow::startQuantization()
{
    //防止重复点击启动量化按钮
    if (quantizeProcess->state() != QProcess::NotRunning) {
        QMessageBox::warning(this, "提示", "模型量化正在进行中，请勿重复启动。");
        return;
    }
    //获取参数
    QString modelPath = ui->quantModelPathEdit->text().trimmed();
    QString dataPath = ui->quantDataPathEdit->text().trimmed();
    QString format = ui->quantFormatComboBox->currentText().trimmed();
    int imgsz = ui->quantImgszSpinBox->value();
    int batch = ui->quantBatchSpinBox->value();
    QString device = ui->quantDeviceEdit->text().trimmed();

    if (modelPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择需要量化的模型。");
        return;
    }

    if (!QFile::exists(modelPath)) {
        QMessageBox::warning(this, "提示", "模型文件不存在。");
        return;
    }

    if (dataPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择 data.yaml。");
        return;
    }

    if (!QFile::exists(dataPath)) {
        QMessageBox::warning(this, "提示", "data.yaml 不存在。");
        return;
    }

    if (device.isEmpty()) {
        device = "cpu";
    }

    ui->quantLogEdit->clear();
    ui->quantProgressBar->setValue(0);  //进度条设置为0
    ui->quantLogEdit->appendPlainText("===== 开始模型量化 =====");
    ui->quantLogEdit->appendPlainText("量化类型: 训练后量化 PTQ");
    ui->quantLogEdit->appendPlainText("量化途径: ONNX Runtime 静态 QOperator 量化");
    ui->quantLogEdit->appendPlainText("输出格式: INT8 ONNX 模型");

    QString program = "D:/Study/Anaconda/envs/Yolo/python.exe";

    QStringList arguments;
    arguments << "D:/Study/projects/VOC2007/quantize.py"
              << "--model" << modelPath
              << "--data" << dataPath
              << "--format" << format
              << "--imgsz" << QString::number(imgsz)
              << "--batch" << QString::number(batch)
              << "--device" << device
              << "--int8";

    quantizeProcess->setProgram(program);
    quantizeProcess->setArguments(arguments);
    quantizeProcess->setWorkingDirectory("D:/Study/projects/VOC2007");

    quantizeProcess->start();

    if (!quantizeProcess->waitForStarted(3000)) {
        ui->quantLogEdit->appendPlainText("量化进程启动失败！");
        QMessageBox::critical(this, "错误", "量化进程启动失败。");
        return;
    }

    ui->quantLogEdit->appendPlainText("量化进程已启动。");
}

void MainWindow::readQuantOutput()
{
    QByteArray data = quantizeProcess->readAllStandardOutput();
    QString text = QString::fromUtf8(data);

    if (text.isEmpty()) return;

    quantBuffer += text;

    while (quantBuffer.contains('\n')) {
        int index = quantBuffer.indexOf('\n');
        QString line = quantBuffer.left(index).trimmed();
        quantBuffer.remove(0, index + 1);

        if (line.isEmpty()) continue;

        if (line.startsWith("PROGRESS:")) {
            QStringList parts = line.split(":");

            if (parts.size() >= 3) {
                bool ok = false;
                int value = parts[1].toInt(&ok);

                if (ok) {
                    ui->quantProgressBar->setValue(value);
                    ui->quantLogEdit->appendPlainText(
                        QString("进度 %1%：%2").arg(value).arg(parts.mid(2).join(":"))
                        );
                }
            }
            continue;
        }

        if (line.startsWith("QUANT_FINISHED:")) {
            QString jsonPart = line.mid(QString("QUANT_FINISHED:").length()).trimmed();

            QJsonParseError err;
            QJsonDocument doc = QJsonDocument::fromJson(jsonPart.toUtf8(), &err);

            //判断 JSON 解析是否成功
            if (err.error == QJsonParseError::NoError && doc.isObject()) {
                QJsonObject obj = doc.object();
                QString status = obj["status"].toString();

                if (status == "success") {
                    QString exportPath = obj["export_path"].toString();
                    QString fp32OnnxPath = obj["fp32_onnx_path"].toString();
                    lastQuantizedModelPath = exportPath;

                    ui->quantLogEdit->appendPlainText("");
                    ui->quantLogEdit->appendPlainText("===== ONNX Runtime 量化结果 =====");
                    ui->quantLogEdit->appendPlainText("量化状态: 成功");
                    ui->quantLogEdit->appendPlainText("量化方式: " + obj["quant_type"].toString());
                    ui->quantLogEdit->appendPlainText("FP32 ONNX 模型: " + fp32OnnxPath);
                    ui->quantLogEdit->appendPlainText("INT8 ONNX 模型: " + exportPath);
                    ui->quantLogEdit->appendPlainText("校准图片数量: " + QString::number(obj["calibration_images"].toInt()));
                    ui->quantLogEdit->appendPlainText("排除输出敏感节点: " + QString::number(obj["excluded_output_nodes"].toInt()));
                    ui->quantLogEdit->appendPlainText("原始模型大小: " + QString::number(obj["original_size_mb"].toDouble(), 'f', 2) + " MB");
                    ui->quantLogEdit->appendPlainText("FP32 ONNX 大小: " + QString::number(obj["fp32_onnx_size_mb"].toDouble(), 'f', 2) + " MB");
                    ui->quantLogEdit->appendPlainText("INT8 ONNX 大小: " + QString::number(obj["quant_size_mb"].toDouble(), 'f', 2) + " MB");
                    double onnxSizeRatio = obj.contains("onnx_size_ratio")
                                               ? obj["onnx_size_ratio"].toDouble()
                                               : obj["compress_ratio"].toDouble();
                    double sizeChange = obj["onnx_size_change_percent"].toDouble();
                    QString changeText;

                    if (sizeChange >= 0) {
                        changeText = QString("减少 %1%").arg(sizeChange, 0, 'f', 2);
                    } else {
                        changeText = QString("增加 %1%").arg(-sizeChange, 0, 'f', 2);
                    }

                    ui->quantLogEdit->appendPlainText(
                        "相对 FP32 ONNX 体积比例: " + QString::number(onnxSizeRatio * 100.0, 'f', 2) + "%"
                        );
                    ui->quantLogEdit->appendPlainText("相对 FP32 ONNX 体积变化: " + changeText);

                    // 关键：自动填入你原来的检测模型路径
                    ui->detectModelPathEdit->setText(exportPath);
                    ui->detectBackendComboBox->setCurrentIndex(
                        ui->detectBackendComboBox->findData("cpp_onnx")
                        );

                    QMessageBox::information(
                        this,
                        "量化完成",
                        "模型量化完成，已自动设置为当前检测模型，并切换为 C++ ONNX 推理方式。"
                        );
                } else {
                    QString error = obj["error"].toString();
                    ui->quantLogEdit->appendPlainText("量化失败：" + error);
                }
            }
            continue;
        }

        ui->quantLogEdit->appendPlainText(line);
    }
}

void MainWindow::readQuantError()
{
    QByteArray data = quantizeProcess->readAllStandardError();
    QString text = QString::fromUtf8(data);

    if (text.isEmpty()) return;

    ui->quantLogEdit->appendPlainText("[Quant Error] " + text.trimmed());
}

void MainWindow::onQuantFinished(int exitCode, QProcess::ExitStatus exitStatus)
{
    ui->quantLogEdit->appendPlainText("");
    ui->quantLogEdit->appendPlainText("===== 量化进程结束 =====");
    ui->quantLogEdit->appendPlainText("exitCode = " + QString::number(exitCode));

    if (exitStatus == QProcess::NormalExit && exitCode == 0) {
        ui->quantProgressBar->setValue(100);
        ui->quantLogEdit->appendPlainText("进程正常结束。");
        statusBar()->showMessage("模型量化完成", 5000);
    } else {
        ui->quantLogEdit->appendPlainText("量化进程异常结束。");
        statusBar()->showMessage("模型量化失败", 5000);
    }
}

void MainWindow::runCppOnnxDetection()
{
    if (currentImagePath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先打开一张图片。");
        return;
    }

    QString modelPath = ui->detectModelPathEdit->text().trimmed();
    if (modelPath.isEmpty()) {
        QMessageBox::warning(this, "提示", "请先选择量化后的 ONNX 模型。");
        return;
    }

    if (!QFile::exists(modelPath)) {
        QMessageBox::warning(this, "提示", "ONNX 模型文件不存在，请重新选择。");
        return;
    }

    //检查 C++ ONNX Runtime 是否启用
    if (!YoloOnnxDetector::isRuntimeEnabled()) {
        QMessageBox::critical(this, "C++推理不可用", YoloOnnxDetector::runtimeStatus());
        return;
    }

    QImage image(currentImagePath);
    if (image.isNull()) {
        QMessageBox::critical(this, "错误", "当前图片读取失败，无法推理。");
        return;
    }

    //创建 C++ ONNX 推理配置
    YoloOnnxDetector::Config config;
    config.modelPath = modelPath;
    config.classNames = ui->imageView->getClassNames();
    config.inputSize = 640;
    config.confThreshold = 0.25f;
    config.iouThreshold = 0.45f;

    try {
        QElapsedTimer timer;
        timer.start();

        //调用检测
        QList<YoloDetection> detections = cppDetector.detect(image, config);
        const qint64 elapsedMs = timer.elapsed();

        QList<BBox> boxes;
        boxes.reserve(detections.size());
        for (const YoloDetection &detection : detections) {
            BBox box;
            box.rect = detection.rect;
            box.label = detection.className;
            boxes.append(box);
        }

        //显示到图片上
        ui->imageView->setBoxes(boxes);
        refreshAnnotationList();
        refreshCategoryList();

        statusBar()->showMessage(
            QString("C++ ONNX 目标检测完成：%1 个目标，耗时 %2 ms")
                .arg(detections.size())
                .arg(elapsedMs),
            5000
            );

        if (detections.isEmpty()) {
            QMessageBox::information(this, "检测结果", "没有检测到目标。");
        }
    } catch (const std::exception &e) {
        QString message = QString::fromLocal8Bit(e.what());
        QMessageBox::critical(this, "C++推理失败", message);
    }
}
