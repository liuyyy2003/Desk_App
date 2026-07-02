#include "LossCurveWidget.h"

#include <QPainter>
#include <QPainterPath>
#include <QPaintEvent>
#include <algorithm>
#include <cmath>

LossCurveWidget::LossCurveWidget(QWidget *parent)
    : QWidget(parent)
{
    setMinimumHeight(180);
}

//清空曲线数据
void LossCurveWidget::clearCurves()
{
    curves.clear();
    update();
}

// 把外部传进来的曲线数据保存到成员变量 curves
void LossCurveWidget::setCurves(const QVector<Curve> &newCurves)
{
    curves = newCurves;
    update();
}

void LossCurveWidget::paintEvent(QPaintEvent *event)
{
    Q_UNUSED(event);

    QPainter painter(this); //创建画笔
    painter.setRenderHint(QPainter::Antialiasing, true);    //开启抗锯齿，让曲线更平滑
    painter.fillRect(rect(), palette().base()); //整个控件背景填充干净

    QRect plotRect = rect().adjusted(52, 18, -16, -34);//计算真正画曲线的区域，上下左右留位置
    if (plotRect.width() <= 0 || plotRect.height() <= 0) {  //太小则无效
        return;
    }

    painter.setPen(QPen(QColor(210, 210, 210), 1));
    painter.drawRect(plotRect);

    //计算最大 epoch 数和最大 loss
    int maxCount = 0;
    double maxLoss = 0.0;
    for (const Curve &curve : curves) {
        maxCount = std::max(maxCount, static_cast<int>(curve.values.size()));
        for (double value : curve.values) {
            if (std::isfinite(value)) {
                maxLoss = std::max(maxLoss, value);
            }
        }
    }

    if (maxCount == 0 || maxLoss <= 0.0) {
        painter.setPen(QColor(120, 120, 120));
        painter.drawText(plotRect, Qt::AlignCenter, "训练结束后显示 loss 曲线");
        return;
    }

    maxLoss *= 1.10;

    //画三条横向辅助线
    painter.setPen(QPen(QColor(235, 235, 235), 1));
    for (int i = 1; i < 4; ++i) {
        int y = plotRect.top() + plotRect.height() * i / 4;
        painter.drawLine(plotRect.left(), y, plotRect.right(), y);
    }

    painter.setPen(QColor(90, 90, 90));

    //在左上角显示最大 loss 值
    painter.drawText(QRect(2, plotRect.top() - 8, 48, 20),
                     Qt::AlignRight | Qt::AlignVCenter,
                     QString::number(maxLoss, 'f', 2));

    //在左下角显示 0
    painter.drawText(QRect(2, plotRect.bottom() - 10, 48, 20),
                     Qt::AlignRight | Qt::AlignVCenter,
                     "0");

    // 绘制 X 轴刻度，让每个 epoch 都显示出来
    painter.setPen(QPen(QColor(90, 90, 90), 1));
    for (int i = 0; i < maxCount; ++i) {
        double xRatio = maxCount > 1 ? static_cast<double>(i) / (maxCount - 1) : 0.0;
        int x = plotRect.left() + static_cast<int>(xRatio * plotRect.width() + 0.5);

        painter.drawLine(x, plotRect.bottom(), x, plotRect.bottom() + 4);

        painter.drawText(QRect(x - 18, plotRect.bottom() + 8, 36, 20),
                         Qt::AlignCenter,
                         QString::number(i + 1));
    }

    int legendX = plotRect.left();
    int legendY = 2;

    //遍历每条曲线
    for (const Curve &curve : curves) {
        if (curve.values.isEmpty()) {
            continue;
        }

        QPen pen(curve.color, 2);//颜色，粗细
        pen.setStyle(curve.penStyle);//样式
        painter.setPen(pen);

        //QPainterPath 用来保存一条连续曲线。
        // hasPoint 用来判断是不是第一个点
        QPainterPath path;
        QVector<QPointF> points;
        bool hasPoint = false;

        // 遍历这条曲线的每个 loss 值
        for (int i = 0; i < curve.values.size(); ++i) {
            double value = curve.values[i];
            if (!std::isfinite(value)) {
                continue;
            }

            //当前点在 X 方向的位置比例
            double xRatio = maxCount > 1 ? static_cast<double>(i) / (maxCount - 1) : 0.0;
            //double yRatio = value / maxLoss;
            double yRatio = value / maxLoss;
            //数据坐标转换成屏幕坐标
            QPointF point(
                plotRect.left() + xRatio * plotRect.width(),
                plotRect.bottom() - yRatio * plotRect.height()
                );

            points.append(point);

            if (!hasPoint) {
                path.moveTo(point);
                hasPoint = true;
            } else {
                path.lineTo(point);
            }
        }

        if (hasPoint) {
            painter.setPen(pen);
            painter.setBrush(Qt::NoBrush);   // 关键：画折线时不要填充区域
            painter.drawPath(path);

            // 绘制每个 epoch 对应的数据点
            painter.setBrush(curve.color);
            painter.setPen(QPen(Qt::white, 1));

            for (const QPointF &point : points) {
                painter.drawEllipse(point, 3.5, 3.5);
            }

            painter.setBrush(Qt::NoBrush);   // 画完点后恢复，避免影响后面的曲线
        }

        painter.setPen(pen);
        painter.drawLine(legendX, legendY + 8, legendX + 22, legendY + 8);

        painter.setPen(QColor(70, 70, 70));
        painter.drawText(legendX + 28, legendY, 90, 18,
                         Qt::AlignLeft | Qt::AlignVCenter,
                         curve.name);

        legendX += 118;
        if (legendX + 110 > plotRect.right()) {
            legendX = plotRect.left();
            legendY += 18;
        }
    }
}