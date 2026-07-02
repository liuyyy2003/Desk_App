#ifndef LOSSCURVEWIDGET_H
#define LOSSCURVEWIDGET_H

#include <QColor>
#include <QString>
#include <QVector>
#include <QWidget>

class LossCurveWidget : public QWidget
{
    Q_OBJECT
public:
    //一条曲线的数据结构
    struct Curve {
        QString name;
        QVector<double> values; //每一轮的 loss 值
        QColor color;
        Qt::PenStyle penStyle = Qt::SolidLine;  //线条样式
    };

    explicit LossCurveWidget(QWidget *parent = nullptr);

    void clearCurves();
    void setCurves(const QVector<Curve> &newCurves);

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    QVector<Curve> curves;
};

#endif // LOSSCURVEWIDGET_H
