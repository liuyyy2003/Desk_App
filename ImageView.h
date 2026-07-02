#ifndef IMAGEVIEW_H
#define IMAGEVIEW_H

#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPixmap>
#include <QPointF>
#include <QRect>
#include <QStringList>
#include <QTransform>
#include <QWheelEvent>

struct BBox {
    QRect rect;      // 原图坐标，不受缩放、平移、旋转视图影响
    QString label;
};

class ImageView : public QLabel
{
    Q_OBJECT
public:
    explicit ImageView(QWidget *parent = nullptr);

    void setImage(const QPixmap &pix);
    QList<BBox> getBoxes() const;

    BBox getLastBox() const;
    void setBoxes(const QList<BBox> &newBoxes);

    void removeBox(int index);
    void addBox(const BBox &box);

    QStringList getClassNames() const;
    void setClassNames(const QStringList &names);
    bool addClassName(const QString &name);
    bool removeClassName(const QString &name);
    int countBoxesByLabel(const QString &label) const;

    void setSelectedIndex(int index);
    int getSelectedIndex() const;

    // 兼容旧代码字段：当前基础显示比例与视图偏移，仅用于状态参考
    double scaleX = 1.0;
    double scaleY = 1.0;
    QPoint offset;

public slots:
    void zoomIn();
    void zoomOut();
    void resetView();
    void rotateLeft();
    void rotateRight();

signals:
    void boxCreated(BBox box);
    void boxesChanged();
    void boxSelected(int index);

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void resizeEvent(QResizeEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    enum class MouseMode {
        None,
        Drawing,
        Moving,
        Resizing,
        Panning
    };

    enum class ResizeHandle {
        None,
        Left,
        Right,
        Top,
        Bottom,
        TopLeft,
        TopRight,
        BottomLeft,
        BottomRight
    };

private:
    QPixmap image;
    QRect imageRect;              // 当前图片在视图中的包围区域

    QPointF startPointImage;
    QPointF endPointImage;

    bool drawing = false;
    QList<BBox> boxes;
    QStringList classNames;

    int selectedIndex = -1;
    MouseMode mouseMode = MouseMode::None;
    ResizeHandle activeHandle = ResizeHandle::None;

    QPoint pressPoint;
    QPointF pressPointImage;
    QPointF panStartOffset;
    QRect editStartRect;

    QTransform imageToViewTransform;
    QTransform viewToImageTransform;
    double baseScale = 1.0;
    double zoomFactor = 1.0;
    int rotationAngle = 0;
    QPointF panOffset;

    static constexpr int MinBoxSize = 5;
    static constexpr int HandleSize = 8;
    //缩放最大值最小值
    static constexpr double MinZoom = 0.1;
    static constexpr double MaxZoom = 8.0;

private:
    static QStringList defaultClassNames();
    QString chooseLabel(const QString &defaultLabel = "person");
    bool editBoxLabel(int index);

    void updateViewTransform();
    void applyZoomAt(double factor, const QPointF &viewAnchor);

    bool isInsideImage(const QPoint &viewPos) const;
    QPointF viewToImagePoint(const QPointF &viewPos) const;
    QPointF imageToViewPoint(const QPointF &imagePos) const;
    QPointF clampImagePoint(const QPointF &imagePos) const;
    QRect clampImageRectToImage(const QRect &rect) const;
    QRect resizeRectByHandle(const QRect &baseRect, const QPointF &delta) const;

    int hitTestBox(const QPoint &pos) const;
    ResizeHandle hitTestHandle(const QPoint &pos) const;
    QRect handleRect(const QPointF &center) const;

    void updateCursorByPosition(const QPoint &pos);
    void drawHandles(QPainter &painter, const QRect &rect);
    QPolygonF rectToViewPolygon(const QRect &rect) const;
};

#endif
