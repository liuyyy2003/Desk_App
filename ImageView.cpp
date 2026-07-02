#include "ImageView.h"

#include <QCursor>
#include <QInputDialog>
#include <QLineEdit>
#include <QMessageBox>
#include <QPolygonF>
#include <QResizeEvent>
#include <algorithm>
#include <cmath>

ImageView::ImageView(QWidget *parent) : QLabel(parent)
{
    classNames = defaultClassNames();

    setMouseTracking(true);
    setAlignment(Qt::AlignCenter);
    setScaledContents(false);
    setFocusPolicy(Qt::StrongFocus);
}

//加载图片
void ImageView::setImage(const QPixmap &pix)
{
    image = pix;
    boxes.clear();
    selectedIndex = -1;
    mouseMode = MouseMode::None;
    activeHandle = ResizeHandle::None;
    drawing = false;

    zoomFactor = 1.0;
    rotationAngle = 0;
    panOffset = QPointF(0, 0);

    if (image.isNull()) {
        clear();
        imageRect = QRect();
        scaleX = 1.0;
        scaleY = 1.0;
        offset = QPoint(0, 0);
        update();
        return;
    }

    updateViewTransform();
    update();
}

QList<BBox> ImageView::getBoxes() const
{
    return boxes;
}

QStringList ImageView::defaultClassNames()
{
    return QStringList{
        "aeroplane",
        "bicycle",
        "bird",
        "boat",
        "bottle",
        "bus",
        "car",
        "cat",
        "chair",
        "cow",
        "diningtable",
        "dog",
        "horse",
        "motorbike",
        "person",
        "pottedplant",
        "sheep",
        "sofa",
        "train",
        "tvmonitor"
    };
}

QStringList ImageView::getClassNames() const
{
    return classNames;
}

void ImageView::setClassNames(const QStringList &names)
{
    QStringList normalized;

    for (const QString &name : names) {
        QString trimmed = name.trimmed();
        if (!trimmed.isEmpty() && !normalized.contains(trimmed, Qt::CaseInsensitive)) {
            normalized.append(trimmed);
        }
    }

    if (normalized.isEmpty()) {
        normalized = defaultClassNames();
    }

    classNames = normalized;
}

bool ImageView::addClassName(const QString &name)
{
    QString trimmed = name.trimmed();
    if (trimmed.isEmpty()) {
        return false;
    }

    if (classNames.contains(trimmed, Qt::CaseInsensitive)) {
        return false;
    }

    classNames.append(trimmed);
    return true;
}

// 删除类别
bool ImageView::removeClassName(const QString &name)
{
    QString trimmed = name.trimmed();
    for (int i = 0; i < classNames.size(); ++i) {
        if (classNames[i].compare(trimmed, Qt::CaseInsensitive) == 0) {
            classNames.removeAt(i);
            return true;
        }
    }

    return false;
}

int ImageView::countBoxesByLabel(const QString &label) const
{
    int count = 0;
    for (const BBox &box : boxes) {
        if (box.label.compare(label, Qt::CaseInsensitive) == 0) {
            ++count;
        }
    }
    return count;
}

void ImageView::removeBox(int index)
{
    if (index >= 0 && index < boxes.size()) {
        boxes.removeAt(index);

        if (selectedIndex == index) {
            selectedIndex = -1;
        } else if (selectedIndex > index) {
            selectedIndex--;
        }

        update();
        emit boxesChanged();
    }
}

void ImageView::addBox(const BBox &box)
{
    boxes.append(box);
    selectedIndex = boxes.size() - 1;
    update();
}

BBox ImageView::getLastBox() const
{
    if (!boxes.isEmpty()) {
        return boxes.last();
    }

    return BBox();
}

void ImageView::setBoxes(const QList<BBox> &newBoxes)
{
    boxes = newBoxes;
    selectedIndex = boxes.isEmpty() ? -1 : 0;
    update();
}

void ImageView::setSelectedIndex(int index)
{
    if (index >= 0 && index < boxes.size()) {
        selectedIndex = index;
    } else {
        selectedIndex = -1;
    }

    update();
}

int ImageView::getSelectedIndex() const
{
    return selectedIndex;
}

void ImageView::zoomIn()
{
    applyZoomAt(1.25, rect().center()); //放大，调用applyZoomAt这个函数
}

void ImageView::zoomOut()
{
    applyZoomAt(0.8, rect().center());
}

void ImageView::resetView()
{
    zoomFactor = 1.0;
    panOffset = QPointF(0, 0);  //平移偏移恢复为 (0, 0)
    rotationAngle = 0;
    updateViewTransform();
    update();
}

void ImageView::rotateLeft()
{
    rotationAngle = (rotationAngle + 270) % 360;
    panOffset = QPointF(0, 0);
    updateViewTransform();
    update();
}

void ImageView::rotateRight()
{
    rotationAngle = (rotationAngle + 90) % 360;
    panOffset = QPointF(0, 0);
    updateViewTransform();
    update();
}

QString ImageView::chooseLabel(const QString &defaultLabel)
{
    if (classNames.isEmpty()) {
        QMessageBox::warning(this, "提示", "当前没有可用类别，请先在右侧类别管理中新增类别。清空类别会导致无法新建标注框。");
        return QString();
    }

    int defaultIndex = classNames.indexOf(defaultLabel);
    if (defaultIndex < 0) {
        defaultIndex = classNames.indexOf("person");
    }
    if (defaultIndex < 0) {
        defaultIndex = 0;
    }

    bool ok = false;
    QString selected = QInputDialog::getItem(
        this,
        "选择类别",
        "类别:",
        classNames,
        defaultIndex,
        false,
        &ok
        );

    if (!ok || selected.trimmed().isEmpty()) {
        return QString();
    }

    return selected.trimmed();
}

bool ImageView::editBoxLabel(int index)
{
    if (index < 0 || index >= boxes.size()) {
        return false;
    }

    QString newLabel = chooseLabel(boxes[index].label);
    if (newLabel.isEmpty()) {
        return false;
    }

    boxes[index].label = newLabel;
    update();
    emit boxesChanged();
    return true;
}

//根据当前图片、窗口大小、缩放比例、旋转角度、拖拽偏移，重新计算“图片应该怎么显示到控件上”。
void ImageView::updateViewTransform()
{
    if (image.isNull()) {
        return;
    }

    //图片旋转后的尺寸，交换宽和高
    QSizeF rotatedSize = image.size();
    if (rotationAngle == 90 || rotationAngle == 270) {
        rotatedSize = QSizeF(image.height(), image.width());
    }
    //让图片完整放进控件的基础缩放比例，就是控件大小为1000 × 800 旋转后图片大小为2000 × 1000，超过控件大小了，要缩小
    double sx = width() > 0 ? static_cast<double>(width()) / rotatedSize.width() : 1.0;
    double sy = height() > 0 ? static_cast<double>(height()) / rotatedSize.height() : 1.0;
    baseScale = std::min(sx, sy);   //为保证完整取小的

    //保护代码，baseScale 是非法值
    if (!std::isfinite(baseScale) || baseScale <= 0) {
        baseScale = 1.0;
    }

    //让图片适应控件的基础比例*用户主动放大/缩小的比例
    double displayScale = baseScale * zoomFactor;
    QPointF center(width() / 2.0, height() / 2.0);  //控件中心点

    //从“图片坐标”到“视图坐标”的变换矩阵，从下往上生效，都围绕着图片原点操作
    imageToViewTransform.reset();   //清空之前的变换
    imageToViewTransform.translate(center.x() + panOffset.x(), center.y() + panOffset.y()); //图片中心最终显示在：控件中心 + 当前平移偏移
    imageToViewTransform.rotate(rotationAngle); //加上旋转
    imageToViewTransform.scale(displayScale, displayScale); //加上缩放，横向和纵向缩放比例一致
    imageToViewTransform.translate(-image.width() / 2.0, -image.height() / 2.0);    //移动图片中心到原点

    //生成反向变换    控件视图坐标 → 图片坐标
    bool invertible = false;
    viewToImageTransform = imageToViewTransform.inverted(&invertible);
    if (!invertible) {
        viewToImageTransform.reset();
    }

    //计算图片经过缩放、旋转、平移之后，在控件中占据的矩形区域
    QPolygonF imagePoly(QRectF(0, 0, image.width(), image.height()));
    QRectF bounds = imageToViewTransform.map(imagePoly).boundingRect(); //对映射后的多边形求一个外接矩形
    imageRect = bounds.toAlignedRect(); //浮点矩形转换成整数矩形

    scaleX = displayScale;
    scaleY = displayScale;
    offset = imageRect.topLeft();   //保存图片当前显示区域的左上角位置
}

// 放大 factor放大倍率 viewAnchor放大中心点
// 没做一个操作都会调用updateViewTransform，更新规则，
//QPointF imageAnchor = viewToImagePoint(viewAnchor);用的时上一步的规则，得到中心坐标
void ImageView::applyZoomAt(double factor, const QPointF &viewAnchor)
{
    if (image.isNull()) {
        return;
    }
    //找到控件中心点对应的图片上的点，用updateViewTransform这里的规则
    QPointF imageAnchor = viewToImagePoint(viewAnchor);
    //计算放大比列zoomFactor * factor = 1.25
    double newZoom = std::clamp(zoomFactor * factor, MinZoom, MaxZoom); //限制在最小值和最大值之间
    //如果新的缩放比例和当前缩放比例几乎一样，就直接返回
    if (std::abs(newZoom - zoomFactor) < 0.0001) {
        return;
    }

    zoomFactor = newZoom;
    updateViewTransform();  //更新坐标规则的函数

    QPointF newViewAnchor = imageToViewPoint(imageAnchor);
    panOffset += viewAnchor - newViewAnchor;    //让它回到原来的 viewAnchor 位置
    updateViewTransform();
    update();//刷新界面
}

bool ImageView::isInsideImage(const QPoint &viewPos) const
{
    if (image.isNull()) {
        return false;
    }

    QPointF imagePos = viewToImagePoint(viewPos);
    return QRectF(0, 0, image.width(), image.height()).contains(imagePos);
}

//视图点对应原图上的哪个像素位置
QPointF ImageView::viewToImagePoint(const QPointF &viewPos) const
{
    return viewToImageTransform.map(viewPos);
}

//把图片中的一个点转换成控件中的显示位置
QPointF ImageView::imageToViewPoint(const QPointF &imagePos) const
{
    return imageToViewTransform.map(imagePos);
}

//限制框不超出图片
QPointF ImageView::clampImagePoint(const QPointF &imagePos) const
{
    if (image.isNull()) {
        return imagePos;
    }

    double x = std::clamp(imagePos.x(), 0.0, static_cast<double>(image.width()));
    double y = std::clamp(imagePos.y(), 0.0, static_cast<double>(image.height()));
    return QPointF(x, y);
}

//限制一个点必须在图片范围内
QRect ImageView::clampImageRectToImage(const QRect &rect) const
{
    if (image.isNull()) {
        return rect;
    }

    QRect r = rect.normalized();
    QRect bounds(0, 0, image.width(), image.height());

    if (r.width() > bounds.width()) {
        r.setWidth(bounds.width());
    }
    if (r.height() > bounds.height()) {
        r.setHeight(bounds.height());
    }

    if (r.left() < bounds.left()) {
        r.moveLeft(bounds.left());
    }
    if (r.top() < bounds.top()) {
        r.moveTop(bounds.top());
    }
    if (r.right() > bounds.right()) {
        r.moveRight(bounds.right());
    }
    if (r.bottom() > bounds.bottom()) {
        r.moveBottom(bounds.bottom());
    }

    return r;
}

QRect ImageView::resizeRectByHandle(const QRect &baseRect, const QPointF &delta) const
{
    QRect r = baseRect;
    int dx = qRound(delta.x());
    int dy = qRound(delta.y());

    switch (activeHandle) {
    case ResizeHandle::Left:
        r.setLeft(baseRect.left() + dx);
        break;
    case ResizeHandle::Right:
        r.setRight(baseRect.right() + dx);
        break;
    case ResizeHandle::Top:
        r.setTop(baseRect.top() + dy);
        break;
    case ResizeHandle::Bottom:
        r.setBottom(baseRect.bottom() + dy);
        break;
    case ResizeHandle::TopLeft:
        r.setLeft(baseRect.left() + dx);
        r.setTop(baseRect.top() + dy);
        break;
    case ResizeHandle::TopRight:
        r.setRight(baseRect.right() + dx);
        r.setTop(baseRect.top() + dy);
        break;
    case ResizeHandle::BottomLeft:
        r.setLeft(baseRect.left() + dx);
        r.setBottom(baseRect.bottom() + dy);
        break;
    case ResizeHandle::BottomRight:
        r.setRight(baseRect.right() + dx);
        r.setBottom(baseRect.bottom() + dy);
        break;
    case ResizeHandle::None:
        break;
    }

    r = r.normalized();

    if (r.width() < MinBoxSize) {
        if (activeHandle == ResizeHandle::Left ||
            activeHandle == ResizeHandle::TopLeft ||
            activeHandle == ResizeHandle::BottomLeft) {
            r.setLeft(r.right() - MinBoxSize);
        } else {
            r.setRight(r.left() + MinBoxSize);
        }
    }

    if (r.height() < MinBoxSize) {
        if (activeHandle == ResizeHandle::Top ||
            activeHandle == ResizeHandle::TopLeft ||
            activeHandle == ResizeHandle::TopRight) {
            r.setTop(r.bottom() - MinBoxSize);
        } else {
            r.setBottom(r.top() + MinBoxSize);
        }
    }

    return clampImageRectToImage(r);
}

//判断鼠标点中了哪个标注框
int ImageView::hitTestBox(const QPoint &pos) const
{
    QPointF imagePos = viewToImagePoint(pos);

    for (int i = boxes.size() - 1; i >= 0; --i) {
        if (QRectF(boxes[i].rect).contains(imagePos)) {
            return i;
        }
    }
    return -1;
}

// 根据一个中心点，生成一个用于拖拽缩放的小方块区域
QRect ImageView::handleRect(const QPointF &center) const
{
    int half = HandleSize / 2;
    return QRect(qRound(center.x()) - half, qRound(center.y()) - half, HandleSize, HandleSize);
}

// 判断鼠标当前位置 pos 是否落在当前选中框的 8 个缩放控制点上
// 如果落在某个控制点上，就返回对应的 ResizeHandle 类型
ImageView::ResizeHandle ImageView::hitTestHandle(const QPoint &pos) const
{
    if (selectedIndex < 0 || selectedIndex >= boxes.size()) {
        return ResizeHandle::None;
    }

    QRect r = boxes[selectedIndex].rect;

    // 计算标注框四个角点在控件界面中的位置
    // 因为标注框存的是图片坐标，而鼠标 pos 是控件坐标，所以需要 imageToViewPoint 转换
    QPointF topLeft = imageToViewPoint(r.topLeft());
    QPointF topRight = imageToViewPoint(r.topRight());
    QPointF bottomLeft = imageToViewPoint(r.bottomLeft());
    QPointF bottomRight = imageToViewPoint(r.bottomRight());
    QPointF top = imageToViewPoint(QPointF(r.center().x(), r.top()));
    QPointF bottom = imageToViewPoint(QPointF(r.center().x(), r.bottom()));
    QPointF left = imageToViewPoint(QPointF(r.left(), r.center().y()));
    QPointF right = imageToViewPoint(QPointF(r.right(), r.center().y()));

    // 判断鼠标是否位于四个角点的控制小方块内
    // 如果在某个控制点内，就返回对应的控制点类型
    if (handleRect(topLeft).contains(pos)) return ResizeHandle::TopLeft;
    if (handleRect(topRight).contains(pos)) return ResizeHandle::TopRight;
    if (handleRect(bottomLeft).contains(pos)) return ResizeHandle::BottomLeft;
    if (handleRect(bottomRight).contains(pos)) return ResizeHandle::BottomRight;

    // 判断鼠标是否位于四条边中点的控制小方块内
    if (handleRect(top).contains(pos)) return ResizeHandle::Top;
    if (handleRect(bottom).contains(pos)) return ResizeHandle::Bottom;
    if (handleRect(left).contains(pos)) return ResizeHandle::Left;
    if (handleRect(right).contains(pos)) return ResizeHandle::Right;

    return ResizeHandle::None;
}

void ImageView::updateCursorByPosition(const QPoint &pos)
{
    ResizeHandle handle = hitTestHandle(pos);

    switch (handle) {
    case ResizeHandle::TopLeft:
    case ResizeHandle::BottomRight:
        setCursor(Qt::SizeFDiagCursor);
        return;
    case ResizeHandle::TopRight:
    case ResizeHandle::BottomLeft:
        setCursor(Qt::SizeBDiagCursor);
        return;
    case ResizeHandle::Left:
    case ResizeHandle::Right:
        setCursor(Qt::SizeHorCursor);
        return;
    case ResizeHandle::Top:
    case ResizeHandle::Bottom:
        setCursor(Qt::SizeVerCursor);
        return;
    case ResizeHandle::None:
        break;
    }

    if (hitTestBox(pos) >= 0) {
        setCursor(Qt::SizeAllCursor);
    } else if (isInsideImage(pos)) {
        setCursor(Qt::CrossCursor);
    } else {
        setCursor(Qt::ArrowCursor);
    }
}

void ImageView::mousePressEvent(QMouseEvent *event)
{
    if (image.isNull()) {
        return;
    }

    setFocus();

    // 按下鼠标右键：如果点中了标注框，就修改该框的类别
    if (event->button() == Qt::RightButton) {
        int hitIndex = hitTestBox(event->pos());
        if (hitIndex >= 0) {
            selectedIndex = hitIndex;
            emit boxSelected(selectedIndex);
            editBoxLabel(selectedIndex);
        }
        return;
    }

    // 获取鼠标左键按下时的位置，属于控件坐标
    if (event->button() != Qt::LeftButton) {
        return;
    }

    QPoint pos = event->pos();

    // 如果按住 Ctrl 再点击左键，进入图片平移模式
    if (event->modifiers() & Qt::ControlModifier) {
        mouseMode = MouseMode::Panning;
        pressPoint = pos;
        panStartOffset = panOffset;
        setCursor(Qt::ClosedHandCursor);
        return;
    }

    // 判断鼠标是否点中了当前选中框的某个缩放控制点
    ResizeHandle handle = hitTestHandle(pos);
    // 则进入调整标注框大小的模式
    if (handle != ResizeHandle::None && selectedIndex >= 0) {
        mouseMode = MouseMode::Resizing;
        activeHandle = handle;
        pressPointImage = viewToImagePoint(pos);
        editStartRect = boxes[selectedIndex].rect;
        return;
    }

    // 判断鼠标是否点中了某个已有标注框
    int hitIndex = hitTestBox(pos);
    // 如果点中了已有标注框，则进入移动标注框模式
    if (hitIndex >= 0) {
        selectedIndex = hitIndex;
        emit boxSelected(selectedIndex);

        mouseMode = MouseMode::Moving;
        activeHandle = ResizeHandle::None;
        pressPointImage = viewToImagePoint(pos);
        editStartRect = boxes[selectedIndex].rect;
        update();
        return;
    }

    // 如果鼠标点击的位置不在图片内部，则取消当前选中框
    if (!isInsideImage(pos)) {
        selectedIndex = -1;
        emit boxSelected(-1);
        update();
        return;
    }

    // 鼠标点击图片空白区域，准备开始新建标注框
    selectedIndex = -1;
    emit boxSelected(-1);

    startPointImage = clampImagePoint(viewToImagePoint(pos));
    endPointImage = startPointImage;
    drawing = true;
    mouseMode = MouseMode::Drawing;
    update();
}

void ImageView::mouseMoveEvent(QMouseEvent *event)
{
    if (image.isNull()) {
        return;
    }

    QPoint pos = event->pos();

    // 如果当前是图片平移模式
    if (mouseMode == MouseMode::Panning) {
        panOffset = panStartOffset + (pos - pressPoint);
        updateViewTransform();
        update();
        return;
    }

    // 如果当前是画框模式，并且正在画框
    if (mouseMode == MouseMode::Drawing && drawing) {
        endPointImage = clampImagePoint(viewToImagePoint(pos));
        update();
        return;
    }

    // 如果当前是移动标注框模式
    if (mouseMode == MouseMode::Moving && selectedIndex >= 0) {
        QPointF currentImagePoint = viewToImagePoint(pos);
        QPointF delta = currentImagePoint - pressPointImage;
        QRect moved = editStartRect.translated(qRound(delta.x()), qRound(delta.y()));   //根据移动距离生成新的矩形框
        boxes[selectedIndex].rect = clampImageRectToImage(moved);
        update();
        return;
    }

    // 如果当前是调整标注框大小模式
    if (mouseMode == MouseMode::Resizing && selectedIndex >= 0) {
        QPointF currentImagePoint = viewToImagePoint(pos);
        QPointF delta = currentImagePoint - pressPointImage;
        boxes[selectedIndex].rect = resizeRectByHandle(editStartRect, delta);
        update();
        return;
    }

    updateCursorByPosition(pos);
}

void ImageView::mouseReleaseEvent(QMouseEvent *event)
{
    if (image.isNull()) {
        return;
    }

    if (event->button() == Qt::MiddleButton && mouseMode == MouseMode::Panning) {
        mouseMode = MouseMode::None;
        updateCursorByPosition(event->pos());
        return;
    }

    if (event->button() != Qt::LeftButton) {
        return;
    }

    if (mouseMode == MouseMode::Drawing && drawing) {
        endPointImage = clampImagePoint(viewToImagePoint(event->pos()));
        drawing = false;

        // 根据起点终点创建矩形框
        QRect rect(startPointImage.toPoint(), endPointImage.toPoint());
        rect = clampImageRectToImage(rect.normalized());

        //判断框是否太小
        if (rect.width() < MinBoxSize || rect.height() < MinBoxSize) {
            mouseMode = MouseMode::None;
            update();
            return;
        }

        QString label = chooseLabel("person");
        if (label.isEmpty()) {
            mouseMode = MouseMode::None;
            update();
            return;
        }

        //标注框对象
        BBox box;
        box.rect = rect;
        box.label = label;

        boxes.append(box);
        selectedIndex = boxes.size() - 1;

        mouseMode = MouseMode::None;
        activeHandle = ResizeHandle::None;

        emit boxCreated(box);
        emit boxSelected(selectedIndex);
        update();
        return;
    }

    if ((mouseMode == MouseMode::Moving || mouseMode == MouseMode::Resizing) && selectedIndex >= 0) {
        QRect newRect = boxes[selectedIndex].rect;

        mouseMode = MouseMode::None;
        activeHandle = ResizeHandle::None;

        if (newRect != editStartRect) {
            emit boxesChanged();
        }

        update();
        return;
    }

    mouseMode = MouseMode::None;
    activeHandle = ResizeHandle::None;
    drawing = false;
}

// 鼠标双击事件
// 双击已有标注框时，可以修改该标注框的类别
void ImageView::mouseDoubleClickEvent(QMouseEvent *event)
{
    if (image.isNull() || event->button() != Qt::LeftButton) {
        return;
    }

    int hitIndex = hitTestBox(event->pos());
    if (hitIndex >= 0) {
        selectedIndex = hitIndex;
        emit boxSelected(selectedIndex);
        editBoxLabel(selectedIndex);
    }
}

void ImageView::wheelEvent(QWheelEvent *event)
{
    if (image.isNull()) {
        return;
    }

    double factor = event->angleDelta().y() > 0 ? 1.15 : 1.0 / 1.15;
    applyZoomAt(factor, event->position());
    event->accept();
}

void ImageView::resizeEvent(QResizeEvent *event)
{
    QLabel::resizeEvent(event);
    updateViewTransform();
    update();
}

QPolygonF ImageView::rectToViewPolygon(const QRect &rect) const
{
    return imageToViewTransform.map(QPolygonF(QRectF(rect)));
}

void ImageView::drawHandles(QPainter &painter, const QRect &rect)
{
    painter.setPen(QPen(Qt::blue, 1));
    painter.setBrush(Qt::white);

    QList<QPointF> points;
    points << imageToViewPoint(rect.topLeft())
           << imageToViewPoint(QPointF(rect.center().x(), rect.top()))
           << imageToViewPoint(rect.topRight())
           << imageToViewPoint(QPointF(rect.right(), rect.center().y()))
           << imageToViewPoint(rect.bottomRight())
           << imageToViewPoint(QPointF(rect.center().x(), rect.bottom()))
           << imageToViewPoint(rect.bottomLeft())
           << imageToViewPoint(QPointF(rect.left(), rect.center().y()));

    for (const QPointF &point : points) {
        painter.drawRect(handleRect(point));
    }

    painter.setBrush(Qt::NoBrush);
}

void ImageView::paintEvent(QPaintEvent *event)
{
    if (image.isNull()) {
        QLabel::paintEvent(event);
        return;
    }

    Q_UNUSED(event);

    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
    painter.fillRect(rect(), palette().window());

    painter.setTransform(imageToViewTransform);
    painter.drawPixmap(0, 0, image);
    painter.resetTransform();

    for (int i = 0; i < boxes.size(); ++i) {
        const auto &box = boxes[i];
        QPolygonF polygon = rectToViewPolygon(box.rect);

        if (i == selectedIndex) {
            painter.setPen(QPen(Qt::blue, 2));
        } else {
            painter.setPen(QPen(Qt::red, 2));
        }

        painter.setBrush(Qt::NoBrush);
        painter.drawPolygon(polygon);

        QRectF labelRect = polygon.boundingRect();
        painter.drawText(labelRect.topLeft() + QPointF(5, 15), box.label);

        if (i == selectedIndex) {
            drawHandles(painter, box.rect);
        }
    }

    if (drawing && mouseMode == MouseMode::Drawing) {
        QRect previewRect(startPointImage.toPoint(), endPointImage.toPoint());
        previewRect = previewRect.normalized();
        painter.setPen(QPen(Qt::green, 2, Qt::DashLine));
        painter.setBrush(Qt::NoBrush);
        painter.drawPolygon(rectToViewPolygon(previewRect));
    }
}
