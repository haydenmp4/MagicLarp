from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QImage
from PySide6.QtWidgets import QWidget

LEFT, RIGHT, MIDDLE = Qt.LeftButton, Qt.RightButton, Qt.MiddleButton


class Viewer(QWidget):
    edit = Signal(str, object)
    browse = Signal()
    fullscreen = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 205)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.image = QImage()
        self.tool = "Add"
        self.prompt = {}
        self.radius = 12
        self.drag = None
        self.stroke = []
        self.compare = False
        self.fit()

    def fit(self):
        self.zoom = 1.
        self.pan = QPointF()
        self.update()

    def show_frame(self, rgb, prompt, compare=False):
        self.compare, self.prompt = compare, prompt
        h, w = rgb.shape[:2]
        self.image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        self.update()

    def rect_for_image(self):
        w, h = self.image.width(), self.image.height()
        scale = self.zoom * min(self.width() / max(1, w), self.height() / max(1, h))
        r = QRectF(0, 0, w * scale, h * scale)
        r.moveCenter(QPointF(self.width()/2, self.height()/2) + self.pan)
        return r, scale

    def coords(self, pos):
        r, scale = self.rect_for_image()
        if self.image.isNull() or not r.contains(pos):
            return None
        p = (pos - r.topLeft()) / scale
        width = self.image.width() // (2 if self.compare else 1)
        return [min(int(p.x()), self.image.width()-1) % width,
                min(int(p.y()), self.image.height()-1)]

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0d0f14"))
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        if self.image.isNull():
            p.setPen(QColor("#e1e6f0"))
            font = p.font()
            font.setPixelSize(22)
            font.setBold(True)
            p.setFont(font)
            p.drawText(self.rect().translated(0,-20), Qt.AlignCenter, "Import a shot to begin")
            font.setPixelSize(13)
            font.setBold(False)
            p.setFont(font)
            p.setPen(QColor("#98a4b9"))
            p.drawText(self.rect().translated(0,16), Qt.AlignCenter, "Drop a video or image   /   Ctrl + I")
            return
        r, s = self.rect_for_image()
        p.drawImage(r, self.image)
        p.translate(r.topLeft())
        if self.compare:
            p.translate(r.width()/2, 0)
        for x, y, label in self.prompt.get("points", []):
            p.setBrush(QColor("#39ef92" if label else "#ff506b"))
            p.setPen(QPen(QColor("#101419"), 1.7))
            center = QPointF(x*s,y*s)
            p.drawEllipse(center, 7, 7)
            p.drawLine(center-QPointF(3,0),center+QPointF(3,0))
            if label:
                p.drawLine(center-QPointF(0,3),center+QPointF(0,3))
        box = self.prompt.get("box")
        if self.stroke and self.drag == "Box":
            box = self.stroke[0] + self.stroke[-1]
        if box:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#70dfef"), 2))
            p.drawRect(QRectF(QPointF(*box[:2])*s, QPointF(*box[2:])*s).normalized())
        if self.drag in ("Paint", "Erase"):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#aa54edc6" if self.drag == "Paint" else "#aafa5566"))
            for xy in self.stroke:
                p.drawEllipse(QPointF(*xy)*s, self.radius*s, self.radius*s)

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        self.magnify(factor, event.position())

    def magnify(self, factor, pos):
        z = min(max(.2, self.zoom*factor), 16)
        offset = pos - QPointF(self.width()/2, self.height()/2)
        self.pan = offset + (self.pan - offset) * (z/self.zoom)
        self.zoom = z
        self.update()

    def mouseDoubleClickEvent(self, event):
        if self.tool == "Pan":
            self.fit()

    def closeEvent(self, event):
        if self.isFullScreen():
            event.ignore()
            self.fullscreen.emit()
        else:
            event.accept()

    def mousePressEvent(self, event):
        pos = event.position()
        if self.image.isNull():
            self.browse.emit()
            return
        if event.button() == MIDDLE or self.tool == "Pan":
            self.drag, self.last = "Pan", pos
            return
        xy = self.coords(pos)
        if xy is None:
            return
        if self.tool == "Zoom":
            self.magnify(.8 if event.button() == RIGHT else 1.25, pos)
        elif event.modifiers() & Qt.ShiftModifier:
            self.edit.emit("Remove", xy)
        elif event.button() == RIGHT or self.tool in ("Add", "Remove"):
            self.edit.emit("Point", xy + [int(self.tool == "Add" and event.button() != RIGHT)])
        else:
            self.stroke, self.drag = [xy], self.tool

    def mouseMoveEvent(self, event):
        if self.drag == "Pan":
            self.pan += event.position() - self.last
            self.last = event.position()
        elif self.drag:
            xy = self.coords(event.position())
            if xy:
                self.stroke.append(xy)
        else:
            return
        self.update()

    def mouseReleaseEvent(self, event):
        self.mouseMoveEvent(event)
        if self.drag == "Box":
            (x,y), (u,v) = self.stroke[0], self.stroke[-1]
            if x != u and y != v:
                self.edit.emit("Box", [min(x,u), min(y,v), max(x,u), max(y,v)])
        elif self.drag in ("Paint","Erase"):
            self.edit.emit("Stroke", [int(self.drag == "Paint"), self.radius, self.stroke])
        self.stroke, self.drag = [], None
        self.update()
