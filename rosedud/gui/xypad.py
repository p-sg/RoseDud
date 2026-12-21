"""XY pad widget used for visual/thermal parallax alignment."""

from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, pyqtSignal, QPoint
from PyQt6.QtGui import QPainter, QPen, QColor, QBrush


class XYPadWidget(QWidget):
    positionChanged = pyqtSignal(int, int)

    def __init__(self, parent=None, min_val=-50, max_val=50):
        super().__init__(parent)
        self.setMinimumSize(120, 120)
        self.min_val = min_val
        self.max_val = max_val
        
        self._x = 0
        self._y = 0
        
        self.setCursor(Qt.CursorShape.CrossCursor)

    def value_x(self):
        return self._x

    def value_y(self):
        return self._y

    def setValue(self, x, y):
        self._x = max(self.min_val, min(self.max_val, x))
        self._y = max(self.min_val, min(self.max_val, y))
        self.update()

    def _update_from_mouse(self, pos: QPoint):
        w = self.width() - 1
        h = self.height() - 1
        px = max(0, min(w, pos.x()))
        py = max(0, min(h, pos.y()))
        
        lx = self.min_val + (px / w) * (self.max_val - self.min_val)
        ly = self.min_val + (py / h) * (self.max_val - self.min_val)
        
        self._x = int(lx)
        self._y = int(ly)
        
        self.positionChanged.emit(self._x, self._y)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._update_from_mouse(event.pos())
        if event.button() == Qt.MouseButton.RightButton:
            self._update_from_mouse(QPoint(self.width() // 2, self.height() // 2))
            self.positionChanged.emit(0, 0)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._update_from_mouse(event.pos())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        painter.fillRect(self.rect(), QColor("#1e1e1e"))
        
        painter.setPen(QPen(QColor("#333333"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(self.width() // 2, 0, self.width() // 2, self.height())
        painter.drawLine(0, self.height() // 2, self.width(), self.height() // 2)
        
        w = self.width() - 1
        h = self.height() - 1
        px = int((self._x - self.min_val) / (self.max_val - self.min_val) * w)
        py = int((self._y - self.min_val) / (self.max_val - self.min_val) * h)
        
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.setBrush(QBrush(QColor("#4caf50")))
        painter.drawEllipse(QPoint(px, py), 6, 6)
