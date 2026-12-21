"""Video display label that reports mouse movement for spot metering."""

from PyQt6.QtWidgets import QLabel
from PyQt6.QtCore import Qt, pyqtSignal


class VideoLabel(QLabel):
    mouse_moved = pyqtSignal(int, int)
    
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(1, 1)
        
    def mouseMoveEvent(self, event):
        pos = event.pos()
        # Map label coordinates to image coordinates if scaled
        self.mouse_moved.emit(pos.x(), pos.y())
