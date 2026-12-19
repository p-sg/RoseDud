"""Readouts drawn over a composed view: the max/min box, markers and the cursor readout."""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

VIEW_W, VIEW_H = 480, 640  # one portrait image
THERMAL_W, THERMAL_H = 60, 80  # the portrait thermal frame behind it

# Dual view with readouts: both images shrink to 450x600 to leave a strip above them, so
# the box covers neither image and the canvas keeps its size.
STRIP_H = 40
FRAMED_W, FRAMED_H = 450, 600
FRAMED_GAP = 20
FRAME_BG = (45, 35, 25)  # the dark theme's window color (BGR)

HOT_COLOR = (50, 50, 230)
COLD_COLOR = (235, 145, 50)
WHITE = (255, 255, 255)

BOX_ORIGIN = (12, 12)
BOX_PAD = 10
BOX_ROW_H = 26
BOX_BG = (30, 30, 30)
BOX_OPACITY = 0.7
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOX_FONT_SCALE = 0.6


class Pane(NamedTuple):
    """Where one portrait image sits on the canvas."""

    x: int
    y: int
    w: int
    h: int

    def contains(self, x: int, y: int) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def point(self, thm_x: int, thm_y: int) -> Tuple[int, int]:
        """Canvas position of the center of a thermal pixel."""
        return (self.x + int((thm_x + 0.5) * self.w / THERMAL_W),
                self.y + int((thm_y + 0.5) * self.h / THERMAL_H))

    def thermal_pixel(self, x: int, y: int) -> Tuple[int, int]:
        """Thermal pixel under a canvas position, clamped to the frame."""
        return (int(np.clip((x - self.x) * THERMAL_W / self.w, 0, THERMAL_W - 1)),
                int(np.clip((y - self.y) * THERMAL_H / self.h, 0, THERMAL_H - 1)))


def view_panes(dual: bool, framed: bool = False) -> List[Pane]:
    """Image positions on the canvas. ``framed`` (dual only) leaves the readout strip."""
    if not dual:
        return [Pane(0, 0, VIEW_W, VIEW_H)]
    if not framed:
        return [Pane(0, 0, VIEW_W, VIEW_H), Pane(VIEW_W, 0, VIEW_W, VIEW_H)]
    return [Pane(FRAMED_GAP, STRIP_H, FRAMED_W, FRAMED_H),
            Pane(2 * FRAMED_GAP + FRAMED_W, STRIP_H, FRAMED_W, FRAMED_H)]


def frame_dual_view(canvas: np.ndarray) -> np.ndarray:
    """Same-size copy of a dual view with its two images moved below the readout strip."""
    out = np.full_like(canvas, FRAME_BG)
    for src, dst in zip(view_panes(True), view_panes(True, framed=True)):
        image = canvas[src.y:src.y + src.h, src.x:src.x + src.w]
        out[dst.y:dst.y + dst.h, dst.x:dst.x + dst.w] = cv2.resize(
            image, (dst.w, dst.h), interpolation=cv2.INTER_AREA)
    return out


def readout_box_rect(texts: Sequence[str], strip: bool = False) -> Tuple[int, int, int, int]:
    """(x, y, w, h) of the readout box: stacked rows, or one row inside the dual view's strip."""
    widths = [cv2.getTextSize(t, FONT, BOX_FONT_SCALE, 1)[0][0] + BOX_ROW_H for t in texts]
    if strip:
        h = BOX_ROW_H + 6
        return FRAMED_GAP, (STRIP_H - h) // 2, sum(widths) + BOX_PAD * (len(texts) + 1), h
    x, y = BOX_ORIGIN
    return x, y, max(widths) + 2 * BOX_PAD, BOX_ROW_H * len(texts) + BOX_PAD


def draw_readout_box(img: np.ndarray, hot: str, cold: str, strip: bool = False) -> None:
    """Max (red dot) and min (blue dot) temperatures on a translucent box, top left."""
    x, y, w, h = readout_box_rect((hot, cold), strip)
    area = img[y:y + h, x:x + w]
    area[:] = cv2.addWeighted(np.full_like(area, BOX_BG), BOX_OPACITY, area, 1.0 - BOX_OPACITY, 0)
    left = x + BOX_PAD
    row_y = y + h // 2 if strip else y + (BOX_PAD + BOX_ROW_H) // 2
    for text, color in ((hot, HOT_COLOR), (cold, COLD_COLOR)):
        cv2.circle(img, (left + 7, row_y), 6, color, -1, cv2.LINE_AA)
        cv2.circle(img, (left + 7, row_y), 7, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, text, (left + BOX_ROW_H - 4, row_y + 6), FONT, BOX_FONT_SCALE,
                    WHITE, 1, cv2.LINE_AA)
        if strip:
            left += cv2.getTextSize(text, FONT, BOX_FONT_SCALE, 1)[0][0] + BOX_ROW_H + BOX_PAD
        else:
            row_y += BOX_ROW_H


def draw_spot_marker(img: np.ndarray, pt: Tuple[int, int], color: Tuple[int, int, int]) -> None:
    """Small dot in a white ring, matching the dots in the readout box."""
    cv2.circle(img, pt, 8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(img, pt, 5, color, -1, cv2.LINE_AA)
    cv2.circle(img, pt, 8, WHITE, 1, cv2.LINE_AA)


def draw_center_spot(img: np.ndarray, pt: Tuple[int, int], label: str) -> None:
    x, y = pt
    cv2.drawMarker(img, (x, y), WHITE, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, label, (x + 10, y + 4), FONT, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, (x + 10, y + 4), FONT, 0.42, WHITE, 1, cv2.LINE_AA)


def draw_cursor_readout(img: np.ndarray, pt: Tuple[int, int], text: str) -> None:
    x, y = pt
    cv2.drawMarker(img, (x, y), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
    cv2.circle(img, (x, y), 8, (0, 255, 0), 1)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 2)
    bx, by = x + 12, max(25, y - 12)
    cv2.rectangle(img, (bx - 4, by - th - 4), (bx + tw + 4, by + 6), (20, 20, 20), -1)
    cv2.rectangle(img, (bx - 4, by - th - 4), (bx + tw + 4, by + 6), (0, 255, 0), 1)
    cv2.putText(img, text, (bx, by), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def pane_at(panes: Sequence[Pane], x: int, y: int) -> Optional[Pane]:
    return next((p for p in panes if p.contains(x, y)), None)
