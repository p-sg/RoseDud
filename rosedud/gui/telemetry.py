"""Live VoSPI telemetry dialog for the RoseDud viewer."""

import time
from typing import Optional

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QFrame, QScrollArea, QDialog, QTabWidget,
    QFormLayout,
)
from PyQt6.QtCore import Qt

from rosedud.protocol import RosebudFrame, format_duration_ms, telemetry_display_rows


class VospiTelemetryDialog(QDialog):
    """Non-modal live view of decoded VoSPI Rows A/B.

    Builds the form once, then only updates changed value labels at ~4 Hz so
    the main viewer FPS is not tanked by QWidget churn.
    """

    _GROUP_TITLES = {"A": "Row A — Sensor", "B": "Row B — Gen 1 (partly identified)"}
    _GROUP_ORDER = ("A", "B")
    _MIN_INTERVAL_S = 0.25

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VoSPI Telemetry")
        self.setMinimumSize(520, 560)
        self.resize(560, 640)
        self.setModal(False)

        layout = QVBoxLayout(self)
        self.hint = QLabel("Waiting for frames…")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self._value_labels: dict[tuple[str, str], QLabel] = {}
        self._last_values: dict[tuple[str, str], str] = {}
        self._built = False
        self._last_update_monotonic = 0.0
        self.use_celsius = True

    def _ensure_fields(self, rows: list) -> None:
        if self._built:
            return
        forms: dict[str, QFormLayout] = {}
        for group in self._GROUP_ORDER:
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(12, 12, 12, 12)
            form.setSpacing(8)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            forms[group] = form
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, self._GROUP_TITLES.get(group, f"Row {group}"))

        for group, field, _value in rows:
            form = forms.get(group)
            if form is None:
                continue
            value_lbl = QLabel("—")
            value_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value_lbl.setWordWrap(True)
            form.addRow(f"{field}:", value_lbl)
            self._value_labels[(group, field)] = value_lbl
        self._built = True

    def update_from_frame(
        self,
        frame: Optional[RosebudFrame],
        force: bool = False,
        use_celsius: Optional[bool] = None,
    ) -> None:
        if use_celsius is not None and bool(use_celsius) != self.use_celsius:
            self.use_celsius = bool(use_celsius)
            self._last_values.clear()
            force = True
        elif use_celsius is not None:
            self.use_celsius = bool(use_celsius)

        now = time.monotonic()
        if (
            not force
            and self._built
            and (now - self._last_update_monotonic) < self._MIN_INTERVAL_S
        ):
            return

        if frame is None or not frame.telemetry:
            self.hint.setText("Waiting for frames…")
            return

        rows = telemetry_display_rows(frame.telemetry, use_celsius=self.use_celsius)
        if not rows:
            self.hint.setText("Frame has no decoded VoSPI telemetry yet.")
            return

        self._ensure_fields(rows)
        self._last_update_monotonic = now

        row_a = frame.telemetry.get("row_a") or {}
        up_ms = int(row_a.get("uptime_ms", 0))
        self.hint.setText(
            f"Frame #{frame.sequence}  ·  "
            f"Lepton frame {row_a.get('frame_counter', '--')}  ·  "
            f"uptime {format_duration_ms(up_ms)}"
        )

        for group, field, value in rows:
            key = (group, field)
            if self._last_values.get(key) == value:
                continue
            self._last_values[key] = value
            lbl = self._value_labels.get(key)
            if lbl is not None:
                lbl.setText(value)
