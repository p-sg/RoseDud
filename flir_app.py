"""
RoseDud: PyQt6 thermal & visual viewer for the FLIR One (Gen 1) sled.

Usage:
    python flir_app.py [--mock] [-v | --verbose | --debug] [--calib PATH] [--snapshot-dir PATH]
    python flir_app.py --fetch NAME [--fetch NAME ...] [--out DIR]
"""

import argparse
import hashlib
import logging
import os
import struct
import sys
import time
from typing import Tuple, Optional
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QCheckBox, QFrame,
    QSizePolicy, QSlider, QGroupBox, QScrollArea, QSplitter,
)
from PyQt6.QtCore import Qt, QTimer, QSettings
from PyQt6.QtGui import QImage, QPixmap, QFont, QIcon
import qdarkstyle

from flir_calib import FlirCalibration
from flir_lcf import LensCorrectionMap
from flir_protocol import RosebudFrame
from flir_usb import FileIOFetchError, FlirUsbStreamer
from iap2 import format_charging_state
from gui_files import CameraFilesDialog
from gui_telemetry import VospiTelemetryDialog
from gui_video import VideoLabel
from gui_xypad import XYPadWidget
from sled_files import CalibrationFiles, save_file

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(APP_DIR, "assets")
CAMERA_FILES_DIR = os.path.join(APP_DIR, "camera_files")
# Remembered by "Use as Calibration"; --calib / --lcf override them.
SETTING_CALIB = "calibration/calib_path"
SETTING_LCF = "calibration/lcf_path"
SIDEBAR_MIN_WIDTH = 240
SIDEBAR_DEFAULT_WIDTH = 290

logger = logging.getLogger("rosedud.app")

# Color palettes
COLORMAPS = [
    ("Ironbow", "ironbow"),
    ("Inferno", cv2.COLORMAP_INFERNO),
    ("Turbo", cv2.COLORMAP_TURBO),
    ("Jet / Rainbow", cv2.COLORMAP_JET),
    ("Hot", cv2.COLORMAP_HOT),
    ("White-Hot", "whitehot"),
    ("Black-Hot", "blackhot"),
    ("Ocean", cv2.COLORMAP_OCEAN)
]

# Fusion distance slider: positions are inverse distance in steps of 1/300 m^-1, so
# 30 = 10 m, 100 = 3 m, 3000 = 0.1 m (parallax grows with 1/d, so this spacing is even).
# The ends match the distances FLIR's software accepts (FUSION_MIN/MAX_DISTANCE_M).
FUSION_SLIDER_SCALE = 300
FUSION_SLIDER_MIN = 30  # 10 m
FUSION_SLIDER_MAX = 3000  # 0.1 m


def fusion_distance_from_slider(value: int) -> float:
    """Slider position -> object distance in meters."""
    value = min(FUSION_SLIDER_MAX, max(FUSION_SLIDER_MIN, int(value)))
    return FUSION_SLIDER_SCALE / float(value)


def fusion_slider_from_distance(distance_m: float) -> int:
    """Object distance in meters -> nearest slider position, clamped to the slider range."""
    if not distance_m > 0:
        return FUSION_SLIDER_MAX
    return int(min(FUSION_SLIDER_MAX, max(FUSION_SLIDER_MIN, round(FUSION_SLIDER_SCALE / distance_m))))


def format_distance(distance_m: float) -> str:
    return f"{distance_m:.2f} m"


VIEW_MODES = [
    "Thermal View",
    "Visual View",
    "Dual Side-by-Side",
    "MSX Edge Fusion",
    "Alpha Blend Fusion"
]

def generate_ironbow_lut() -> np.ndarray:
    points = [
        (0.00, (0, 0, 0)),
        (0.15, (80, 0, 40)),
        (0.35, (180, 20, 100)),
        (0.60, (20, 40, 220)),
        (0.80, (0, 180, 255)),
        (0.95, (200, 255, 255)),
        (1.00, (255, 255, 255))
    ]
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        pos = i / 255.0
        for j in range(len(points) - 1):
            p0, c0 = points[j]
            p1, c1 = points[j + 1]
            if p0 <= pos <= p1:
                t = (pos - p0) / (p1 - p0)
                b = int(c0[0] + t * (c1[0] - c0[0]))
                g = int(c0[1] + t * (c1[1] - c0[1]))
                r = int(c0[2] + t * (c1[2] - c0[2]))
                lut[i, 0] = [b, g, r]
                break
    return lut

IRONBOW_LUT = generate_ironbow_lut()


class FlirViewerApp(QMainWindow):
    def __init__(self, streamer: FlirUsbStreamer, calib: FlirCalibration,
                 snapshot_dir: Optional[str] = None,
                 settings: Optional[QSettings] = None):
        super().__init__()
        self.streamer = streamer
        self.calib = calib
        self.snapshot_dir = snapshot_dir or os.path.join(APP_DIR, "snapshots")
        # Window geometry and splitter position persist between runs.
        self.settings = settings if settings is not None else QSettings("RoseDud", "RoseDud")

        self.setWindowTitle("RoseDud - FLIR ONE Gen 1 Thermal Viewer")
        self.resize(1024, 768)
        
        # State
        self.colormap_idx = 0
        self.view_mode_idx = 0
        self.temp_unit_celsius = False
        self.show_crosshairs = True
        self.alpha_blend_weight = 0.55
        self.msx_offset_x = 0
        self.msx_offset_y = 0
        # Factory alignment from calib.rsc; the XY pad adds a manual trim on top. The
        # model refers to the lens-corrected thermal image, so it needs the LCF map.
        self.fusion_factory = bool(getattr(self.calib, "lcf_loaded", False))
        self.fusion_distance_m = float(getattr(self.calib, "fusion_fix_distance", 3.0))
        
        self.cursor_x = -1
        self.cursor_y = -1
        self.current_frame: Optional[RosebudFrame] = None
        self._new_frame = False
        self._vospi_dialog: Optional[VospiTelemetryDialog] = None
        self._files_dialog: Optional[CameraFilesDialog] = None

        self.t_min_smooth = 20.0
        self.t_max_smooth = 35.0
        
        self.fps_timer = time.time()
        self.fps_counter = 0
        self.current_fps = 0.0
        
        # Redraw only when a new frame arrives or something that affects the picture
        # changes; the poll timer runs faster than the camera (~8.5 fps).
        self._last_render_key = None
        self._last_telemetry_update = 0.0
        self._ffc_banner_state = None

        self._setup_ui()
        self._restore_layout()
        
        # Streaming Timer
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(33)  # ~30fps poll

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Draggable divider between the viewer (left) and the sidebar (right).
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(8)
        main_layout.addWidget(self.splitter)

        # Left Side: Video Canvas with Overlay Layout
        video_widget = QWidget()
        video_layout = QVBoxLayout(video_widget)
        video_layout.setContentsMargins(0, 0, 0, 0)
        
        self.lbl_calib_warning = QLabel("")
        self.lbl_calib_warning.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_calib_warning.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        self.lbl_calib_warning.hide()
        video_layout.addWidget(self.lbl_calib_warning)
        
        self.video_label = VideoLabel()
        # Transparent and borderless: space the scaled image does not fill shows the
        # window's own theme background instead of black bars.
        self.video_label.setStyleSheet(
            "background-color: transparent; border: none; padding: 0px; margin: 0px;"
        )
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video_label.mouse_moved.connect(self._on_mouse_move)
        video_layout.addWidget(self.video_label, stretch=1)
        
        self.splitter.addWidget(video_widget)
        
        # Right Side: Sidebar Scroll Area
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(SIDEBAR_MIN_WIDTH)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar = scroll_area
        
        sidebar_frame = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_frame)
        sidebar_layout.setContentsMargins(5, 5, 5, 5)
        sidebar_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll_area.setWidget(sidebar_frame)
        self.splitter.addWidget(scroll_area)
        # The video column takes the extra space when the window is resized.
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([max(1, self.width() - SIDEBAR_DEFAULT_WIDTH), SIDEBAR_DEFAULT_WIDTH])
        
        # Settings
        lbl_font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        
        lbl_controls = QLabel("CONTROLS")
        lbl_controls.setFont(lbl_font)
        sidebar_layout.addWidget(lbl_controls)
        
        self.cb_view_mode = QComboBox()
        self.cb_view_mode.addItems(VIEW_MODES)
        self.cb_view_mode.currentIndexChanged.connect(self._on_view_mode_changed)
        sidebar_layout.addWidget(QLabel("View Mode:"))
        sidebar_layout.addWidget(self.cb_view_mode)
        
        self.cb_colormap = QComboBox()
        self.cb_colormap.addItems([c[0] for c in COLORMAPS])
        self.cb_colormap.currentIndexChanged.connect(self._on_colormap_changed)
        sidebar_layout.addWidget(QLabel("Colormap:"))
        sidebar_layout.addWidget(self.cb_colormap)
        
        self.chk_celsius = QCheckBox("Celsius Units")
        self.chk_celsius.setChecked(False)
        self.chk_celsius.toggled.connect(self._on_celsius_toggled)
        sidebar_layout.addWidget(self.chk_celsius)
        
        self.chk_crosshairs = QCheckBox("Show Spot Crosshairs")
        self.chk_crosshairs.setChecked(True)
        self.chk_crosshairs.toggled.connect(self._on_crosshairs_toggled)
        sidebar_layout.addWidget(self.chk_crosshairs)
        
        btn_snapshot = QPushButton("Take Snapshot")
        btn_snapshot.clicked.connect(self._save_snapshot)
        sidebar_layout.addWidget(btn_snapshot)
        
        sidebar_layout.addSpacing(15)
        lbl_telemetry = QLabel("TELEMETRY")
        lbl_telemetry.setFont(lbl_font)
        sidebar_layout.addWidget(lbl_telemetry)
        
        # Dynamic Labels
        self.lbl_fps = QLabel("FPS: 0.0")
        self.lbl_frame_idx = QLabel("Frame: #0")
        self.lbl_calib_info = QLabel("Calib: Offset=-- Gain=--")
        self.lbl_shutter = QLabel("Shutter Temp: -- K")
        self.lbl_batt = QLabel("Battery: -- V (--%)")
        self.lbl_shutter_state = QLabel("Shutter State: --")
        self.lbl_sensor = QLabel("Sensor: --")
        
        for lbl in (
            self.lbl_fps,
            self.lbl_frame_idx,
            self.lbl_calib_info,
            self.lbl_shutter,
            self.lbl_batt,
            self.lbl_shutter_state,
            self.lbl_sensor,
        ):
            lbl.setFont(QFont("Segoe UI", 9))
            lbl.setWordWrap(True)
            sidebar_layout.addWidget(lbl)

        btn_vospi = QPushButton("VoSPI Telemetry…")
        btn_vospi.clicked.connect(self._open_vospi_telemetry)
        sidebar_layout.addWidget(btn_vospi)

        btn_files = QPushButton("Camera Files…")
        btn_files.clicked.connect(self._open_camera_files)
        sidebar_layout.addWidget(btn_files)
            
        # Sled / Device Information Group (hidden until sledInformation is received)
        self.grp_sled_info = QGroupBox("Device Information")
        sled_layout = QVBoxLayout()
        sled_layout.setSpacing(4)
        
        self.lbl_sled_board = QLabel("Board: --")
        self.lbl_sled_lepton = QLabel("Lepton: --")
        self.lbl_sled_fw = QLabel("Firmware: --")
        self.lbl_sled_mode = QLabel("Mode: --")
        
        for lbl in (self.lbl_sled_board, self.lbl_sled_lepton, self.lbl_sled_fw, self.lbl_sled_mode):
            lbl.setFont(QFont("Segoe UI", 9))
            lbl.setWordWrap(True)
            sled_layout.addWidget(lbl)
            
        self.grp_sled_info.setLayout(sled_layout)
        self.grp_sled_info.hide()
        sidebar_layout.addWidget(self.grp_sled_info)
            
        # Interactive Tuning Controls
        tuning_group = QGroupBox("Tuning & Blending")
        tuning_layout = QVBoxLayout()
        
        self.chk_fusion_factory = QCheckBox("Factory Alignment (calib.rsc)")
        self.chk_fusion_factory.setChecked(self.fusion_factory)
        if not self.calib.lcf_loaded:
            self.chk_fusion_factory.setEnabled(False)
            self.chk_fusion_factory.setToolTip(
                "Needs the lens-correction map: get it with Camera Files…, or start with --lcf"
            )
        self.chk_fusion_factory.toggled.connect(self._on_fusion_factory_toggled)
        tuning_layout.addWidget(self.chk_fusion_factory)

        self.lbl_fusion_distance = QLabel(f"Fusion Distance: {format_distance(self.fusion_distance_m)}")
        tuning_layout.addWidget(self.lbl_fusion_distance)
        self.slider_fusion_distance = QSlider(Qt.Orientation.Horizontal)
        self.slider_fusion_distance.setRange(FUSION_SLIDER_MIN, FUSION_SLIDER_MAX)
        # Near on the left, far on the right.
        self.slider_fusion_distance.setInvertedAppearance(True)
        self.slider_fusion_distance.setValue(fusion_slider_from_distance(self.fusion_distance_m))
        self.slider_fusion_distance.setEnabled(self.fusion_factory)
        self.slider_fusion_distance.valueChanged.connect(self._on_fusion_distance_changed)
        tuning_layout.addWidget(self.slider_fusion_distance)

        self.lbl_msx = QLabel(f"MSX Fine Trim (X / Y): {self.msx_offset_x} / {self.msx_offset_y}")
        tuning_layout.addWidget(self.lbl_msx)
        self.pad_msx = XYPadWidget(min_val=-100, max_val=100)
        self.pad_msx.positionChanged.connect(self._on_msx_pad_changed)
        tuning_layout.addWidget(self.pad_msx, alignment=Qt.AlignmentFlag.AlignHCenter)
        
        self.lbl_alpha = QLabel(f"Alpha Blend Weight: {self.alpha_blend_weight}")
        tuning_layout.addWidget(self.lbl_alpha)
        self.slider_alpha = QSlider(Qt.Orientation.Horizontal)
        self.slider_alpha.setRange(0, 100)
        self.slider_alpha.setValue(int(self.alpha_blend_weight * 100))
        self.slider_alpha.valueChanged.connect(self._on_alpha_changed)
        tuning_layout.addWidget(self.slider_alpha)
        
        eps_pct = int(round(float(getattr(self.calib, "emissivity", 1.0)) * 100))
        self.lbl_emissivity = QLabel(f"Emissivity: {eps_pct / 100.0:.2f}")
        tuning_layout.addWidget(self.lbl_emissivity)
        self.slider_emissivity = QSlider(Qt.Orientation.Horizontal)
        self.slider_emissivity.setRange(50, 100)
        self.slider_emissivity.setValue(eps_pct)
        self.slider_emissivity.valueChanged.connect(self._on_emissivity_changed)
        tuning_layout.addWidget(self.slider_emissivity)

        refl_c = float(getattr(self.calib, "reflected_temp_k", 293.15)) - 273.15
        self.lbl_refl = QLabel(f"Reflected Temp: {self._format_temp(refl_c)}")
        tuning_layout.addWidget(self.lbl_refl)
        self.slider_refl = QSlider(Qt.Orientation.Horizontal)
        self.slider_refl.setRange(-20, 50)
        self.slider_refl.setValue(int(round(refl_c)))
        self.slider_refl.valueChanged.connect(self._on_refl_changed)
        tuning_layout.addWidget(self.slider_refl)
        
        tuning_group.setLayout(tuning_layout)
        sidebar_layout.addWidget(tuning_group)
        
        sidebar_layout.addStretch()

    def _restore_layout(self) -> None:
        geometry = self.settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        splitter_state = self.settings.value("window/splitter")
        if splitter_state is not None:
            self.splitter.restoreState(splitter_state)

    def _save_layout(self) -> None:
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/splitter", self.splitter.saveState())
        self.settings.sync()

    def _on_msx_pad_changed(self, x, y):
        self.msx_offset_x = x
        self.msx_offset_y = y
        self.lbl_msx.setText(f"MSX Fine Trim (X / Y): {self.msx_offset_x} / {self.msx_offset_y}")

    def _on_fusion_factory_toggled(self, checked):
        self.fusion_factory = bool(checked)
        self.slider_fusion_distance.setEnabled(self.fusion_factory)

    def _on_fusion_distance_changed(self, val):
        self.fusion_distance_m = fusion_distance_from_slider(val)
        self.lbl_fusion_distance.setText(f"Fusion Distance: {format_distance(self.fusion_distance_m)}")
        
    def _on_alpha_changed(self, val):
        self.alpha_blend_weight = val / 100.0
        self.lbl_alpha.setText(f"Alpha Blend Weight: {self.alpha_blend_weight:.2f}")
        
    def _on_emissivity_changed(self, val):
        self.calib.emissivity = max(val / 100.0, 0.001)
        self.lbl_emissivity.setText(f"Emissivity: {self.calib.emissivity:.2f}")

    def _on_refl_changed(self, val):
        self.calib.reflected_temp_k = float(val) + 273.15
        self.calib.atmospheric_temp_k = self.calib.reflected_temp_k
        self.lbl_refl.setText(f"Reflected Temp: {self._format_temp(float(val))}")

    def _on_view_mode_changed(self, idx):
        self.view_mode_idx = idx
        
    def _on_colormap_changed(self, idx):
        self.colormap_idx = idx
        
    def _on_celsius_toggled(self, checked):
        self.temp_unit_celsius = checked
        self.lbl_refl.setText(
            f"Reflected Temp: {self._format_temp(self.calib.reflected_temp_k - 273.15)}"
        )
        
    def _on_crosshairs_toggled(self, checked):
        self.show_crosshairs = checked

    def _on_mouse_move(self, x, y):
        # We need to map UI label coordinates to the actual image coordinates
        if self.video_label.pixmap():
            pix_w = self.video_label.pixmap().width()
            pix_h = self.video_label.pixmap().height()
            
            lbl_w = self.video_label.width()
            lbl_h = self.video_label.height()
            
            x_off = (lbl_w - pix_w) // 2
            y_off = (lbl_h - pix_h) // 2
            
            scaled_x = x - x_off
            scaled_y = y - y_off
            
            mode = self.view_mode_idx
            orig_w = 960 if mode == 2 else 480
            orig_h = 640
            
            if pix_w > 0 and pix_h > 0:
                self.cursor_x = int(scaled_x * (orig_w / pix_w))
                self.cursor_y = int(scaled_y * (orig_h / pix_h))

    def _format_temp(self, temp_c: float) -> str:
        if self.temp_unit_celsius:
            return f"{temp_c:.1f} C"
        else:
            temp_f = (temp_c * 1.8) + 32.0
            return f"{temp_f:.1f} F"

    def _apply_colormap(self, temp_c_matrix: np.ndarray, t_min: float, t_max: float) -> np.ndarray:
        norm = np.clip((temp_c_matrix - t_min) / max(0.5, (t_max - t_min)), 0.0, 1.0)
        u8_gray = (norm * 255.0).astype(np.uint8)
        
        palette_type = COLORMAPS[self.colormap_idx][1]
        if palette_type == "ironbow":
            colored = cv2.applyColorMap(u8_gray, IRONBOW_LUT)
        elif palette_type == "whitehot":
            colored = cv2.cvtColor(u8_gray, cv2.COLOR_GRAY2BGR)
        elif palette_type == "blackhot":
            colored = cv2.cvtColor(255 - u8_gray, cv2.COLOR_GRAY2BGR)
        else:
            colored = cv2.applyColorMap(u8_gray, palette_type)
        return colored

    def _generate_msx_fusion(self, thermal_color: np.ndarray, visual_bgr: np.ndarray) -> np.ndarray:
        vis_resized = cv2.resize(visual_bgr, (thermal_color.shape[1], thermal_color.shape[0]))
        vis_gray = cv2.cvtColor(vis_resized, cv2.COLOR_BGR2GRAY)
        edges = cv2.Laplacian(vis_gray, cv2.CV_16S, ksize=3)
        edges = cv2.convertScaleAbs(edges, alpha=1.5)
        edges = cv2.GaussianBlur(edges, (3, 3), 0)
        edge_3c = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR) / 255.0
        fused = np.clip(thermal_color.astype(np.float32) * (1.0 - 0.5 * edge_3c) + (edge_3c * 255.0 * 0.4), 0, 255).astype(np.uint8)
        return fused

    def _render_key(self) -> tuple:
        """Everything besides the frame that changes the rendered picture."""
        size = self.video_label.size()
        return (
            self.view_mode_idx, self.colormap_idx, self.temp_unit_celsius,
            self.show_crosshairs, self.alpha_blend_weight,
            self.msx_offset_x, self.msx_offset_y,
            self.fusion_factory, self.fusion_distance_m,
            self.cursor_x, self.cursor_y, size.width(), size.height(),
            self.calib.emissivity, self.calib.reflected_temp_k,
        )

    def _update_frame(self):
        # Non-blocking: the poll timer must not stall the GUI thread waiting for USB.
        frame = self.streamer.get_latest_frame(timeout=0)
        self._new_frame = frame is not None
        if frame is not None:
            self.current_frame = frame

            # FPS Calculation
            self.fps_counter += 1
            now = time.time()
            if now - self.fps_timer >= 1.0:
                self.current_fps = self.fps_counter / (now - self.fps_timer)
                self.fps_counter = 0
                self.fps_timer = now
                self.lbl_fps.setText(f"FPS: {self.current_fps:.1f}")

        if self.current_frame is not None:
            key = self._render_key()
            if self._new_frame or key != self._last_render_key:
                self._last_render_key = key
                self._display_canvas(self._render_cv2(self.current_frame))

        # Text labels follow the frame; battery/sled info arrives without frames,
        # so also refresh twice a second.
        now = time.monotonic()
        if self._new_frame or now - self._last_telemetry_update >= 0.5:
            self._last_telemetry_update = now
            self._update_telemetry(self.current_frame)

    def _display_canvas(self, rendered_view: np.ndarray) -> None:
        # Convert BGR to RGB for PyQt
        rgb_image = cv2.cvtColor(rendered_view, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(q_img)
        # Scale pixmap to fit the video_label while keeping aspect ratio; the label
        # centers it (the cursor mapping in _on_mouse_move relies on that).
        scaled_pix = pix.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(scaled_pix)

    def _thermal_pixel(self, cursor_x: int, cursor_y: int) -> Tuple[int, int]:
        """Canvas cursor position -> (x, y) in the 60x80 rotated thermal image."""
        # In side-by-side mode the right half is the visual image; map it
        # back onto the same thermal pixel as the left half.
        img_x = cursor_x % 480
        thm_px_x = int(np.clip(img_x / (480.0 / 60.0), 0, 59))
        thm_px_y = int(np.clip(cursor_y / (640.0 / 80.0), 0, 79))
        return thm_px_x, thm_px_y

    def _visual_alignment_matrix(self, visual_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
        """
        Affine matrix placing the (portrait, 640x480) visual image on the thermal
        canvas: FLIR's factory alignment at the chosen distance when enabled (it
        needs the LCF map), plus the XY pad trim in canvas pixels. None when it
        would be the identity.
        """
        if self.fusion_factory and self.calib.lcf_loaded:
            # The thermal frame is lens-corrected while the LCF is active; otherwise
            # the visual image goes onto the raw grid via the map's affine fit.
            raw_from_corrected = None if self.calib.lcf_active else self.calib.lcf_affine
            m = self.calib.get_fusion_affine_matrix(
                visual_shape, (640, 480), self.fusion_distance_m,
                thermal_shape=(80, 60), raw_from_corrected=raw_from_corrected,
            ).copy()
        elif self.msx_offset_x or self.msx_offset_y:
            m = np.float32([[1, 0, 0], [0, 1, 0]])
        else:
            return None
        m[0, 2] += self.msx_offset_x
        m[1, 2] += self.msx_offset_y
        return m

    def _render_cv2(self, frame: RosebudFrame) -> np.ndarray:
        temp_c = cv2.rotate(frame.thermal_celsius, cv2.ROTATE_90_CLOCKWISE)
        raw_thm = cv2.rotate(frame.thermal_raw, cv2.ROTATE_90_CLOCKWISE)
        
        frame_min = float(np.min(temp_c))
        frame_max = float(np.max(temp_c))
        # Smooth the color range once per camera frame (re-renders of the same frame,
        # e.g. on mouse moves, leave it alone). 0.3/frame matches the old feel, when
        # the range was nudged by 0.15 on every ~2.5 UI redraws per frame.
        if self._new_frame:
            self.t_min_smooth = 0.7 * self.t_min_smooth + 0.3 * frame_min
            self.t_max_smooth = 0.7 * self.t_max_smooth + 0.3 * frame_max
        
        thermal_80x60 = self._apply_colormap(temp_c, self.t_min_smooth, self.t_max_smooth)
        thermal_upscaled = cv2.resize(thermal_80x60, (480, 640), interpolation=cv2.INTER_CUBIC)
        
        visual_img = frame.visual_image
        if visual_img is None:
            visual_img = np.zeros((640, 480, 3), dtype=np.uint8)
            cv2.putText(visual_img, "No Visual Stream", (130, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
        else:
            visual_img = cv2.rotate(visual_img, cv2.ROTATE_90_CLOCKWISE)
            if visual_img.shape[:2] != (640, 480):
                visual_img = cv2.resize(visual_img, (480, 640))
                
        if frame.visual_image is not None:
            M = self._visual_alignment_matrix(visual_img.shape)
            if M is not None:
                visual_img = cv2.warpAffine(visual_img, M, (480, 640))
            
        mode = self.view_mode_idx
        if mode == 0:
            main_canvas = thermal_upscaled.copy()
            active_w, active_h = 480, 640
        elif mode == 1:
            main_canvas = visual_img.copy()
            active_w, active_h = 480, 640
        elif mode == 2:
            main_canvas = np.hstack([thermal_upscaled, visual_img])
            active_w, active_h = 960, 640
        elif mode == 3:
            main_canvas = self._generate_msx_fusion(thermal_upscaled, visual_img)
            active_w, active_h = 480, 640
        else:
            main_canvas = cv2.addWeighted(
                thermal_upscaled, self.alpha_blend_weight,
                visual_img, 1.0 - self.alpha_blend_weight, 0
            )
            active_w, active_h = 480, 640
            
        if self.show_crosshairs and mode != 1:
            min_loc = np.unravel_index(np.argmin(temp_c), temp_c.shape)
            max_loc = np.unravel_index(np.argmax(temp_c), temp_c.shape)
            
            scale_x = 480.0 / 60.0
            scale_y = 640.0 / 80.0
            
            max_pt = (int((max_loc[1] + 0.5) * scale_x), int((max_loc[0] + 0.5) * scale_y))
            min_pt = (int((min_loc[1] + 0.5) * scale_x), int((min_loc[0] + 0.5) * scale_y))
            center_pt = (240, 320)
            
            uncal = "" if frame.temps_calibrated else " (uncal)"
            self._draw_crosshair(main_canvas, max_pt, (0, 0, 255), f"MAX: {self._format_temp(frame_max)}{uncal}")
            self._draw_crosshair(main_canvas, min_pt, (255, 255, 0), f"MIN: {self._format_temp(frame_min)}{uncal}")
            self._draw_crosshair(main_canvas, center_pt, (255, 255, 255), f"CTR: {self._format_temp(frame.center_temp_c)}{uncal}")

        # Shutter-offset fallback: re-estimate its offset from each new closed-shutter
        # frame after a valid FFC (no effect on the RBFO path). The UI redraws faster
        # than frames arrive, so feed each frame once.
        ffc_state = (frame.ffc_state or "").upper()
        shutter_closed = (frame.shutter_state or "").lower() in ("closed", "ffc")
        if self._new_frame and shutter_closed and ("VALID" in ffc_state or "APPROX" in ffc_state):
            self.calib.perform_ffc(frame.thermal_raw, frame.shutter_temp_k)

        # Gen 1 shutter is manual (no actuator); prompt when the Lepton wants an FFC.
        self._update_ffc_shutter_prompt(frame)

        if 0 <= self.cursor_x < active_w and 0 <= self.cursor_y < active_h:
            thm_px_x, thm_px_y = self._thermal_pixel(self.cursor_x, self.cursor_y)
            spot_temp = temp_c[thm_px_y, thm_px_x]
            
            cv2.drawMarker(main_canvas, (self.cursor_x, self.cursor_y), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
            cv2.circle(main_canvas, (self.cursor_x, self.cursor_y), 8, (0, 255, 0), 1)
            
            uncal = "" if frame.temps_calibrated else " uncal"
            txt = f"{self._format_temp(spot_temp)}{uncal} (raw: {raw_thm[thm_px_y, thm_px_x]})"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            bx, by = self.cursor_x + 12, max(25, self.cursor_y - 12)
            cv2.rectangle(main_canvas, (bx - 4, by - th - 4), (bx + tw + 4, by + 6), (20, 20, 20), -1)
            cv2.rectangle(main_canvas, (bx - 4, by - th - 4), (bx + tw + 4, by + 6), (0, 255, 0), 1)
            cv2.putText(main_canvas, txt, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return main_canvas

    def _update_ffc_shutter_prompt(self, frame: RosebudFrame) -> None:
        """Banner prompting a manual shutter close when an FFC is needed."""
        ffc = (frame.ffc_state or "").upper()
        shutter = (frame.shutter_state or "").lower()
        closed = shutter in ("closed", "ffc")
        row_a = (frame.telemetry or {}).get("row_a") or {}
        desired = bool(row_a.get("ffc_desired")) or "DESIRED" in ffc
        invalid = "INVALID" in ffc or ffc in ("", "UNKNOWN")
        in_progress = "PROGRESS" in ffc
        radiometric = any(s in ffc for s in ("VALID", "APPROX"))

        if closed and (in_progress or not radiometric):
            state = ("CALIBRATING... KEEP SHUTTER CLOSED", "#c62828")
        elif closed and radiometric:
            state = ("CALIBRATION COMPLETE - YOU MAY OPEN THE SHUTTER", "#2e7d32")
        elif desired or invalid or not frame.temps_calibrated:
            state = ("CALIBRATION NEEDED - SLIDE THE SHUTTER CLOSED", "#ef6c00")
        else:
            state = None

        # Only touch the widget when the banner changes: setStyleSheet re-polishes
        # the label and is costly at the UI redraw rate.
        if state == self._ffc_banner_state:
            return
        self._ffc_banner_state = state
        warn = self.lbl_calib_warning
        if state is None:
            warn.hide()
            return
        text, color = state
        warn.setText(text)
        warn.setStyleSheet(
            f"color: white; background-color: {color}; padding: 5px; border-radius: 5px;"
        )
        warn.show()

    def _draw_crosshair(self, img: np.ndarray, pt: Tuple[int, int], color: Tuple[int, int, int], label: str) -> None:
        x, y = pt
        cv2.drawMarker(img, (x, y), color, cv2.MARKER_CROSS, 16, 2)
        cv2.putText(img, label, (x + 10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x + 10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    def _open_vospi_telemetry(self):
        if self._vospi_dialog is None:
            self._vospi_dialog = VospiTelemetryDialog(self)
        self._vospi_dialog.update_from_frame(
            self.current_frame, force=True, use_celsius=self.temp_unit_celsius
        )
        self._vospi_dialog.show()
        self._vospi_dialog.raise_()
        self._vospi_dialog.activateWindow()

    def _open_camera_files(self):
        if self._files_dialog is None:
            # Keep synthetic files away from real ones.
            folder = os.path.join(CAMERA_FILES_DIR, "mock") if self.streamer.mock_mode else CAMERA_FILES_DIR
            self._files_dialog = CameraFilesDialog(self.streamer, folder, self)
            self._files_dialog.calibration_ready.connect(self._use_calibration)
            self._files_dialog.calibration_forgotten.connect(self._forget_calibration)
        self._files_dialog.show()
        self._files_dialog.raise_()
        self._files_dialog.activateWindow()

    def _use_calibration(self, files: CalibrationFiles) -> None:
        """Switch to the given calibration files now and, for a real sled, at every start."""
        self.calib.raw_dict.clear()
        self.calib.load_from_file(files.calib_path)
        self.slider_fusion_distance.setValue(
            fusion_slider_from_distance(self.calib.fusion_fix_distance)
        )
        if files.lcf_path:
            self.calib.load_lcf(files.lcf_path)
            self.chk_fusion_factory.setEnabled(True)
            self.chk_fusion_factory.setToolTip("")
            self.chk_fusion_factory.setChecked(True)
        msg = "Calibration loaded" + (", factory alignment on." if files.lcf_path else ".")
        if self.streamer.mock_mode:
            msg += " Not remembered (mock mode)."
        else:
            self.settings.setValue(SETTING_CALIB, os.path.abspath(files.calib_path))
            if files.lcf_path:
                self.settings.setValue(SETTING_LCF, os.path.abspath(files.lcf_path))
            else:
                self.settings.remove(SETTING_LCF)
            self.settings.sync()
            msg += " It will be used at every start."
        logger.info(f"[Notice]: {msg}")
        self._files_dialog.append_log(msg)

    def _forget_calibration(self) -> None:
        self.settings.remove(SETTING_CALIB)
        self.settings.remove(SETTING_LCF)
        self.settings.sync()
        self._files_dialog.append_log(
            "Remembered calibration forgotten; the next start uses the defaults."
        )

    def _update_telemetry(self, frame: Optional[RosebudFrame]):
        if frame is not None:
            self.lbl_frame_idx.setText(f"Frame: #{frame.sequence}")
            
            c = self.calib
            if c.using_rbfo:
                curve = (f"RBFO: R={c.rbfo['R']:.0f} B={c.rbfo['B']:.1f} "
                         f"F={c.rbfo['F']:.1f} O={c.rbfo['O']:.1f}")
            else:
                curve = (f"Shutter offset: Offset={c.dynamic_offset:.0f} Gain={c.linear_gain:.0f}\n"
                         f"Planck: R={c.rsc_R:.0f} B={c.rsc_B:.1f} F={c.rsc_F:.1f}")
            self.lbl_calib_info.setText(
                f"{curve}\n"
                f"ε={c.emissivity:.2f}  T_refl={self._format_temp(c.reflected_temp_k - 273.15)}"
                + ("  LCF on (experimental)" if c.lcf_active else "")
                + ("" if frame.temps_calibrated else "\nNot calibrated yet: close the shutter")
            )
            
            tk = frame.shutter_temp_k
            tc = tk - 273.15
            if self.temp_unit_celsius:
                self.lbl_shutter.setText(f"Shutter Temp: {tk:.2f} K ({tc:.1f} C)")
            else:
                tf = (tc * 1.8) + 32.0
                self.lbl_shutter.setText(f"Shutter Temp: {tk:.2f} K ({tf:.1f} F)")
                
            self.lbl_shutter_state.setText(f"Shutter State: {frame.shutter_state} / {frame.ffc_state}")

            row_a = (frame.telemetry or {}).get("row_a") or {}
            if row_a:
                fpa_k = float(row_a.get("fpa_temp_k", frame.fpa_temp_k))
                hsg_k = float(row_a.get("housing_temp_k", frame.housing_temp_k))
                ffc = str(row_a.get("ffc_state", "unknown")).replace("_", " ")
                if row_a.get("ffc_desired"):
                    ffc = f"{ffc}, desired"
                if self.temp_unit_celsius:
                    self.lbl_sensor.setText(
                        f"Sensor: FPA {fpa_k - 273.15:.1f} C / "
                        f"Housing {hsg_k - 273.15:.1f} C\nLepton FFC: {ffc}"
                    )
                else:
                    fpa_f = ((fpa_k - 273.15) * 1.8) + 32.0
                    hsg_f = ((hsg_k - 273.15) * 1.8) + 32.0
                    self.lbl_sensor.setText(
                        f"Sensor: FPA {fpa_f:.1f} F / Housing {hsg_f:.1f} F\n"
                        f"Lepton FFC: {ffc}"
                    )
            elif frame.fpa_temp_k or frame.housing_temp_k:
                if self.temp_unit_celsius:
                    self.lbl_sensor.setText(
                        f"Sensor: FPA {frame.fpa_temp_k - 273.15:.1f} C / "
                        f"Housing {frame.housing_temp_k - 273.15:.1f} C"
                    )
                else:
                    fpa_f = ((frame.fpa_temp_k - 273.15) * 1.8) + 32.0
                    hsg_f = ((frame.housing_temp_k - 273.15) * 1.8) + 32.0
                    self.lbl_sensor.setText(
                        f"Sensor: FPA {fpa_f:.1f} F / Housing {hsg_f:.1f} F"
                    )

        if self._vospi_dialog is not None and self._vospi_dialog.isVisible():
            self._vospi_dialog.update_from_frame(
                frame, use_celsius=self.temp_unit_celsius
            )
        
        # Battery telemetry update
        if hasattr(self.streamer, 'transport') and self.streamer.transport is not None:
            if hasattr(self.streamer.transport, 'link_mgr') and self.streamer.transport.link_mgr is not None:
                link = self.streamer.transport.link_mgr
                v = getattr(link, 'battery_voltage', 0.0)
                p = getattr(link, 'battery_percentage', 0.0)
                raw_s = getattr(link, 'battery_charging_state', "Unknown")
                c = getattr(link, 'battery_charging_current', 0.0)
                s = format_charging_state(raw_s)
                
                if hasattr(self.streamer, 'debug') and self.streamer.debug:
                    logger.debug(f"[UI] Read battery from link_mgr: {v:.2f}V {p}% - {s} at {c}mA")
                
                if v > 0 or p > 0 or s != "Unknown":
                    charging_like = "charging" in s.lower() and "fault" not in s.lower()
                    if charging_like and c:
                        self.lbl_batt.setText(f"Battery: {v:.2f} V ({p:.0f}%) - {s} ({c} mA)")
                    else:
                        self.lbl_batt.setText(f"Battery: {v:.2f} V ({p:.0f}%) - {s}")

        # Sled / Device Information update
        sled = getattr(self.streamer, 'sled_info', None)
        if not sled and hasattr(self.streamer, 'transport') and self.streamer.transport:
            if hasattr(self.streamer.transport, 'link_mgr') and self.streamer.transport.link_mgr is not None:
                sled = getattr(self.streamer.transport.link_mgr, 'sled_info', None)

        if sled:
            if self.grp_sled_info.isHidden():
                self.grp_sled_info.show()

            board_sn = sled.get("serialNumberBoard", "")
            board_rev = sled.get("versionBoard", "")
            board_pn = sled.get("partNumberBoard", "")
            board_parts = []
            if board_sn:
                board_parts.append(f"Board: {board_sn}" + (f" (Rev {board_rev})" if board_rev else ""))
            if board_pn:
                board_parts.append(f"P/N: {board_pn}")
            self.lbl_sled_board.setText("\n".join(board_parts) if board_parts else "Board: --")

            lep_sn = sled.get("serialNumberLepton", "")
            lep_ver = sled.get("versionLepton", "")
            lep_qr = sled.get("leptonQR", "")
            lep_parts = []
            if lep_sn:
                lep_parts.append(f"Lepton: S/N {lep_sn}" + (f" (v{lep_ver})" if lep_ver else ""))
            if lep_qr and lep_qr != lep_sn:
                lep_parts.append(f"QR: {lep_qr}")
            self.lbl_sled_lepton.setText("\n".join(lep_parts) if lep_parts else "Lepton: --")

            esw_op = sled.get("versionRosebudOperationalESW", "")
            esw_fac = sled.get("versionRosebudFactoryESW", "")
            api_rev = sled.get("versionRosebudAPI", "") or sled.get("gitRevision", "")
            fw_parts = []
            if esw_op:
                fw_parts.append(f"Rosebud: v{esw_op}" + (f" (Fac: {esw_fac})" if esw_fac else ""))
            if api_rev:
                fw_parts.append(f"API: {api_rev}")
            self.lbl_sled_fw.setText("\n".join(fw_parts) if fw_parts else "Firmware: --")

            mode = sled.get("operatingMode", "")
            self.lbl_sled_mode.setText(f"Mode: {mode}" if mode else "Mode: --")
        else:
            if not self.grp_sled_info.isHidden():
                self.grp_sled_info.hide()

    def _save_snapshot(self) -> None:
        if self.current_frame is None:
            return
        os.makedirs(self.snapshot_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        
        temp_c = cv2.rotate(self.current_frame.thermal_celsius, cv2.ROTATE_90_CLOCKWISE)
        csv_path = os.path.join(self.snapshot_dir, f"thermal_{ts}.csv")
        np.savetxt(csv_path, temp_c, delimiter=",", fmt="%.2f")
        
        thm_color = self._apply_colormap(temp_c, self.t_min_smooth, self.t_max_smooth)
        thm_path = os.path.join(self.snapshot_dir, f"thermal_{ts}.png")
        cv2.imwrite(thm_path, cv2.resize(thm_color, (480, 640), interpolation=cv2.INTER_CUBIC))
        
        if self.current_frame.visual_image is not None:
            vis = cv2.rotate(self.current_frame.visual_image, cv2.ROTATE_90_CLOCKWISE)
            vis_path = os.path.join(self.snapshot_dir, f"visual_{ts}.jpg")
            cv2.imwrite(vis_path, vis)
            
        logger.info(f"[Snapshot Saved]: {csv_path}, {thm_path}")

    def closeEvent(self, event):
        self._save_layout()
        if self._files_dialog is not None:
            self._files_dialog.shutdown()
        self.streamer.stop()
        super().closeEvent(event)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoseDud: FLIR One (Gen 1) thermal & visual viewer")
    parser.add_argument("--mock", action="store_true", help="Run with synthetic thermal stream (for offline testing)")
    parser.add_argument("--calib", type=str, default=None,
                        help="Path to calib.rsc (default: the one chosen in Camera Files, "
                             "else next to this script)")
    parser.add_argument("--lcf", type=str, default="",
                        help="EXPERIMENTAL: path to *_LCFMap.fff for FLIR's lens correction "
                             "(crops about a quarter of the field of view on the Gen 1)")
    parser.add_argument("--radiometry", choices=("auto", "shutter-offset"), default="auto",
                        help="auto: Lepton RBFO from telemetry, shutter-offset model until it arrives "
                             "(default); shutter-offset: always use the shutter-offset model")
    parser.add_argument("--snapshot-dir", type=str, default=os.path.join(APP_DIR, "snapshots"),
                        help="Where snapshots are saved (default: snapshots/ next to this script)")
    parser.add_argument("-v", "--verbose", "--debug", dest="verbose", action="store_true",
                        help="Verbose logging: every iAP2 packet, USB interface details "
                             "(--debug is the same)")
    parser.add_argument("--fetch", metavar="NAME", action="append",
                        help="Download a file from the camera and exit, without the GUI "
                             "(repeatable; --mock serves synthetic files)")
    parser.add_argument("--out", metavar="DIR", default=None,
                        help="Where --fetch saves files (default: camera_files/ next to this "
                             "script, camera_files/mock/ with --mock)")
    return parser.parse_args(argv)


def resolve_calibration_paths(
    args: argparse.Namespace, settings: QSettings
) -> Tuple[Optional[str], Optional[str]]:
    """(calib.rsc, LCF map) to load: command line, then remembered, then next to the script."""
    calib = args.calib or settings.value(SETTING_CALIB, "", type=str)
    if calib and not os.path.exists(calib):
        logger.info(f"[Notice]: calibration file not found at {calib}.")
        calib = ""
    if not calib and not args.calib:
        calib = os.path.join(APP_DIR, "calib.rsc")
    if not calib or not os.path.exists(calib):
        logger.info("[Notice]: no calibration file; using built-in defaults.")
        calib = None
    lcf = args.lcf or settings.value(SETTING_LCF, "", type=str)
    if lcf and not os.path.exists(lcf):
        logger.info(f"[Notice]: LCF map not found at {lcf}; continuing without it.")
        lcf = None
    if lcf and not args.lcf:
        # A remembered file that has been damaged since must not keep the app from starting.
        try:
            LensCorrectionMap.from_fff(lcf)
        except (OSError, ValueError, struct.error) as e:
            logger.warning(f"[Notice]: cannot use the remembered LCF map {lcf}: {e}")
            lcf = None
    return calib, lcf or None


def run_fetch(args: argparse.Namespace) -> int:
    """--fetch: download files without the GUI. Returns a process exit code."""
    out = args.out or (os.path.join(CAMERA_FILES_DIR, "mock") if args.mock else CAMERA_FILES_DIR)
    streamer = FlirUsbStreamer(mock_mode=args.mock, full_startup=True, debug=args.verbose)
    if not streamer.connect():
        logger.error(streamer.error_message)
        return 1
    streamer.start()
    failed = 0
    try:
        for name in args.fetch:
            try:
                data = streamer.fetch_file(name)
                path = save_file(out, name, data)
                sha256 = hashlib.sha256(data).hexdigest()
                logger.info(f"{name}: {len(data)} bytes, SHA-256 {sha256}, saved to {path}")
            except (FileIOFetchError, OSError) as e:
                logger.error(str(e))
                failed += 1
    finally:
        streamer.stop()
    return 1 if failed else 0


def configure_logging(verbose: bool = False) -> int:
    """Set up console logging for the app. Returns the level used (INFO, or DEBUG if verbose)."""
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger("rosedud")
    root.setLevel(level)
    if not any(getattr(h, "_rosedud_console", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._rosedud_console = True
        root.addHandler(handler)
    return level


def app_icon_path() -> Optional[str]:
    """The app icon next to this script (.ico on Windows, .png elsewhere), or None."""
    names = ("rosedud.ico", "rosedud.png") if sys.platform == "win32" else ("rosedud.png",)
    for name in names:
        path = os.path.join(ASSETS_DIR, name)
        if os.path.isfile(path):
            return path
    return None


def apply_app_icon(app: QApplication) -> bool:
    """Set the icon for every window (main, telemetry dialog, Alt-Tab). False if missing."""
    path = app_icon_path()
    if path is None:
        return False
    icon = QIcon(path)
    if icon.isNull():
        return False
    app.setWindowIcon(icon)
    return True


def set_windows_app_id() -> None:
    """Group the taskbar button under RoseDud's icon instead of python.exe's (Windows only)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RoseDud.Viewer")
    except Exception:
        pass


def main():
    args = parse_args()
    configure_logging(args.verbose)
    # The frames are tiny (80x60 thermal, 640x480 visual): OpenCV's default pool (one
    # worker per CPU) burns far more CPU coordinating than it saves.
    cv2.setNumThreads(1)
    if args.fetch:
        sys.exit(run_fetch(args))
    set_windows_app_id()
    
    settings = QSettings("RoseDud", "RoseDud")
    calib_path, lcf_path = resolve_calibration_paths(args, settings)
    calib = FlirCalibration(
        calib_path,
        lcf_path=lcf_path,
        mode="shutter_offset" if args.radiometry == "shutter-offset" else "auto",
    )
    if lcf_path:
        logger.info(f"[Notice]: loaded LCF map from {lcf_path} (experimental)")
    streamer = FlirUsbStreamer(calib=calib, mock_mode=args.mock, full_startup=True, debug=args.verbose)
    
    if not args.mock:
        if not streamer.connect():
            logger.info(f"[Notice]: {streamer.error_message}")
            logger.info("Launching in synthetic MOCK mode for preview...")
            streamer.mock_mode = True
            streamer.connect()
            
    streamer.start()
            
    app = QApplication(sys.argv)
    apply_app_icon(app)
    
    # Apply a nice modern dark theme using qdarkstyle
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
    
    viewer = FlirViewerApp(streamer=streamer, calib=calib, snapshot_dir=args.snapshot_dir,
                           settings=settings)
    viewer.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
