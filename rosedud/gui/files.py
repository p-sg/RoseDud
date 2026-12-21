"""Camera Files dialog: check and download files from the sled (read-only)."""

import hashlib
import os
import threading
import time
from typing import List, Optional

from PyQt6.QtCore import QRegularExpression, QThread, pyqtSignal
from PyQt6.QtGui import QRegularExpressionValidator
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from rosedud.usb.streamer import FileIOFetchCanceled, FileIOFetchError, FlirUsbStreamer
from rosedud.usb.iap2 import is_valid_sled_filename
from rosedud.usb.files import KNOWN_FILES, prepare_calibration, save_file

COL_NAME, COL_DESC, COL_STATUS, COL_SIZE, COL_SHA = range(5)


class FileTransferThread(QThread):
    """Checks or downloads a list of files, one after the other."""

    progressed = pyqtSignal(str, int)           # name, bytes so far
    file_status = pyqtSignal(str, str)          # name, status text
    file_saved = pyqtSignal(str, int, str)      # name, size, SHA-256
    logged = pyqtSignal(str)

    def __init__(self, streamer: FlirUsbStreamer, names: List[str],
                 folder: Optional[str], parent=None):
        """*folder* None: only check which files exist."""
        super().__init__(parent)
        self.streamer = streamer
        self.names = names
        self.folder = folder
        self.cancel = threading.Event()

    def run(self) -> None:
        for name in self.names:
            if self.cancel.is_set():
                break
            try:
                if self.folder is None:
                    self._probe(name)
                else:
                    self._download(name)
            except FileIOFetchCanceled:
                self.file_status.emit(name, "Canceled")
                break
            except (FileIOFetchError, OSError) as e:
                missing = getattr(e, "code", None) == -2
                self.file_status.emit(name, "Not on this unit" if missing else "Failed")
                self.logged.emit(str(e))
            except Exception as e:
                self.file_status.emit(name, "Failed")
                self.logged.emit(f"{name}: unexpected error: {e}")
        if self.cancel.is_set():
            self.logged.emit("Canceled.")

    def _probe(self, name: str) -> None:
        self.file_status.emit(name, "Checking…")
        result = self.streamer.probe(name, cancel=self.cancel)
        if result.ok:
            self.file_status.emit(name, "Available")
        else:
            self.file_status.emit(name, "Not on this unit" if result.code == -2 else "Failed")
            self.logged.emit(f"{name}: {result.message} (code {result.code})")

    def _download(self, name: str) -> None:
        self.file_status.emit(name, "Downloading…")
        started = time.monotonic()
        data = self.streamer.fetch_file(
            name, cancel=self.cancel, progress=lambda n: self.progressed.emit(name, n)
        )
        path = save_file(self.folder, name, data)
        self.file_saved.emit(name, len(data), hashlib.sha256(data).hexdigest())
        self.logged.emit(
            f"{name}: {len(data)} bytes in {time.monotonic() - started:.1f} s, saved to {path}"
        )


class CameraFilesDialog(QDialog):
    calibration_ready = pyqtSignal(object)      # usb.files.CalibrationFiles
    calibration_forgotten = pyqtSignal()

    def __init__(self, streamer: FlirUsbStreamer, folder: str, parent=None):
        super().__init__(parent)
        self.streamer = streamer
        self.worker: Optional[FileTransferThread] = None
        self.setWindowTitle("Camera Files" + (" (mock)" if streamer.mock_mode else ""))
        self.setModal(False)
        self.resize(920, 600)

        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Name", "Description", "Status", "Size", "SHA-256"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_DESC, QHeaderView.ResizeMode.Stretch)
        for f in KNOWN_FILES:
            self._add_row(f.name, f.description)
        # The dark theme pads cells by more than ResizeToContents allows for.
        fm = self.table.fontMetrics()
        for col, sample in (
            (COL_NAME, max((f.name for f in KNOWN_FILES), key=len)),
            (COL_STATUS, "Not on this unit"),
            (COL_SIZE, "16,777,216"),  # up to the download size limit
            (COL_SHA, "0" * 16 + "…"),
        ):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, fm.horizontalAdvance(sample) + 36)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table, stretch=3)

        row = QHBoxLayout()
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("Other file name (letters, digits and _ . ( ) - only)")
        self.edit_name.setValidator(
            QRegularExpressionValidator(QRegularExpression(r"[A-Za-z0-9_.()\-]+"), self)
        )
        self.edit_name.textChanged.connect(self._update_buttons)
        self.edit_name.returnPressed.connect(self._add_manual_name)
        self.btn_add = QPushButton("Add to List")
        self.btn_add.clicked.connect(self._add_manual_name)
        row.addWidget(self.edit_name)
        row.addWidget(self.btn_add)
        layout.addLayout(row)

        row = QHBoxLayout()
        self.edit_folder = QLineEdit(folder)
        self.edit_folder.setReadOnly(True)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.clicked.connect(self._browse)
        row.addWidget(QLabel("Save to:"))
        row.addWidget(self.edit_folder)
        row.addWidget(self.btn_browse)
        layout.addLayout(row)

        row = QHBoxLayout()
        self.btn_check = QPushButton("Check All")
        self.btn_check.setToolTip("See which files this unit has, without downloading them")
        self.btn_check.clicked.connect(lambda: self._start(self._all_names(), None))
        self.btn_selected = QPushButton("Download Selected")
        self.btn_selected.clicked.connect(lambda: self._start(self._selected_names(), self.folder))
        self.btn_all = QPushButton("Download All")
        self.btn_all.clicked.connect(lambda: self._start(self._all_names(), self.folder))
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._cancel)
        for b in (self.btn_check, self.btn_selected, self.btn_all, self.btn_cancel):
            row.addWidget(b)
        layout.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setFormat("")
        layout.addWidget(self.progress)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        layout.addWidget(self.log, stretch=1)

        row = QHBoxLayout()
        self.btn_use = QPushButton("Use as Calibration")
        self.btn_use.setToolTip(
            "Load the calibration from CameraFiles.zip in the folder above and use it "
            "at every start. The lens correction crops about a quarter of the view."
        )
        self.btn_use.clicked.connect(self._use_as_calibration)
        self.btn_forget = QPushButton("Forget Calibration")
        self.btn_forget.setToolTip("Stop loading the remembered files, from the next start on")
        self.btn_forget.clicked.connect(self.calibration_forgotten)
        row.addWidget(self.btn_use)
        row.addWidget(self.btn_forget)
        row.addStretch()
        layout.addLayout(row)

        # Enter in the name field must not trigger a download.
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self._update_buttons()

    @property
    def folder(self) -> str:
        return self.edit_folder.text()

    @property
    def busy(self) -> bool:
        return self.worker is not None

    def append_log(self, text: str) -> None:
        self.log.appendPlainText(text)

    # ----------------------------------------------------------------- table --

    def _add_row(self, name: str, description: str) -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, text in enumerate((name, description, "", "", "")):
            self.table.setItem(row, col, QTableWidgetItem(text))
        return row

    def _all_names(self) -> List[str]:
        return [self.table.item(r, COL_NAME).text() for r in range(self.table.rowCount())]

    def _selected_names(self) -> List[str]:
        rows = sorted(i.row() for i in self.table.selectionModel().selectedRows())
        return [self.table.item(r, COL_NAME).text() for r in rows]

    def _set_cell(self, name: str, col: int, text: str) -> None:
        self.table.item(self._all_names().index(name), col).setText(text)

    def _add_manual_name(self) -> None:
        name = self.edit_name.text()
        if not is_valid_sled_filename(name):
            return
        names = self._all_names()
        row = names.index(name) if name in names else self._add_row(name, "Added manually")
        self.table.selectRow(row)
        self.edit_name.clear()

    def _update_buttons(self) -> None:
        idle = not self.busy
        for w in (self.btn_check, self.btn_all, self.btn_browse, self.btn_use, self.btn_forget):
            w.setEnabled(idle)
        self.btn_selected.setEnabled(idle and bool(self._selected_names()))
        self.btn_add.setEnabled(idle and is_valid_sled_filename(self.edit_name.text()))
        self.btn_cancel.setEnabled(not idle)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save camera files to", self.folder)
        if folder:
            self.edit_folder.setText(os.path.normpath(folder))

    # ------------------------------------------------------------- transfers --

    def _start(self, names: List[str], folder: Optional[str]) -> None:
        if self.busy or not names:
            return
        self.worker = FileTransferThread(self.streamer, names, folder, self)
        self.worker.file_status.connect(lambda name, text: self._set_cell(name, COL_STATUS, text))
        self.worker.progressed.connect(self._on_progress)
        self.worker.file_saved.connect(self._on_saved)
        self.worker.logged.connect(self.append_log)
        self.worker.finished.connect(self._on_finished)
        self.progress.setRange(0, 0)  # the sled reports no sizes, so no percentage
        self._update_buttons()
        self.worker.start()

    def _on_progress(self, name: str, received: int) -> None:
        self._set_cell(name, COL_SIZE, f"{received:,}")

    def _on_saved(self, name: str, size: int, sha256: str) -> None:
        self._set_cell(name, COL_STATUS, "Downloaded")
        self._set_cell(name, COL_SIZE, f"{size:,}")
        self._set_cell(name, COL_SHA, sha256[:16] + "…")
        self.table.item(self._all_names().index(name), COL_SHA).setToolTip(sha256)

    def _on_finished(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self.progress.setRange(0, 1)
        self._update_buttons()

    def _cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancel.set()
            self.btn_cancel.setEnabled(False)

    def shutdown(self) -> None:
        """Cancel a running transfer and wait for it (it closes its file on the sled)."""
        worker = self.worker
        if worker is not None:
            worker.cancel.set()
            worker.wait(10000)

    # ----------------------------------------------------------- calibration --

    def _use_as_calibration(self) -> None:
        try:
            files = prepare_calibration(self.folder)
        except (ValueError, OSError) as e:
            self.append_log(f"Cannot use these files: {e}")
            return
        for text in files.notes:
            self.append_log(text)
        self.calibration_ready.emit(files)
