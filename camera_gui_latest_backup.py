import cv2
import psutil

from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt, QTimer


class CameraGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Sign Machine - Camera")
        self.setFixedSize(800, 480)
        self.pending_key = -1

        self.setStyleSheet("""
            QWidget {
                background: #F1F5F9;
                font-family: DejaVu Sans;
                color: #17251F;
            }
        """)

        # CAMERA
        self.camera = QLabel(self)
        self.camera.setGeometry(5, 5, 530, 380)
        self.camera.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.camera.setStyleSheet(
            "background:#172321; border-radius:5px;"
        )

        # WHITE PERFORMANCE PANEL
        self.panel = QWidget(self)
        self.panel.setGeometry(541, 5, 254, 410)
        self.panel.setStyleSheet(
            "background:white; border-radius:6px;"
        )

        def label(text, x, y, w, h,
                  size=15, color="#17251F",
                  bold=False, parent=None):

            obj = QLabel(
                text, parent if parent is not None else self
            )
            obj.setGeometry(x, y, w, h)
            obj.setStyleSheet(
                f"background:transparent;"
                f"font-size:{size}px;"
                f"color:{color};"
                f"font-weight:{'bold' if bold else 'normal'};"
            )
            return obj

        label(
            "AI PERFORMANCE", 12, 7, 230, 28,
            19, bold=True, parent=self.panel
        )

        self.values = {}

        label(
            "Pipeline latency", 12, 40, 230, 23,
            15, "#64748B", True, self.panel
        )

        self.values["pipeline"] = label(
            "-- ms", 12, 64, 230, 48,
            38, "#15803D", True, self.panel
        )

        label(
            "Frame latency", 12, 116, 230, 23,
            15, "#64748B", True, self.panel
        )

        self.values["frame"] = label(
            "-- ms", 12, 140, 230, 45,
            36, "#1D4ED8", True, self.panel
        )

        self.values["fps"] = label(
            "-- FPS", 12, 185, 230, 45,
            34, "#17251F", True, self.panel
        )

        for i, (key, name) in enumerate([
            ("read", "Camera"),
            ("mp", "MediaPipe"),
            ("extract", "Extract"),
            ("predict", "Predict"),
            ("append", "Append")
        ]):
            self.values[key] = label(
                name + ": --",
                12, 239 + i * 30,
                230, 28, 16,
                bold=True, parent=self.panel
            )

        # CPU AND RAM
        self.cpu_label = QLabel("CPU: --", self)
        self.cpu_label.setGeometry(5, 390, 260, 25)
        self.cpu_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.cpu_label.setStyleSheet("""
            background:#DCFCE7;
            color:#166534;
            font-size:16px;
            font-weight:bold;
        """)

        self.ram_label = QLabel("RAM: --", self)
        self.ram_label.setGeometry(270, 390, 265, 25)
        self.ram_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.ram_label.setStyleSheet("""
            background:#DBEAFE;
            color:#1D4ED8;
            font-size:16px;
            font-weight:bold;
        """)

        # GESTURE - FIXED POSITION
        gesture_box = QWidget(self)
        gesture_box.setGeometry(5, 421, 485, 54)
        gesture_box.setStyleSheet(
            "background:white; border-radius:5px;"
        )

        label(
            "DETECTED GESTURE", 12, 2, 460, 19,
            13, "#64748B", True, gesture_box
        )

        self.gesture = label(
            "Waiting", 12, 21, 460, 31,
            24, "#166534", True, gesture_box
        )

        # DELETE BUTTON
        delete = QPushButton("DELETE", self)
        delete.setGeometry(496, 421, 174, 54)
        delete.setStyleSheet("""
            background:#166534;
            color:white;
            border:none;
            border-radius:6px;
            font-size:21px;
            font-weight:bold;
        """)
        delete.clicked.connect(
            lambda: self.set_key("p")
        )

        # EXIT BUTTON
        exit_btn = QPushButton("EXIT", self)
        exit_btn.setGeometry(676, 421, 119, 54)
        exit_btn.setStyleSheet("""
            background:#B91C1C;
            color:white;
            border:none;
            border-radius:6px;
            font-size:21px;
            font-weight:bold;
        """)
        exit_btn.clicked.connect(
            lambda: self.set_key("q")
        )

        psutil.cpu_percent(interval=None)
        self.system_timer = QTimer(self)
        self.system_timer.timeout.connect(
            self.update_system_status
        )
        self.system_timer.start(1000)

    def update_system_status(self):
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory().percent
        self.cpu_label.setText(f"CPU: {cpu:.0f}%")
        self.ram_label.setText(f"RAM: {ram:.0f}%")

    def set_key(self, key):
        self.pending_key = ord(key)

    def take_key(self):
        key = self.pending_key
        self.pending_key = -1
        return key

    def keyPressEvent(self, event):
        key = event.text().lower()
        if key in ("p", "q", "b"):
            self.set_key(key)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.set_key("q")
        event.ignore()

    def update_view(self, frame, gesture,
                    pipeline, processing, fps,
                    read_ms, mp_ms, extract_ms,
                    predict_ms, append_ms, visible):

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        h, w = rgb.shape[:2]

        image = QImage(
            rgb.data, w, h, rgb.strides[0],
            QImage.Format.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(image)

        self.camera.setPixmap(
            pixmap.scaled(
                530, 380,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

        self.gesture.setText(str(gesture))

        self.values["pipeline"].setText(
            f"{pipeline:.1f} ms"
        )
        self.values["frame"].setText(
            f"{processing:.1f} ms"
        )
        self.values["fps"].setText(
            f"{fps:.1f} FPS"
        )
        self.values["read"].setText(
            f"Camera: {read_ms:.1f} ms"
        )
        self.values["mp"].setText(
            f"MediaPipe: {mp_ms:.1f} ms"
        )
        self.values["extract"].setText(
            f"Extract: {extract_ms:.2f} ms"
        )
        self.values["predict"].setText(
            f"Predict: {predict_ms:.2f} ms"
        )
        self.values["append"].setText(
            f"Append: {append_ms:.0f} ms"
            if append_ms is not None
            else "Append: Waiting"
        )

        self.panel.setVisible(visible)
