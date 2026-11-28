import psutil
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QProgressBar
import cv2
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel,
    QPushButton, QHBoxLayout, QVBoxLayout
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt

class CameraGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Sign Machine - Camera")
        self.resize(800, 480)
        self.pending_key = -1

        self.setStyleSheet("""
            QWidget {
                background: #F1F5F9;
                font-family: DejaVu Sans;
                color: #17251F;
            }
            QPushButton {
                background: #166534;
                color: white;
                border: none;
                border-radius: 6px;
                font-size: 17px;
                font-weight: bold;
                min-height: 40px;
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(6)

        header = QLabel("SIGN MACHINE 3.1")
        header.setFixedHeight(36)
        header.setStyleSheet("""
            background: #123D30;
            color: white;
            font-size: 22px;
            font-weight: bold;
            padding-left: 12px;
        """)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(6)

        self.camera = QLabel()
        self.camera.setMinimumSize(1, 1)
        self.camera.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.camera.setStyleSheet(
            "background: #101713;"
        )
        body.addWidget(self.camera, 7)

        panel = QWidget()
        panel.setFixedWidth(228)
        panel.setStyleSheet(
            "background: white; border-radius: 6px;"
        )

        stats = QVBoxLayout(panel)
        stats.setContentsMargins(12, 8, 12, 8)
        stats.setSpacing(2)

        title = QLabel("PERFORMANCE")
        title.setStyleSheet(
            "font-size: 17px; font-weight: bold;"
        )
        stats.addWidget(title)

        self.values = {}

        for key, name, color in [
            ("pipeline", "Pipeline latency", "#15803D"),
            ("frame", "Frame latency", "#1D4ED8"),
            ("fps", "Frame rate", "#17251F")
        ]:
            label = QLabel(name)
            label.setStyleSheet(
                "font-size: 14px; color: #475569;"
                "font-weight: bold;"
            )
            stats.addWidget(label)

            value = QLabel("--")
            value.setStyleSheet(
                f"font-size: 28px;"
                f"font-weight: bold; color: {color};"
            )
            self.values[key] = value
            stats.addWidget(value)

        for key, name in [
            ("read", "Camera"),
            ("mp", "MediaPipe"),
            ("extract", "Extract"),
            ("predict", "RF"),
            ("append", "Append")
        ]:
            value = QLabel(name + ": --")
            value.setStyleSheet(
                "font-size: 14px; font-weight: bold;"
            )
            self.values[key] = value
            stats.addWidget(value)

        # SYSTEM MONITOR
        system_title = QLabel("SYSTEM STATUS")
        system_title.setStyleSheet(
            "font-size: 14px; font-weight: bold;"
        )
        stats.addWidget(system_title)

        self.cpu_label = QLabel("CPU: --")
        self.cpu_label.setStyleSheet(
            "font-size: 14px; font-weight: bold;"
        )
        stats.addWidget(self.cpu_label)

        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        self.cpu_bar.setTextVisible(False)
        self.cpu_bar.setFixedHeight(6)
        self.cpu_bar.setStyleSheet(
            "QProgressBar {background:#E5E7EB; border:none;}"
            "QProgressBar::chunk {background:#16A34A;}"
        )
        stats.addWidget(self.cpu_bar)

        self.ram_label = QLabel("RAM: --")
        self.ram_label.setStyleSheet(
            "font-size: 14px; font-weight: bold;"
        )
        stats.addWidget(self.ram_label)

        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        self.ram_bar.setTextVisible(False)
        self.ram_bar.setFixedHeight(6)
        self.ram_bar.setStyleSheet(
            "QProgressBar {background:#E5E7EB; border:none;}"
            "QProgressBar::chunk {background:#2563EB;}"
        )
        stats.addWidget(self.ram_bar)

        self.wifi_label = QLabel("Wi-Fi: Checking")
        self.wifi_label.setStyleSheet(
            "font-size: 12px; font-weight: bold;"
        )
        stats.addWidget(self.wifi_label)

        self.system_timer = QTimer(self)
        self.system_timer.timeout.connect(
            self.update_system_status
        )
        psutil.cpu_percent(interval=None)
        self.system_timer.start(1000)

        stats.addStretch()
        body.addWidget(panel)
        self.panel = panel
        root.addLayout(body, 1)

        footer = QHBoxLayout()

        self.gesture = QLabel("GESTURE: Waiting")
        self.gesture.setStyleSheet("""
            background: white;
            color: #166534;
            font-size: 19px;
            font-weight: bold;
            padding: 6px;
        """)
        footer.addWidget(self.gesture, 1)

        delete = QPushButton("DELETE")
        delete.setFixedWidth(108)
        delete.clicked.connect(
            lambda: self.set_key("p")
        )
        footer.addWidget(delete)

        exit_btn = QPushButton("EXIT")
        exit_btn.setFixedWidth(108)
        exit_btn.setStyleSheet(
            "background: #B91C1C; color: white;"
        )
        exit_btn.clicked.connect(
            lambda: self.set_key("q")
        )
        footer.addWidget(exit_btn)

        root.addLayout(footer)

    def set_key(self, key):
        self.pending_key = ord(key)

    def keyPressEvent(self, event):
        key = event.text().lower()
        if key in ("p", "q", "b"):
            self.set_key(key)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.set_key("q")
        event.ignore()

    def take_key(self):
        key = self.pending_key
        self.pending_key = -1
        return key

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

        self.camera.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.camera.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

        self.gesture.setText(
            "GESTURE: " + str(gesture)
        )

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
            f"RF: {predict_ms:.2f} ms"
        )
        self.values["append"].setText(
            f"Append: {append_ms:.0f} ms"
            if append_ms is not None
            else "Append: Waiting"
        )
        self.panel.setVisible(visible)

    def update_system_status(self):
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory()

        self.cpu_label.setText(
            f"CPU: {cpu:.0f}%"
        )
        self.cpu_bar.setValue(int(cpu))

        self.ram_label.setText(
            f"RAM: {ram.percent:.0f}%"
        )
        self.ram_bar.setValue(int(ram.percent))

        try:
            from pathlib import Path
            state = Path(
                "/sys/class/net/wlan0/operstate"
            ).read_text().strip()

            connected = state == "up"
        except OSError:
            connected = False

        self.wifi_label.setText(
            "Wi-Fi: Connected"
            if connected
            else "Wi-Fi: Disconnected"
        )

        self.wifi_label.setStyleSheet(
            "font-size: 12px; font-weight: bold;"
            + ("color:#15803D;" if connected
               else "color:#DC2626;")
        )
