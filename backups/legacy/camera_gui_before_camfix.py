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
        self.setFixedSize(800, 480)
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
        root.setContentsMargins(5, 5, 5, 5)
        root.setSpacing(6)

        header = QLabel("SIGN MACHINE 3.1")
        header.setFixedHeight(30)
        header.setStyleSheet("""
            background: #123D30;
            color: white;
            font-size: 22px;
            font-weight: bold;
            padding-left: 12px;
        """)
        header.hide()

        body = QHBoxLayout()
        body.setSpacing(6)

        self.camera = QLabel()
        self.camera.setMinimumSize(1, 1)
        from PyQt6.QtWidgets import QSizePolicy
        self.camera.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored
        )
        self.camera.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        self.camera.setStyleSheet(
            "background: #101713;"
        )
        body.addWidget(self.camera, 7)

        panel = QWidget()
        panel.setFixedWidth(244)
        panel.setStyleSheet(
            "background: white; border-radius: 6px;"
        )

        stats = QVBoxLayout(panel)
        stats.setContentsMargins(8, 4, 8, 4)
        stats.setSpacing(1)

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
                f"font-size: 32px;"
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
        

        self.ram_label = QLabel("RAM: --")
        self.ram_label.setStyleSheet(
            "font-size: 14px; font-weight: bold;"
        )
        

        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        self.ram_bar.setTextVisible(False)
        self.ram_bar.setFixedHeight(6)
        self.ram_bar.setStyleSheet(
            "QProgressBar {background:#E5E7EB; border:none;}"
            "QProgressBar::chunk {background:#2563EB;}"
        )
        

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
        self.gesture.setMinimumWidth(0)
        self.gesture.setFixedHeight(50)
        footer.addWidget(self.gesture, 1)

        delete = QPushButton("DELETE")
        delete.setFixedSize(160, 50)
        delete.clicked.connect(
            lambda: self.set_key("p")
        )
        footer.addWidget(delete)

        exit_btn = QPushButton("EXIT")
        exit_btn.setFixedSize(110, 50)
        exit_btn.setStyleSheet(
            "background: #B91C1C; color: white;"
        )
        exit_btn.clicked.connect(
            lambda: self.set_key("q")
        )
        footer.addWidget(exit_btn)

        from PyQt6.QtWidgets import QLayout
        footer_container = QWidget()
        footer_container.setFixedHeight(50)
        footer.setContentsMargins(0, 0, 0, 0)
        footer_container.setLayout(footer)
        root.addWidget(footer_container)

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
            f"CPU: {cpu:.0f}%  |  RAM: {ram.percent:.0f}%"
        )
        self.cpu_bar.setValue(int(cpu))

        self.ram_label.setText(
            f"RAM: {ram.percent:.0f}%"
        )
        self.ram_bar.setValue(int(ram.percent))

