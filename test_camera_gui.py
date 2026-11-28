import sys
import cv2

from PyQt6.QtWidgets import (
    QApplication, QLabel, QWidget,
    QVBoxLayout, QPushButton
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt

app = QApplication(sys.argv)

window = QWidget()
window.setWindowTitle("Sign Machine - Camera")
window.resize(800, 480)

layout = QVBoxLayout(window)

label = QLabel("Waiting for camera...")
label.setAlignment(Qt.AlignmentFlag.AlignCenter)
label.setFixedSize(640, 360)
layout.addWidget(label)

status = QLabel("Starting...")
layout.addWidget(status)

button = QPushButton("EXIT")
button.clicked.connect(app.quit)
layout.addWidget(button)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

def update():
    ret, frame = cap.read()

    if not ret:
        status.setText("ERROR: No camera frame")
        return

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape

    image = QImage(
        rgb.data, w, h, rgb.strides[0],
        QImage.Format.Format_RGB888
    ).copy()

    pixmap = QPixmap.fromImage(image)
    label.setPixmap(
        pixmap.scaled(
            640, 360,
            Qt.AspectRatioMode.KeepAspectRatio
        )
    )

    status.setText(f"CAMERA OK - {w} x {h}")

timer = QTimer()
timer.timeout.connect(update)
timer.start(33)

app.aboutToQuit.connect(cap.release)
window.show()

sys.exit(app.exec())
