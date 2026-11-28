from PyQt6.QtWidgets import (
    QWidget, QLabel, QTextEdit,
    QVBoxLayout, QApplication
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QTextCursor


class MessageGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Sign Machine - Message")
        self.resize(800, 480)
        self.last_message = None

        self.setStyleSheet("""
            QWidget {
                background: #F1F5F9;
                font-family: DejaVu Sans;
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QLabel("SIGN MACHINE")
        header.setFixedHeight(54)
        header.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        header.setStyleSheet("""
            background: #123D30;
            color: white;
            font-size: 28px;
            font-weight: bold;
            border-radius: 6px;
        """)
        root.addWidget(header)

        title = QLabel("MESSAGE")
        title.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        title.setStyleSheet("""
            color: #64748B;
            font-size: 20px;
            font-weight: bold;
        """)
        root.addWidget(title)

        self.message = QTextEdit()
        self.message.setReadOnly(True)
        self.message.setFocusPolicy(
            Qt.FocusPolicy.NoFocus
        )
        self.message.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.message.setStyleSheet("""
            QTextEdit {
                background: white;
                color: #166534;
                border: 1px solid #D1D5DB;
                border-radius: 8px;
                padding: 16px;
                font-size: 48px;
                font-weight: bold;
            }
        """)
        root.addWidget(self.message, 1)

        footer = QLabel(
            "SIGN LANGUAGE RECOGNITION"
        )
        footer.setFixedHeight(28)
        footer.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        footer.setStyleSheet("""
            color: #64748B;
            font-size: 14px;
            font-weight: bold;
        """)
        root.addWidget(footer)

        self.update_message("")

    def update_message(self, message):
        message = str(message).strip()

        if message == self.last_message:
            return

        self.last_message = message
        self.message.setPlainText(
            message or "Waiting for gesture..."
        )

        self.message.moveCursor(
            QTextCursor.MoveOperation.End
        )
        self.message.ensureCursorVisible()

    def show_on_waveshare(self):
        self.winId()

        for screen in QApplication.screens():
            if screen.name() == "HDMI-A-1":
                self.windowHandle().setScreen(screen)
                self.move(screen.geometry().topLeft())
                break

        self.showFullScreen()
