import os
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox, QCheckBox,
    QScrollArea,
)

from gesture_classifier import GestureClassifier


MAX_PHOTOS = 10


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Розпізнавання жестів")
        self.setMinimumSize(1400, 1000)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.classifier = GestureClassifier(
            landmarker_path=os.path.join(base_dir, "assets", "hand_landmarker.task"),
            model_path=os.path.join(base_dir, "assets", "gesture_mlp.tflite"),
        )

        # Стан режиму одного фото
        self.current_bgr_image = None
        self.current_landmarks = None

        # Стан режиму кількох фото
        self.current_batch = []
        self.current_batch_paths = []

        self._build_ui()

    # ============================================================
    # Побудова UI
    # ============================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        title = QLabel("Розпізнавання жестів")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 24px; font-weight: bold; margin-top: 16px;")
        layout.addWidget(title)

        subtitle = QLabel(
            "Підтримувані жести: Stop, Like, Peace.\n"
            "Можна розпізнати одне фото або послідовність до "
            f"{MAX_PHOTOS} фото (режим, що імітує роботу з відеопотоком)."
        )
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("font-size: 14px; color: #555; margin-bottom: 12px;")
        layout.addWidget(subtitle)

        # --- Попередній перегляд одного фото ---
        self.image_label = QLabel("Зображення не вибрано")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedSize(480, 360)
        self.image_label.setStyleSheet(
            "background-color: #f0f0f0; border: 1px solid #ccc; border-radius: 8px;"
        )
        holder = QHBoxLayout()
        holder.addStretch()
        holder.addWidget(self.image_label)
        holder.addStretch()
        layout.addLayout(holder)

        # --- Лента миниатюр для режиму N фото ---
        self.thumbs_scroll = QScrollArea()
        self.thumbs_scroll.setWidgetResizable(True)
        self.thumbs_scroll.setFixedHeight(150)
        self.thumbs_scroll.setVisible(False)
        self.thumbs_scroll.setStyleSheet(
            "QScrollArea { border: 1px solid #ddd; border-radius: 6px; background: #fafafa; }"
        )
        self.thumbs_container = QWidget()
        self.thumbs_layout = QHBoxLayout(self.thumbs_container)
        self.thumbs_layout.setAlignment(Qt.AlignLeft)
        self.thumbs_layout.setContentsMargins(6, 6, 6, 6)
        self.thumbs_scroll.setWidget(self.thumbs_container)
        layout.addWidget(self.thumbs_scroll)

        # --- Прапорець «Показати скелет» (тільки для режиму одного фото) ---
        self.skeleton_checkbox = QCheckBox("Показати скелет руки")
        self.skeleton_checkbox.setEnabled(False)
        self.skeleton_checkbox.stateChanged.connect(self._refresh_preview)
        layout.addWidget(self.skeleton_checkbox, alignment=Qt.AlignCenter)

        # --- Кнопки завантаження ---
        btn_load_one = QPushButton("Завантажити одне фото")
        btn_load_one.clicked.connect(self.load_single_image)
        layout.addWidget(btn_load_one)

        btn_load_many = QPushButton(f"Завантажити кілька фото (до {MAX_PHOTOS})")
        btn_load_many.clicked.connect(self.load_multiple_images)
        layout.addWidget(btn_load_many)

        # --- Кнопка розпізнавання ---
        self.btn_recognize = QPushButton("Розпізнати")
        self.btn_recognize.setEnabled(False)
        self.btn_recognize.clicked.connect(self.recognize)
        layout.addWidget(self.btn_recognize)

        btn_exit = QPushButton("Вихід")
        btn_exit.clicked.connect(self.close)
        layout.addWidget(btn_exit)

        # --- Результат ---
        self.result_label = QLabel("")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; margin-top: 12px;"
        )
        layout.addWidget(self.result_label)

        self.confidence_label = QLabel("")
        self.confidence_label.setAlignment(Qt.AlignCenter)
        self.confidence_label.setStyleSheet("font-size: 13px; color: #777;")
        layout.addWidget(self.confidence_label)

        # --- Розбивка по кадрах (режим N фото) ---
        self.breakdown_label = QLabel("")
        self.breakdown_label.setAlignment(Qt.AlignLeft)
        self.breakdown_label.setWordWrap(True)
        self.breakdown_label.setStyleSheet(
            "font-size: 12px; color: #333; background: #fafafa; "
            "border: 1px solid #ddd; border-radius: 6px; padding: 8px;"
        )
        self.breakdown_label.setVisible(False)
        layout.addWidget(self.breakdown_label)

        layout.addStretch()

    # ============================================================
    # Утиліти перетворення зображень
    # ============================================================
    @staticmethod
    def _to_pixmap(bgr_image: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def _show_qpixmap(self, bgr_image: np.ndarray):
        pixmap = self._to_pixmap(bgr_image).scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    # ============================================================
    # Режим одного фото
    # ============================================================
    def _set_image(self, bgr_image: np.ndarray):
        self.current_bgr_image = bgr_image
        self.current_landmarks = None
        self.btn_recognize.setEnabled(True)
        self.skeleton_checkbox.setEnabled(True)

        self.result_label.setText("")
        self.confidence_label.setText("")
        self.breakdown_label.setVisible(False)
        self._refresh_preview()

    def _refresh_preview(self):
        if self.current_bgr_image is None:
            return

        image = self.current_bgr_image
        if self.skeleton_checkbox.isChecked():
            if self.current_landmarks is None:
                self.current_landmarks = self.classifier.get_landmarks(
                    self.current_bgr_image
                )
            if self.current_landmarks is not None:
                image = self.classifier.draw_skeleton(
                    self.current_bgr_image, self.current_landmarks
                )

        self._show_qpixmap(image)

    def load_single_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Виберіть зображення", "",
            "Зображення (*.jpg *.jpeg *.png *.bmp)"
        )
        if not file_path:
            return
        image = cv2.imread(file_path)
        if image is None:
            QMessageBox.warning(self, "Помилка", "Не вдалося відкрити файл.")
            return

        self._clear_batch()
        self._set_image(image)

    # ============================================================
    # Режим кількох фото
    # ============================================================
    def _clear_single(self):
        self.current_bgr_image = None
        self.current_landmarks = None
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText("Зображення не вибрано")
        self.skeleton_checkbox.setChecked(False)
        self.skeleton_checkbox.setEnabled(False)

    def _clear_batch(self):
        self.current_batch = []
        self.current_batch_paths = []
        while self.thumbs_layout.count():
            item = self.thumbs_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.thumbs_scroll.setVisible(False)

    def load_multiple_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, f"Виберіть до {MAX_PHOTOS} зображень", "",
            "Зображення (*.jpg *.jpeg *.png *.bmp)"
        )
        if not paths:
            return
        if len(paths) > MAX_PHOTOS:
            QMessageBox.information(
                self, "Забагато файлів",
                f"Вибрано {len(paths)}, буде використано перші {MAX_PHOTOS}."
            )
            paths = paths[:MAX_PHOTOS]

        batch, good_paths = [], []
        for p in paths:
            img = cv2.imread(p)
            if img is not None:
                batch.append(img)
                good_paths.append(os.path.basename(p))

        if not batch:
            QMessageBox.warning(self, "Помилка", "Жоден файл не вдалося відкрити.")
            return

        self._clear_single()
        self.current_batch = batch
        self.current_batch_paths = good_paths
        self.btn_recognize.setEnabled(True)
        self.result_label.setText("")
        self.confidence_label.setText("")
        self.breakdown_label.setVisible(False)
        self._render_thumbnails()

    def _render_thumbnails(self):
        while self.thumbs_layout.count():
            item = self.thumbs_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for idx, (path, img) in enumerate(
            zip(self.current_batch_paths, self.current_batch)
        ):
            has_hand = self.classifier.get_landmarks(img) is not None

            container = QWidget()
            vbox = QVBoxLayout(container)
            vbox.setContentsMargins(2, 2, 2, 2)
            vbox.setSpacing(2)

            thumb = QLabel()
            thumb.setFixedSize(96, 96)
            thumb.setAlignment(Qt.AlignCenter)
            thumb.setStyleSheet("border: 1px solid #ccc; border-radius: 4px;")
            thumb.setPixmap(
                self._to_pixmap(img).scaled(
                    96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            vbox.addWidget(thumb)

            badge = QLabel("✔ рука" if has_hand else "✘ немає руки")
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(
                "font-size: 11px; padding: 2px; border-radius: 3px; "
                + (
                    "color: #0a6b0a; background: #e6f5e6;"
                    if has_hand
                    else "color: #8a1a1a; background: #fbe6e6;"
                )
            )
            vbox.addWidget(badge)

            caption = QLabel(f"{idx + 1}. {path[:14]}")
            caption.setAlignment(Qt.AlignCenter)
            caption.setStyleSheet("font-size: 10px; color: #777;")
            caption.setToolTip(path)
            vbox.addWidget(caption)

            self.thumbs_layout.addWidget(container)

        self.thumbs_layout.addStretch()
        self.thumbs_scroll.setVisible(True)

    # ============================================================
    # Розпізнавання
    # ============================================================
    def recognize(self):
        if self.current_batch:
            self._recognize_batch()
        elif self.current_bgr_image is not None:
            self._recognize_single()

    def _recognize_single(self):
        if self.current_bgr_image is None:
            return

        if self.current_landmarks is None:
            self.current_landmarks = self.classifier.get_landmarks(
                self.current_bgr_image
            )

        result = self.classifier.classify(self.current_bgr_image)
        self.result_label.setText(result["label"])
        if result["hand_found"]:
            self.confidence_label.setText(
                f"Впевненість: {result['confidence'] * 100:.1f}%"
            )
        else:
            self.confidence_label.setText("")
        self.breakdown_label.setVisible(False)

        if self.skeleton_checkbox.isChecked():
            self._refresh_preview()

    def _recognize_batch(self):
        result = self.classifier.classify_sequence(self.current_batch)

        self.result_label.setText(result["label"])
        if result["hand_found"]:
            votes = sum(result["vote_counts"].values())
            self.confidence_label.setText(
                f"Впевненість: {result['confidence'] * 100:.1f}% "
                f"(голосів: {votes})"
            )
        else:
            self.confidence_label.setText("")

        lines = []
        for idx, (path, frame) in enumerate(
            zip(self.current_batch_paths, result["per_frame"]), 1
        ):
            if not frame["hand_found"]:
                lines.append(f"{idx}. {path[:22]} — руку не знайдено")
            else:
                cls = self.classifier.CLASS_NAMES[frame["top_idx"]]
                lines.append(
                    f"{idx}. {path[:22]} — {cls} "
                    f"({frame['top_conf'] * 100:.0f}%)"
                )
        if result.get("reason"):
            lines.append(f"⚠ {result['reason']}")

        self.breakdown_label.setText("\n".join(lines))
        self.breakdown_label.setVisible(True)

    # ============================================================
    # Завершення
    # ============================================================
    def closeEvent(self, event):
        self.classifier.close()
        super().closeEvent(event)