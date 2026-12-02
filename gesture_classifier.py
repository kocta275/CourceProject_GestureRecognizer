import contextlib
import io
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import Counter

class GestureClassifier:
    CLASS_NAMES = ["stop", "like", "peace"]
    CLASS_LABELS = {
        "stop": "Stop (долоня)",
        "like": "Like (великий палець вгору)",
        "peace": "Peace (два пальці)",
    }
    UNKNOWN_LABEL = "Невідомий жест"
    NO_HAND_LABEL = "Руку не виявлено"

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    def __init__(self, landmarker_path: str, model_path: str):
        with contextlib.redirect_stderr(io.StringIO()):
            base_options = python.BaseOptions(model_asset_path=landmarker_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.3,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)

            import tensorflow as tf
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

            dummy_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
            dummy_rgb = cv2.cvtColor(dummy_bgr, cv2.COLOR_BGR2RGB)
            dummy_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_rgb)
            _ = self.landmarker.detect(dummy_mp)

            dummy_in = np.zeros((1, 63), dtype=np.float32)
            self.interpreter.set_tensor(self.input_details[0]['index'], dummy_in)
            self.interpreter.invoke()


    def get_landmarks(self, bgr_image: np.ndarray):
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        result = self.landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return None

        h, w = bgr_image.shape[:2]
        hand = result.hand_landmarks[0]
        return [(lm.x * w, lm.y * h, lm.z * w) for lm in hand]

    def draw_skeleton(self, bgr_image, landmarks):
        if landmarks is None:
            return bgr_image.copy()
        canvas = bgr_image.copy()
        for start_idx, end_idx in self.HAND_CONNECTIONS:
            x1, y1, _ = landmarks[start_idx]
            x2, y2, _ = landmarks[end_idx]
            cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)),
                     (0, 255, 0), 3, cv2.LINE_AA)
        for idx, (x, y, _) in enumerate(landmarks):
            color, radius = ((0, 0, 255), 6) if idx in (4, 8, 12, 16, 20, 0) else ((255, 0, 0), 4)
            cv2.circle(canvas, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
        return canvas


    @staticmethod
    def normalize_landmarks(landmarks_xyz: np.ndarray) -> np.ndarray:
        pts = landmarks_xyz.astype(np.float64).copy()
        wrist = pts[0]
        pts = pts - wrist
        scale = np.linalg.norm(pts[9])
        if scale < 1e-6:
            scale = 1.0
        pts = pts / scale
        return pts.flatten().astype(np.float32)


    def _crop_around_landmarks(self, bgr_image: np.ndarray, landmarks, padding=1.8):
        h, w = bgr_image.shape[:2]
        xs = [p[0] for p in landmarks]
        ys = [p[1] for p in landmarks]

        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        side = max(bw, bh) * padding

        x1 = max(0, int(cx - side / 2))
        y1 = max(0, int(cy - side / 2))
        x2 = min(w, int(cx + side / 2))
        y2 = min(h, int(cy + side / 2))

        if x2 <= x1 or y2 <= y1:
            return None
        return bgr_image[y1:y2, x1:x2]

    def classify_frame(self, bgr_image: np.ndarray) -> dict:
        rough = self.get_landmarks(bgr_image)
        if rough is None:
            return {"hand_found": False, "probs": None,
                    "top_idx": None, "top_conf": 0.0}

        cropped = self._crop_around_landmarks(bgr_image, rough, padding=1.8)
        if cropped is None:
            return {"hand_found": False, "probs": None,
                    "top_idx": None, "top_conf": 0.0}

        landmarks = self.get_landmarks(cropped)
        if landmarks is None:
            return {"hand_found": False, "probs": None,
                    "top_idx": None, "top_conf": 0.0}

        pts = np.array(landmarks, dtype=np.float64)
        features = self.normalize_landmarks(pts)

        input_array = features.reshape(1, 63)
        self.interpreter.set_tensor(self.input_details[0]['index'], input_array)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.output_details[0]['index'])[0]

        top_idx = int(np.argmax(probs))
        return {
            "hand_found": True,
            "probs": probs.copy(),
            "top_idx": top_idx,
            "top_conf": float(probs[top_idx]),
        }

    def classify(self, bgr_image: np.ndarray) -> dict:
        frame = self.classify_frame(bgr_image)
        if not frame["hand_found"]:
            return {"label": self.NO_HAND_LABEL,
                    "confidence": 0.0, "hand_found": False}
        if frame["top_conf"] < 0.5:
            return {"label": self.UNKNOWN_LABEL,
                    "confidence": frame["top_conf"], "hand_found": True}
        return {
            "label": self.CLASS_LABELS[self.CLASS_NAMES[frame["top_idx"]]],
            "confidence": frame["top_conf"],
            "hand_found": True,
        }

    def classify_sequence(
        self, images: list,
        conf_threshold: float = 0.5,
        min_hand_ratio: float = 0.5,
        consistency_threshold: float = 0.6,
    ) -> dict:
        per_frame = [self.classify_frame(img) for img in images]
        n = len(per_frame)
        if n == 0:
            return {"label": self.NO_HAND_LABEL, "confidence": 0.0,
                    "hand_found": False, "per_frame": [],
                    "vote_counts": Counter(),
                    "reason": "Не передано жодного зображення"}

        with_hand = [f for f in per_frame if f["hand_found"]]
        if len(with_hand) / n < min_hand_ratio:
            return {"label": self.NO_HAND_LABEL, "confidence": 0.0,
                    "hand_found": False, "per_frame": per_frame,
                    "vote_counts": Counter(),
                    "reason": f"Руку знайдено лише на {len(with_hand)} з {n} фото"}

        votes = Counter()
        conf_sums = {}
        for f in with_hand:
            if f["top_conf"] < conf_threshold:
                continue
            votes[f["top_idx"]] += 1
            conf_sums.setdefault(f["top_idx"], []).append(f["top_conf"])

        total_votes = sum(votes.values())
        if total_votes == 0:
            mean_conf = float(np.mean([f["top_conf"] for f in with_hand]))
            return {"label": self.UNKNOWN_LABEL, "confidence": mean_conf,
                    "hand_found": True, "per_frame": per_frame,
                    "vote_counts": votes,
                    "reason": f"Жоден кадр не подолав поріг {conf_threshold:.2f}"}

        winner, win_votes = max(
            votes.items(),
            key=lambda kv: (kv[1], float(np.mean(conf_sums[kv[0]]))),
        )
        winner_share = win_votes / total_votes
        winner_conf = float(np.mean(conf_sums[winner]))

        if winner_share < consistency_threshold:
            return {"label": self.UNKNOWN_LABEL, "confidence": winner_share,
                    "hand_found": True, "per_frame": per_frame,
                    "vote_counts": votes,
                    "reason": (f"Суперечливі кадри: «{self.CLASS_NAMES[winner]}» "
                               f"лише {winner_share * 100:.0f}% голосів")}

        return {
            "label": self.CLASS_LABELS[self.CLASS_NAMES[winner]],
            "confidence": winner_conf * winner_share,
            "hand_found": True,
            "per_frame": per_frame,
            "vote_counts": votes,
            "reason": None,
        }

    def close(self):
        self.landmarker.close()