"""Face landmark detection with MediaPipe.

MediaPipe 0.10.30+ removed the old `mp.solutions.face_mesh` API, so this
module uses the current Tasks API (FaceLandmarker) when it is available and
falls back to the legacy API on older installs.
"""

import os
import urllib.request

import cv2
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task")


def _ensure_model(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading the face landmark model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class TasksLandmarker:
    """MediaPipe Tasks FaceLandmarker (current API)."""

    name = "mediapipe-tasks"

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_ensure_model(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, frame_bgr, timestamp):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps in milliseconds.
        ms = max(int(timestamp * 1000), self._last_ms + 1)
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)
        if not result.face_landmarks:
            return None
        return [(p.x * w, p.y * h) for p in result.face_landmarks[0]]

    def close(self):
        self._landmarker.close()


class LegacyFaceMesh:
    """mp.solutions.face_mesh (MediaPipe up to 0.10.21)."""

    name = "mediapipe-legacy-facemesh"

    def __init__(self):
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame_bgr, timestamp):
        h, w = frame_bgr.shape[:2]
        result = self._mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return None
        return [(p.x * w, p.y * h) for p in result.multi_face_landmarks[0].landmark]

    def close(self):
        self._mesh.close()


def create_landmarker():
    if hasattr(mp, "solutions"):
        return LegacyFaceMesh()
    return TasksLandmarker()
