"""Shared helpers: camera, region-of-interest, preprocessing, prediction, word stabiliser, speech."""
import os
import sys
import json
import importlib.util
import subprocess
from collections import deque, Counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide noisy TensorFlow logs

import cv2
import numpy as np

import config


# ----------------------------------------------------------------- camera
def open_camera(index=None, width=640, height=480):
    """Open the webcam. Returns a cv2.VideoCapture or None if it fails."""
    index = config.CAMERA_INDEX if index is None else index
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        cap.release()
    return None


def read_frame(cap):
    """Read one frame, mirrored like a selfie view. Returns None on failure."""
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.flip(frame, 1)


# ----------------------------------------------------------------- ROI + preprocessing
def get_roi_box(frame_shape):
    """The square box (right side of the screen) where the hand must be shown."""
    h, w = frame_shape[:2]
    side = int(0.70 * h)
    x2 = w - int(0.04 * w)
    x1 = x2 - side
    y1 = int(0.15 * h)
    y2 = y1 + side
    return x1, y1, x2, y2


def crop_roi(frame):
    x1, y1, x2, y2 = get_roi_box(frame.shape)
    return frame[y1:y2, x1:x2]


def center_square(image):
    """Used for snapshot mode: central square crop of the picture."""
    h, w = image.shape[:2]
    side = int(0.80 * min(h, w))
    y1, x1 = (h - side) // 2, (w - side) // 2
    return image[y1:y1 + side, x1:x1 + side]


def preprocess(roi_bgr):
    """BGR crop -> blurred grayscale IMG_SIZE x IMG_SIZE (uint8). Same function for training and live use."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.resize(gray, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)


def draw_roi(frame, color=(0, 255, 0)):
    x1, y1, x2, y2 = get_roi_box(frame.shape)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    return frame


# ----------------------------------------------------------------- unicode-safe image I/O
def imwrite_png(path, image):
    """cv2.imwrite fails on non-English folder names on Windows; this works everywhere."""
    ok, buf = cv2.imencode(".png", image)
    if ok:
        buf.tofile(str(path))
    return ok


def imread_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


# ----------------------------------------------------------------- prediction
class SignPredictor:
    """Loads the trained Keras model and predicts a sign from a BGR hand crop."""

    def __init__(self):
        from tensorflow import keras  # imported here so data collection starts fast
        if not config.MODEL_PATH.exists() or not config.LABELS_PATH.exists():
            raise FileNotFoundError("Model not found. Run  python train_model.py  first.")
        self.model = keras.models.load_model(config.MODEL_PATH)
        with open(config.LABELS_PATH, encoding="utf-8") as f:
            self.labels = json.load(f)

    def predict(self, roi_bgr):
        img = preprocess(roi_bgr).astype("float32")[None, :, :, None]
        probs = self.model(img, training=False).numpy()[0]
        i = int(np.argmax(probs))
        return self.labels[i], float(probs[i]), probs


class WordStabiliser:
    """
    Turns noisy frame-by-frame predictions into clean words.
    A word is accepted only when the same sign wins >= 80% of the last `window` frames
    with enough confidence. The same word is not repeated until the hand changes
    (or leaves the box), so holding a sign adds it only once.
    """

    def __init__(self, window=12, min_conf=0.80):
        self.window = window
        self.min_conf = min_conf
        self.required = int(window * 0.8)
        self.buffer = deque(maxlen=window)
        self.locked = None
        self.current = None
        self.progress = 0.0

    def update(self, label, conf):
        self.buffer.append(label if conf >= self.min_conf else None)
        top, count = Counter(self.buffer).most_common(1)[0]
        self.progress = count / self.window if top is not None else 0.0
        self.current = top
        if len(self.buffer) < self.window or top is None or count < self.required:
            return None
        if top == self.locked:
            return None
        self.locked = top
        return None if top == "NOTHING" else top


# ----------------------------------------------------------------- speech (offline, desktop only)
def offline_speak(text):
    """Speak with pyttsx3 in a separate process (safe on Windows). Returns False if not installed."""
    if not text or importlib.util.find_spec("pyttsx3") is None:
        return False
    code = "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()"
    subprocess.Popen([sys.executable, "-c", code, text],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True
