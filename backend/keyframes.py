"""Pick useful frames from the live stream: sharp, and from a new viewpoint."""
from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np


class KeyframeSelector:
    def __init__(self):
        self.sharpness = deque(maxlen=30)
        self.last_thumb: np.ndarray | None = None
        self.last_time = 0.0

    def consider(self, jpeg: bytes) -> dict:
        arr = np.frombuffer(jpeg, np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return {"accepted": False, "reason": "unreadable"}
        h, w = gray.shape
        small = cv2.resize(gray, (160, max(1, int(160 * h / w))), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
        self.sharpness.append(sharp)
        median = float(np.median(self.sharpness))
        if len(self.sharpness) >= 5 and sharp < 0.45 * median:
            return {"accepted": False, "reason": "blurry", "sharpness": sharp}

        thumb = cv2.resize(small, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb -= thumb.mean()  # ignore exposure changes
        now = time.monotonic()
        if self.last_thumb is not None:
            change = float(np.abs(thumb - self.last_thumb).mean())
            waited = now - self.last_time
            if change < 4.0 or (change < 7.0 and waited < 2.5):
                return {"accepted": False, "reason": "same view", "change": change, "sharpness": sharp}
        else:
            change = None
        self.last_thumb = thumb
        self.last_time = now
        return {"accepted": True, "reason": "new view", "change": change, "sharpness": sharp}

    def check_sharp(self, jpeg: bytes) -> dict:
        """Quick scan: the phone already picked this frame (new direction, held steady),
        so only reject it if it is much blurrier than the others."""
        arr = np.frombuffer(jpeg, np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return {"accepted": False, "reason": "unreadable"}
        h, w = gray.shape
        small = cv2.resize(gray, (200, max(1, int(200 * h / w))), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
        median = float(np.median(self.sharpness)) if self.sharpness else sharp
        if len(self.sharpness) >= 4 and sharp < 0.35 * median:
            return {"accepted": False, "reason": "blurry", "sharpness": sharp}
        self.sharpness.append(sharp)
        return {"accepted": True, "reason": "sweep", "sharpness": sharp}
