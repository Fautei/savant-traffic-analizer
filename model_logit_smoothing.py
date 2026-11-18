"""Logit smoothing for the car model classifier.

The ``mm_model`` element runs as an nvinfer@attribute_model with a pass-through
converter (:class:`traffic_analizer.model_logits_converter.ModelLogitsConverter`), so each
detected car carries a raw 1026-class logit vector in the ``car_model_logits`` attribute.
This pyfunc keeps a rolling window of those logits per track id (like the age/gender
smoothing sample), averages them, and classifies from the averaged vector - so the
reported model is stable instead of flickering between similar classes frame-to-frame.

It writes two attributes on each car:
  * ``car_model``      - smoothed label (dropped if below threshold)
  * ``car_model_conf`` - softmax confidence of that label
"""

from typing import Optional, Tuple

import numpy as np

from savant.deepstream.meta.frame import NvDsFrameMeta
from savant.deepstream.pyfunc import NvDsPyFuncPlugin
from savant.gstreamer import Gst  # noqa: F401
from savant.meta.object import ObjectMeta

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


class LogitSmoother:
    """Rolling-window mean of per-track logit vectors.

    :param history_len: number of most recent frames kept per track id.
    """

    def __init__(self, history_len: int = 12):
        self.history_len = max(1, int(history_len))
        # key -> (deque of logits, last frame_num it was updated)
        self._hist: Dict[int, Tuple[Deque[np.ndarray], int]] = {}

    def add(self, key: int, logits: np.ndarray, frame_num: int) -> None:
        """Appends one frame's logits for ``key`` (typically a track id)."""
        entry = self._hist.get(key)
        if entry is None:
            hist = deque(maxlen=self.history_len)
        else:
            hist = entry[0]
        hist.append(np.asarray(logits, dtype=np.float32).reshape(-1))
        self._hist[key] = (hist, frame_num)

    def mean_logits(self, key: int) -> Optional[np.ndarray]:
        """Mean of the kept logits for ``key`` (or None if no history)."""
        entry = self._hist.get(key)
        if not entry or not entry[0]:
            return None
        return np.mean(np.asarray(entry[0]), axis=0)

    def clean(self, frame_num: int, max_age_frames: int = 240) -> None:
        """Drops tracks whose last update is older than ``max_age_frames``.

        Without this the dict grows unbounded as new track ids appear over a long run.
        """
        stale = [
            key
            for key, (_, last_frame) in self._hist.items()
            if frame_num - last_frame > max_age_frames
        ]
        for key in stale:
            del self._hist[key]

    def reset(self) -> None:
        self._hist.clear()


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    exp = np.exp(shifted)
    return exp / exp.sum()


def classify(
    mean_logits: np.ndarray, labels: List[str], threshold: float
) -> Optional[Tuple[str, float]]:
    """Argmax + softmax over averaged logits; None if confidence < ``threshold``."""
    probs = softmax(mean_logits)
    idx = int(probs.argmax())
    conf = float(probs[idx])
    if conf < threshold or not (0 <= idx < len(labels)):
        return None
    return labels[idx], conf



class ModelLogitSmoothing(NvDsPyFuncPlugin):
    """Smooths the model-head logits per track id and classifies from the mean.

    :key history_length: int, rolling window length (frames) per track id.
    :key threshold: float, min softmax confidence over averaged logits to emit a label.
    :key labels_path: str, path to the ';'-separated model-class label file.
    :key logits_attr: str, attribute holding the raw logits on each car.
    :key target_label: str, object label carrying the logits (the detected car).
    """

    def __init__(
        self,
        history_length: int = 12,
        threshold: float = 0.05,
        labels_path: str = '',
        logits_attr: str = 'car_model_logits',
        target_label: str = 'Car',
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.threshold = threshold
        self.logits_attr = logits_attr
        self.target_label = target_label
        with open(labels_path, encoding='utf-8') as fp:
            rows = [line for line in fp.read().splitlines() if line.strip()]
        # Savant label file convention: one row per output attribute, ';' separated.
        self.labels = rows[0].split(';') if len(rows) == 1 else rows
        self.smoother = LogitSmoother(history_len=history_length)

    def on_source_eos(self, source_id: str):
        # track ids are unique per source; reset so state never leaks between streams
        self.smoother.reset()

    @staticmethod
    def _read_logits(obj_meta: ObjectMeta) -> Optional[np.ndarray]:
        """Reads the raw logit vector stored on ``obj_meta`` by the converter."""
        attr = obj_meta.get_attr_meta('mm_model', 'car_model_logits')
        if attr is None or attr.value is None:
            return None
        return np.asarray(attr.value, dtype=np.float32).reshape(-1)

    def process_frame(self, buffer: Gst.Buffer, frame_meta: NvDsFrameMeta):
        """Updates the per-track logit window and re-classifies from the mean."""
        frame_num = frame_meta.frame_num

        for obj_meta in frame_meta.objects:
            if obj_meta.label != self.target_label or obj_meta.is_primary:
                continue

            logits = self._read_logits(obj_meta)
            track_id = obj_meta.track_id

            if track_id is not None and track_id >= 0:
                if logits is not None:
                    self.smoother.add(track_id, logits, frame_num)
                vector = self.smoother.mean_logits(track_id)
            else:
                # untracked car: classify from this single frame only
                vector = logits

            if vector is None:
                continue

            result = classify(vector, self.labels, self.threshold)
            if result is not None:
                label, conf = result
                obj_meta.add_attr_meta('mm_model', 'car_model', label, conf)
                obj_meta.add_attr_meta(
                    'mm_model', 'car_model_conf', round(conf, 4), conf
                )

        if (frame_num + 1) % 100 == 0:
            self.smoother.clean(frame_num)
