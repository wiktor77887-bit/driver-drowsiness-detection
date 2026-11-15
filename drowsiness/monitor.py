"""Turns a stream of EAR values into blink and drowsiness events."""

import statistics
from dataclasses import dataclass


@dataclass
class MonitorState:
    eyes_closed: bool
    closed_for: float  # seconds the eyes have been closed so far
    alarm: bool
    calibrating: bool
    threshold: float


class DrowsinessMonitor:
    """Raises an alarm when the eyes stay closed longer than `closed_seconds`.

    The limit is in seconds rather than frames, so the behaviour does not
    change with the camera frame rate (15 frames is 0.5 s at 30 fps but
    1.5 s at 10 fps on a slow board).

    With `calibration_seconds > 0` the threshold is set per driver: the
    monitor watches the first seconds of the stream, takes the median EAR as
    "eyes open" for this person and uses `calibration_ratio` of it as the
    threshold. A fixed 0.22 is too close to the open-eye EAR of people with
    narrow eyes or glasses and causes false alarms.
    """

    def __init__(self, ear_threshold=0.22, closed_seconds=0.5,
                 calibration_seconds=0.0, calibration_ratio=0.75):
        self.ear_threshold = ear_threshold
        self.closed_seconds = closed_seconds
        self.calibration_seconds = calibration_seconds
        self.calibration_ratio = calibration_ratio
        self._calibration_ears = []
        self._start = None
        self.calibrated = calibration_seconds <= 0
        self.closed_since = None
        self.alarm = False
        self.blinks = 0
        self.alarm_events = 0

    def _calibrate(self, ear, timestamp):
        if self._start is None:
            self._start = timestamp
        if ear is not None:
            self._calibration_ears.append(ear)
        if timestamp - self._start >= self.calibration_seconds and self._calibration_ears:
            baseline = statistics.median(self._calibration_ears)
            self.ear_threshold = self.calibration_ratio * baseline
            self.calibrated = True

    def update(self, ear, timestamp):
        """Feed one frame. `ear` is None when no face was found."""
        if not self.calibrated:
            self._calibrate(ear, timestamp)
            return MonitorState(False, 0.0, False, True, self.ear_threshold)

        closed = ear is not None and ear < self.ear_threshold

        if closed:
            if self.closed_since is None:
                self.closed_since = timestamp
            closed_for = timestamp - self.closed_since
            if closed_for >= self.closed_seconds and not self.alarm:
                self.alarm = True
                self.alarm_events += 1
        else:
            if self.closed_since is not None and not self.alarm:
                self.blinks += 1
            self.closed_since = None
            self.alarm = False
            closed_for = 0.0

        return MonitorState(closed, closed_for, self.alarm, False, self.ear_threshold)
