"""Eye Aspect Ratio (EAR) computed from MediaPipe face landmarks."""

import math

# MediaPipe Face Mesh indices, ordered p1..p6 as in Soukupova & Cech (2016):
# p1/p4 are the eye corners, p2/p6 and p3/p5 are vertical pairs on the eyelids.
# "Right" and "left" are from the driver's point of view.
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(p):
    """EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|) for six (x, y) points."""
    horizontal = _dist(p[0], p[3])
    if horizontal == 0:
        return 0.0
    return (_dist(p[1], p[5]) + _dist(p[2], p[4])) / (2.0 * horizontal)


def mean_ear(landmarks):
    """Average EAR of both eyes from a full list of (x, y) face landmarks."""
    right = eye_aspect_ratio([landmarks[i] for i in RIGHT_EYE])
    left = eye_aspect_ratio([landmarks[i] for i in LEFT_EYE])
    return (right + left) / 2.0
