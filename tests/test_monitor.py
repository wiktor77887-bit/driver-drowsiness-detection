import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from drowsiness import DrowsinessMonitor, eye_aspect_ratio

FPS = 30.0


def feed(monitor, ears):
    states = []
    for i, ear in enumerate(ears):
        states.append(monitor.update(ear, i / FPS))
    return states


def test_ear_open_vs_closed():
    open_eye = [(0, 0), (1, -1), (2, -1), (3, 0), (2, 1), (1, 1)]
    closed_eye = [(0, 0), (1, -0.1), (2, -0.1), (3, 0), (2, 0.1), (1, 0.1)]
    assert eye_aspect_ratio(open_eye) > 0.6
    assert eye_aspect_ratio(closed_eye) < 0.1


def test_blink_does_not_trigger_alarm():
    m = DrowsinessMonitor(ear_threshold=0.22, closed_seconds=0.5)
    states = feed(m, [0.3] * 10 + [0.1] * 6 + [0.3] * 10)  # 0.2 s closure
    assert not any(s.alarm for s in states)
    assert m.blinks == 1 and m.alarm_events == 0


def test_long_closure_triggers_one_alarm():
    m = DrowsinessMonitor(ear_threshold=0.22, closed_seconds=0.5)
    states = feed(m, [0.3] * 10 + [0.1] * 45 + [0.3] * 10)  # 1.5 s closure
    assert any(s.alarm for s in states)
    assert m.alarm_events == 1 and m.blinks == 0
    assert not states[-1].alarm  # alarm clears when the eyes open


def test_limit_is_in_seconds_not_frames():
    slow = DrowsinessMonitor(closed_seconds=0.5)
    # 6 frames at 10 fps = 0.5 s closed -> alarm, even though it is only 6 frames
    states = [slow.update(0.1, i / 10.0) for i in range(6)]
    assert states[-1].alarm


def test_lost_face_resets_counter():
    m = DrowsinessMonitor(closed_seconds=0.5)
    states = feed(m, [0.1] * 10 + [None] + [0.1] * 10)
    assert not any(s.alarm for s in states)


def test_calibration_sets_threshold_from_driver_baseline():
    m = DrowsinessMonitor(ear_threshold=0.22, calibration_seconds=2.0, calibration_ratio=0.75)
    states = feed(m, [0.24] * 90)  # narrow-eyed driver, 3 s of open eyes
    assert states[0].calibrating and not states[-1].calibrating
    assert abs(m.ear_threshold - 0.18) < 1e-9
    # 0.20 would be "closed" with the fixed 0.22 threshold, but not for this driver
    later = [m.update(0.20, 3.0 + i / FPS) for i in range(30)]
    assert not any(s.alarm for s in later)
