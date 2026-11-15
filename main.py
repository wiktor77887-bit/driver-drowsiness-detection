"""Real-time driver drowsiness detection.

Examples:
    python main.py                          # webcam 0
    python main.py --source video.mp4       # one video file
    python main.py --source data/YawDD/Dash # every video in a folder
    python main.py --source video.mp4 --headless --log ear.csv   # benchmark, no window

Keys (window mode): q - quit, n - next video.
"""

import argparse
import csv
import os
import sys
import time

import cv2
import mediapipe as mp

from drowsiness import LEFT_EYE, RIGHT_EYE, DrowsinessMonitor, mean_ear
from drowsiness.landmarks import create_landmarker

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="camera index, video file or folder of videos (default: 0)")
    p.add_argument("--threshold", type=float, default=0.22, help="EAR below this means closed eyes (default: 0.22)")
    p.add_argument("--closed-seconds", type=float, default=0.5,
                   help="alarm after the eyes stay closed this long (default: 0.5)")
    p.add_argument("--calibrate", type=float, default=0.0, metavar="SECONDS",
                   help="set the threshold per driver from the first SECONDS of video (e.g. 5)")
    p.add_argument("--calibration-ratio", type=float, default=0.75,
                   help="threshold = ratio x driver's median open-eye EAR (default: 0.75)")
    p.add_argument("--headless", action="store_true", help="no window; process as fast as possible")
    p.add_argument("--record", metavar="OUT.mp4", help="save the annotated video")
    p.add_argument("--log", metavar="OUT.csv", help="save per-frame EAR and alarm state")
    return p.parse_args()


def list_sources(source):
    if source.isdigit():
        return [int(source)]
    if os.path.isdir(source):
        files = []
        for root, _, names in os.walk(source):
            files += [os.path.join(root, n) for n in names if n.lower().endswith(VIDEO_EXTENSIONS)]
        return sorted(files)
    if os.path.isfile(source):
        return [source]
    sys.exit(f"Source not found: {source}")


def draw_overlay(frame, landmarks, ear, state, closed_seconds, fps, name):
    if landmarks is not None:
        for i in LEFT_EYE + RIGHT_EYE:
            cv2.circle(frame, (int(landmarks[i][0]), int(landmarks[i][1])), 2, (0, 255, 0), -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, name, (10, 25), font, 0.6, (255, 255, 255), 2)
    ear_text = f"EAR: {ear:.2f}" if ear is not None else "EAR: no face"
    cv2.putText(frame, ear_text, (10, 50), font, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 75), font, 0.6, (255, 255, 255), 2)
    if state.calibrating:
        cv2.putText(frame, "Calibrating - look ahead, eyes open", (10, frame.shape[0] - 20), font, 0.6, (0, 200, 255), 2)
        return

    # Bar that fills up while the eyes stay closed.
    fill = min(state.closed_for / max(closed_seconds, 1e-6), 1.0)
    cv2.rectangle(frame, (10, 90), (210, 105), (255, 255, 255), 1)
    cv2.rectangle(frame, (10, 90), (10 + int(200 * fill), 105), (0, 0, 255), -1)

    if state.alarm:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        cv2.putText(frame, "WAKE UP!", (w // 2 - 120, h // 2), font, 1.6, (0, 0, 255), 4)


def run(source, args, writers):
    is_camera = isinstance(source, int)
    name = f"camera {source}" if is_camera else os.path.basename(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open {name}")
        return "CONTINUE", None

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # A fresh landmarker per video, so face tracking does not carry over between clips.
    landmarker = create_landmarker()
    monitor = DrowsinessMonitor(args.threshold, args.closed_seconds, args.calibrate, args.calibration_ratio)
    frame_idx, faces, proc_time = 0, 0, 0.0
    fps, t_prev = 0.0, time.perf_counter()
    start = time.monotonic()
    status = "CONTINUE"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Camera: wall-clock time. File: time inside the video, so results
        # do not depend on how fast this computer processes frames.
        timestamp = time.monotonic() - start if is_camera else frame_idx / video_fps

        t0 = time.perf_counter()
        landmarks = landmarker.detect(frame, timestamp)
        ear = mean_ear(landmarks) if landmarks is not None else None
        state = monitor.update(ear, timestamp)
        proc_time += time.perf_counter() - t0
        faces += landmarks is not None

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if frame_idx else 0.0
        t_prev = now

        if writers.get("csv"):
            writers["csv"].writerow([name, frame_idx, f"{timestamp:.3f}",
                                     "" if ear is None else f"{ear:.4f}", int(state.alarm)])

        if not args.headless or args.record:
            draw_overlay(frame, landmarks, ear, state, args.closed_seconds, fps, name)
        if args.record:
            if writers.get("video") is None:
                h, w = frame.shape[:2]
                writers["video"] = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
            writers["video"].write(frame)

        if not args.headless:
            cv2.imshow("Driver Drowsiness Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                status = "QUIT"
                break
            if key == ord("n"):
                break
        frame_idx += 1

    cap.release()
    landmarker.close()
    summary = {
        "source": name,
        "frames": frame_idx,
        "face_found_pct": 100.0 * faces / max(frame_idx, 1),
        "blinks": monitor.blinks,
        "alarms": monitor.alarm_events,
        "ms_per_frame": 1000.0 * proc_time / max(frame_idx, 1),
        "threshold": monitor.ear_threshold,
    }
    return status, summary


def main():
    args = parse_args()

    writers = {}
    log_file = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        writers["csv"] = csv.writer(log_file)
        writers["csv"].writerow(["source", "frame", "time_s", "ear", "alarm"])

    summaries = []
    print("Landmark backend:", "legacy Face Mesh" if hasattr(mp, "solutions") else "MediaPipe Tasks FaceLandmarker")
    for source in list_sources(args.source):
        status, summary = run(source, args, writers)
        if summary:
            summaries.append(summary)
        if status == "QUIT":
            break

    if writers.get("video"):
        writers["video"].release()
    if log_file:
        log_file.close()
    cv2.destroyAllWindows()

    if summaries:
        print(f"\n{'source':<28}{'frames':>8}{'face %':>8}{'threshold':>11}{'blinks':>8}{'alarms':>8}{'ms/frame':>10}")
        for s in summaries:
            print(f"{s['source']:<28}{s['frames']:>8}{s['face_found_pct']:>8.1f}{s['threshold']:>11.3f}"
                  f"{s['blinks']:>8}{s['alarms']:>8}{s['ms_per_frame']:>10.1f}")


if __name__ == "__main__":
    main()
