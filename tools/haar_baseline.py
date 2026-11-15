"""First prototype: Haar cascades instead of facial landmarks.

Kept as a baseline for comparison. It treats "face found but no eyes found"
as closed eyes, which is unreliable: eyes are also missed with glasses,
side light or a turned head, so it gives far more false alarms than the
landmark-based EAR method in main.py.

Usage: python tools/haar_baseline.py [--source 0|video.mp4]
"""

import argparse

import cv2

p = argparse.ArgumentParser()
p.add_argument("--source", default="0")
p.add_argument("--closed-frames", type=int, default=15)
args = p.parse_args()

# The cascade files ship with OpenCV, so they do not need to be in the repo.
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
counter = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    eyes_found = False

    for x, y, w, h in faces[:1]:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        eyes = eye_cascade.detectMultiScale(gray[y:y + h, x:x + w], 1.1, 5)
        eyes_found = len(eyes) > 0
        for ex, ey, ew, eh in eyes:
            cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (0, 255, 0), 2)

    counter = counter + 1 if len(faces) and not eyes_found else 0
    if counter >= args.closed_frames:
        cv2.putText(frame, "WAKE UP!", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    cv2.putText(frame, f"Closed frames: {counter}/{args.closed_frames}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Haar cascade baseline", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
