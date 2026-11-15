# Real-Time Driver Drowsiness Detection

Detects microsleep from a camera pointed at the driver. It tracks facial landmarks with MediaPipe, measures how open the eyes are (Eye Aspect Ratio), and raises an alarm when the eyes stay closed longer than a normal blink.

The method is deliberately lightweight (no training, a few ms per frame on a CPU) so it could run on in-car hardware without a GPU.

![Live demo](docs/demo.gif)

## How it works

1. **Face landmarks.** MediaPipe returns 478 facial landmarks per frame. Six of them outline each eye.
2. **Eye Aspect Ratio (EAR).** For each eye, with p1/p4 the corners and p2–p6, p3–p5 points on the eyelids:

   `EAR = (|p2 − p6| + |p3 − p5|) / (2 · |p1 − p4|)`

   EAR is about 0.25–0.35 with open eyes and drops towards 0 when they close. Dividing by eye width makes it independent of the distance to the camera. The value used is the mean of both eyes.
3. **Alarm.** Eyes count as closed when EAR is below a threshold. The alarm fires when they stay closed for at least 0.5 s. The limit is in seconds, not frames, so it behaves the same at 30 fps on a laptop and at 10 fps on a slow board.
4. **Per-driver calibration (optional).** With `--calibrate 5`, the first 5 seconds set the threshold to 75% of the driver's own open-eye EAR instead of a fixed 0.22.

## Results on YawDD

I ran the detector on four videos from the [YawDD](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset) dataset (dashboard camera, 640×480, 30 fps, two drivers with glasses and two without). The drivers in these clips talk, sing and yawn; nobody actually falls asleep, so every alarm is either eyes closing during a yawn or a false alarm.

I tested two MediaPipe landmark models: the current FaceLandmarker (MediaPipe 1.2, the default on new installs) and the older Face Mesh (MediaPipe 0.10.21). Alarms per video:

| Video | Current model, fixed 0.22 | Current model, calibrated | Legacy model, fixed 0.22 | Legacy model, calibrated |
|---|---|---|---|---|
| 1-FemaleNoGlasses | 0 | 0 (threshold 0.221) | 1 | 1 (0.227) |
| 2-FemaleNoGlasses | 1 | 2 (0.265) | 1 | 2 (0.268) |
| 1-MaleGlasses | 2 | 2 (0.187) | 5 | 1 (0.167) |
| 2-MaleGlasses | 3 | 3 (0.210) | 6 | 2 (0.191) |
| **Total** | **6** | **7** | **13** | **6** |

- **A fixed threshold depends on the landmark model.** On the same videos, a fixed 0.22 gave 6 alarms with one model and 13 with the other. With the legacy model, one driver with glasses had an open-eye EAR of about 0.23, right at the threshold, so smiling or glancing down set off alarms.
- **Calibration keeps the result stable.** With the per-driver threshold, both models give a similar count (7 and 6). With the current model the calibrated thresholds land close to 0.22 anyway, so calibration does not reduce alarms there; it mainly protects against a model or driver whose open-eye EAR sits near the fixed value.
- **What the alarms are.** In 2-MaleGlasses the three alarms are a yawn, a glance to the side and squinting while talking. None of the drivers is asleep, so these show the main weakness of an EAR threshold: anything that narrows the eyes on the image for half a second looks like closed eyes.
- **Speed.** Landmarks + EAR take about 5.5 ms per frame on my PC (Windows, Python 3.13, CPU only) and about 8 ms with a live webcam, well within the 33 ms a 30 fps camera allows.

2-MaleGlasses with the current model. The blue line is EAR, the dotted line the fixed 0.22, the dashed line the threshold after calibration, and the red bands are alarms:

![EAR over time](docs/ear_plot.png)

### Limitations

- A turned head shortens the eye on the image and lowers EAR, which can look like closed eyes.
- If the face is lost (e.g. the head drops forward), the closed-eye timer resets, so a real microsleep with the head down can be missed.
- An ordinary webcam does not work at night; a car system needs an infrared camera.
- The test above counts alarms on four clips; it is not a measured accuracy. A proper evaluation needs videos with labelled sleep episodes.

## Running it

Requires Python 3.9+ and a webcam (or a video file). Tested on Windows with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                                # webcam
python main.py --calibrate 5                  # webcam, per-driver threshold
python main.py --source path/to/video.mp4     # one video
python main.py --source data/YawDD/Dash       # every video in a folder
```

Keys: `q` quits, `n` skips to the next video.

On MediaPipe 0.10.30 or newer, the first run downloads the face landmark model (about 4 MB) into `models/`. Older MediaPipe versions use the built-in Face Mesh instead.

### Reproducing the results

The dataset is not included in this repository; download YawDD from [IEEE DataPort](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset) and put the `Dash` videos in `data/YawDD/Dash`.

```bash
python main.py --source data/YawDD/Dash --headless
python main.py --source data/YawDD/Dash --headless --calibrate 5 --log ear_cal.csv
python tools/plot_ear.py ear_cal.csv --source 2-MaleGlasses.mp4 --threshold 0.210 --compare 0.22 -o docs/ear_plot.png
```

Other options: `--threshold`, `--closed-seconds`, `--record out.mp4` (save the annotated video). See `python main.py --help`.

Tests: `pip install pytest && pytest`

## Project structure

```
main.py                 entry point: camera / video / folder, overlay, logging
drowsiness/ear.py       EAR formula and eye landmark indices
drowsiness/monitor.py   blink / alarm logic, per-driver calibration
drowsiness/landmarks.py MediaPipe wrapper (Tasks API, legacy Face Mesh fallback)
tools/haar_baseline.py  first prototype with Haar cascades, kept for comparison
tools/plot_ear.py       EAR-over-time chart from a --log CSV
tests/                  unit tests for EAR and the alarm logic
docs/report_pl.pdf      project report (Polish)
```

## Why landmarks and not Haar cascades or a CNN

The first prototype (`tools/haar_baseline.py`) used OpenCV Haar cascades and treated "face found, no eyes found" as closed eyes. Eyes were often missed with glasses or side light, so it gave false alarms. A CNN that classifies eye crops as open/closed is more robust to lighting but needs labelled training data and more compute. Landmarks + EAR sit in between: a pretrained model, no training, and a few milliseconds per frame on a CPU.

## License

MIT