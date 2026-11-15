"""Plot EAR over time from a CSV written by `main.py --log`.

Usage: python tools/plot_ear.py ear.csv --source "1-FemaleNoGlasses.mp4" -o docs/ear_plot.png
"""

import argparse
import csv

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("--source", help="which video from the log to plot (default: first)")
p.add_argument("--threshold", type=float, default=0.22, help="threshold used in the run (shown as a line)")
p.add_argument("--compare", type=float, help="optional second threshold to draw, e.g. the fixed 0.22")
p.add_argument("-o", "--output", default="ear_plot.png")
args = p.parse_args()

t, ear, alarm = [], [], []
with open(args.csv) as f:
    for row in csv.DictReader(f):
        if args.source is None:
            args.source = row["source"]
        if row["source"] != args.source or row["ear"] == "":
            continue
        t.append(float(row["time_s"]))
        ear.append(float(row["ear"]))
        alarm.append(row["alarm"] == "1")

fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
ax.plot(t, ear, lw=1, color="#2b6cb0", label="EAR (mean of both eyes)")
ax.axhline(args.threshold, color="#c53030", ls="--", lw=1, label=f"threshold {args.threshold}")
if args.compare is not None:
    ax.axhline(args.compare, color="#718096", ls=":", lw=1, label=f"fixed threshold {args.compare}")
ax.fill_between(t, 0, 1, where=alarm, transform=ax.get_xaxis_transform(),
                color="#c53030", alpha=0.15, label="alarm active")
ax.set_xlabel("time [s]")
ax.set_ylabel("EAR")
ax.set_title(args.source)
ax.set_ylim(0, max(ear) * 1.1 if ear else 0.5)
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(args.output)
print(f"Saved {args.output}")
