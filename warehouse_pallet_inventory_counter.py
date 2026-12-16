#!/usr/bin/env python3
"""
Warehouse pallet inventory counter -- how stocked is each rack
zone, from one fixed camera, with LOW STOCK alerts.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Rack zones -- configurable rectangles (--zones
      "A:110,60,580,275;B:..." in the 1280x720 working frame;
      the defaults suit the demo warehouse racking: three
      shelf levels of one bay). Each zone has a nominal
      capacity in box-units (--capacities "A:12,B:12,C:10").
    * Occupancy -- per zone, Canny edge density (box outlines,
      labels, tape seams) + saturated-colour coverage
      (cardboard / packaging colour vs bare racking and shadow),
      each compared with that zone's own stocked baseline taken
      from the first 1.5 s:
          occupancy % = 100 * (0.4 * edge/baseline_edge
                               + 0.6 * sat/baseline_sat)
      capped at 115% so a person or clipboard crossing a zone
      cannot fake a huge over-stock reading.
    * Estimated visible box-units = occupancy% x capacity.
      States per zone, from the smoothed occupancy (EMA):
          STOCKED  >= 75%
          LOW      45% <= occupancy < 75%
          EMPTY    < 45%
      A state change needs 2 s of persistence; LOW or EMPTY
      held for 3 s raises one LOW STOCK alert (latched until
      the zone recovers to STOCKED). Live count board plus a
      timestamped event log, written next to the output video
      as <output>_events.log and <output>_summary.txt.

Honest limits -- read before trusting a number:
    * This measures VISIBLE occupancy change against a stocked
      baseline -- it is not a stock ledger. It cannot count
      individual boxes, see behind the front row, or tell one
      big box from four small ones. "Box-units" are an estimate
      scaled by the capacity you configure.
    * The baseline is learned from the first 1.5 s: start it
      with the racks stocked, or every reading is relative to
      whatever was there at start.
    * The camera must be FIXED and the zones placed on the
      racking. A worker standing in a zone adds edges and
      colour and can hold the reading up (or, in shadow, push
      it down) -- persistence and the 115% cap soften this,
      they do not remove it.
    * Lighting changes (doors opening, lights off) move both
      signals; recalibrate the baseline after big changes.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered racking: shelf B empties,
                shelf C partly empties, then both restock --
                fed through the SAME edge/colour occupancy and
                state logic, judged only from rendered pixels;
                it never reads the simulation's ground truth.
                Internal logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python warehouse_pallet_inventory_counter.py --source pick
    python warehouse_pallet_inventory_counter.py
    python warehouse_pallet_inventory_counter.py --source 0
    python warehouse_pallet_inventory_counter.py --source warehouse.mp4 --loop --out demo.mp4
    python warehouse_pallet_inventory_counter.py --simulate --duration 40 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W
CANVAS_H = VIDEO_H + STRIP_H

STATE_COLOURS = {"STOCKED": (60, 200, 60), "LOW": (0, 180, 255),
                 "EMPTY": (40, 40, 230)}
DEFAULT_ZONES = "A:110,60,580,275;B:110,295,580,505;C:110,525,580,705"
DEFAULT_CAPACITIES = "A:12,B:12,C:10"


def parse_zones(text):
    zones = {}
    for part in text.split(";"):
        name, coords = part.split(":")
        zones[name.strip()] = tuple(int(v) for v in coords.split(","))
    return zones


def parse_capacities(text):
    caps = {}
    for part in text.split(","):
        name, val = part.split(":")
        caps[name.strip()] = float(val)
    return caps


def zone_signals(frame, zones):
    """Per-zone (edge density %, saturated-colour coverage %)."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(grey, 60, 160)
    out = {}
    for name, (x0, y0, x1, y1) in zones.items():
        edge_pct = 100.0 * float((edges[y0:y1, x0:x1] > 0).mean())
        sat_pct = 100.0 * float((hsv[y0:y1, x0:x1, 1] > 60).mean())
        out[name] = (edge_pct, sat_pct)
    return out


class ZoneState:
    def __init__(self, capacity):
        self.capacity = capacity
        self.baseline_samples = []
        self.baseline = None
        self.ema = None
        self.state = None
        self.pending = None
        self.pending_since = 0.0
        self.low_since = None
        self.alert_latched = False
        self.alerts = 0
        self.min_ema = 999.0
        self.time_in_state = {s: 0.0 for s in STATE_COLOURS}

    def raw_state(self, occ):
        if occ >= 75:
            return "STOCKED"
        if occ >= 45:
            return "LOW"
        return "EMPTY"

    def update(self, name, signals, t, dt, events):
        if self.baseline is None:
            self.baseline_samples.append(signals)
            if t >= 1.5:
                arr = np.array(self.baseline_samples)
                self.baseline = (float(arr[:, 0].mean()),
                                 float(arr[:, 1].mean()))
                events.append((t, f"zone {name} baseline learned: "
                                  f"edge {self.baseline[0]:.2f}% "
                                  f"sat {self.baseline[1]:.1f}%"))
            occ = 100.0
        else:
            occ = 100.0 * (0.4 * signals[0] / max(self.baseline[0], 0.05)
                           + 0.6 * signals[1] / max(self.baseline[1], 1.0))
            occ = max(0.0, min(115.0, occ))
        self.ema = occ if self.ema is None else \
            0.9 * self.ema + 0.1 * occ
        if self.baseline is not None:
            self.min_ema = min(self.min_ema, self.ema)
        g = self.raw_state(self.ema)
        if self.state is None:
            self.state = g
            events.append((t, f"zone {name} initial state {g} "
                              f"(occupancy {self.ema:.0f}%)"))
        elif g != self.state:
            if self.pending != g:
                self.pending, self.pending_since = g, t
            elif t - self.pending_since >= 2.0:
                events.append((t, f"zone {name} {self.state} -> {g} "
                                  f"(occupancy {self.ema:.0f}%, "
                                  f"~{self.units():.0f}/"
                                  f"{self.capacity:.0f} box-units)"))
                self.state, self.pending = g, None
        else:
            self.pending = None
        # LOW STOCK alert: LOW/EMPTY held 3 s, latched till STOCKED
        if self.state in ("LOW", "EMPTY"):
            if self.low_since is None:
                self.low_since = t
            elif t - self.low_since >= 3.0 and not self.alert_latched:
                self.alert_latched = True
                self.alerts += 1
                events.append((t, f"LOW STOCK ALERT zone {name} "
                                  f"({self.state}, occupancy "
                                  f"{self.ema:.0f}%)"))
        else:
            self.low_since = None
            if self.alert_latched:
                self.alert_latched = False
                events.append((t, f"zone {name} restocked, "
                                  f"alert cleared"))
        self.time_in_state[self.state] += dt
        return occ

    def units(self):
        # occupancy can read over 100% (occlusion colour spikes);
        # estimated units never exceed the zone capacity
        return min(self.capacity,
                   (self.ema or 0.0) / 100.0 * self.capacity)


def render_sim(t):
    """Rendered racking; B empties, C partly empties, restock.
    Judged from pixels only. Zones match the defaults."""
    img = np.full((WORK_H, WORK_W, 3), (88, 92, 96), np.uint8)
    shelf_zones = [(110, 60, 580, 275), (110, 295, 580, 505),
                   (110, 525, 580, 705)]
    # fill fraction per shelf over time
    def ramp(t, t0, t1, a, b):
        if t <= t0:
            return a
        if t >= t1:
            return b
        return a + (b - a) * (t - t0) / (t1 - t0)
    fills = [1.0,
             ramp(t, 28, 36, ramp(t, 8, 20, 1.0, 0.05), 1.0),
             ramp(t, 30, 38, ramp(t, 12, 24, 1.0, 0.45), 1.0)]
    rng = np.random.default_rng(11)
    for (x0, y0, x1, y1), fill in zip(shelf_zones, fills):
        cv2.rectangle(img, (x0, y0), (x1, y1), (52, 54, 58), -1)
        cols, rows = 6, 2
        total = cols * rows
        shown = int(round(fill * total))
        idx = 0
        for r in range(rows):
            for c in range(cols):
                if idx < shown:
                    bx = x0 + 8 + c * ((x1 - x0 - 16) // cols)
                    by = y0 + 10 + r * ((y1 - y0 - 20) // rows)
                    bw = (x1 - x0 - 16) // cols - 8
                    bh = (y1 - y0 - 20) // rows - 10
                    shade = int(rng.integers(120, 175))
                    cv2.rectangle(img, (bx, by), (bx + bw, by + bh),
                                  (40, shade - 30, shade), -1)
                    cv2.rectangle(img, (bx, by), (bx + bw, by + bh),
                                  (30, 55, 80), 2)
                    cv2.line(img, (bx + bw // 2, by),
                             (bx + bw // 2, by + bh), (30, 55, 80), 2)
                    cv2.rectangle(img, (bx + 8, by + 10),
                                  (bx + 34, by + 30),
                                  (235, 235, 235), -1)
                idx += 1
        cv2.rectangle(img, (x0, y1 - 8), (x1, y1), (30, 120, 200), -1)
    for x in (95, 595):                              # uprights
        cv2.rectangle(img, (x, 40), (x + 16, 715), (180, 90, 30), -1)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (660, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return img


def draw_canvas(frame, zones, states, t, title):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for name, (x0, y0, x1, y1) in zones.items():
        st = states[name]
        col = STATE_COLOURS.get(st.state, (200, 200, 200))
        cv2.rectangle(small, (int(x0 * sx), int(y0 * sy)),
                      (int(x1 * sx), int(y1 * sy)), col, 2)
        label = (f"{name} {st.state or '...'} "
                 f"{(st.ema or 0):.0f}% ~{st.units():.0f}/"
                 f"{st.capacity:.0f}")
        cv2.rectangle(small, (int(x0 * sx), int(y0 * sy)),
                      (int(x0 * sx) + 250, int(y0 * sy) + 26),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (int(x0 * sx) + 6,
                                   int(y0 * sy) + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "RACK STOCK", (px, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    y = 108
    total_units = total_cap = total_alerts = 0
    for name in zones:
        st = states[name]
        col = STATE_COLOURS.get(st.state, (200, 200, 200))
        total_units += st.units()
        total_cap += st.capacity
        total_alerts += st.alerts
        cv2.putText(canvas, f"ZONE {name}  {st.state or '...'}",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2)
        cv2.putText(canvas, f"occupancy {(st.ema or 0):.0f}%  "
                            f"~{st.units():.0f}/{st.capacity:.0f} units",
                    (px, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (220, 220, 220), 1)
        cv2.rectangle(canvas, (px, y + 38), (px + 260, y + 52),
                      (90, 90, 90), 1)
        cv2.rectangle(canvas, (px, y + 38),
                      (px + int(260 * min(100.0, st.ema or 0) / 100),
                       y + 52), col, -1)
        y += 92
    cv2.putText(canvas, f"TOTAL ~{total_units:.0f}/{total_cap:.0f} units",
                (px, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2)
    cv2.putText(canvas, f"LOW STOCK alerts {total_alerts}",
                (px, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (220, 220, 220), 1)
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Visible occupancy vs the stocked baseline "
                        "(first 1.5 s) - an estimate, not a stock "
                        "ledger. Fixed camera required.",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "STOCKED >=75% | LOW 45-74% | EMPTY <45% | "
                        "LOW STOCK = LOW/EMPTY held 3 s",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    alert_zones = [n for n in zones if states[n].alert_latched]
    if alert_zones:
        cv2.rectangle(canvas, (0, 0), (VIDEO_W, 44), (30, 30, 200), -1)
        cv2.putText(canvas, "LOW STOCK - ZONE "
                            + ", ".join(alert_zones),
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--zones", default=DEFAULT_ZONES,
                    help="'A:x0,y0,x1,y1;B:...' in 1280x720 frame")
    ap.add_argument("--capacities", default=DEFAULT_CAPACITIES,
                    help="'A:12,B:12,C:10' box-units per zone")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    zones = parse_zones(args.zones)
    caps = parse_capacities(args.capacities)

    cap = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        title = ("Warehouse pallet inventory counter - "
                 f"{os.path.basename(str(src))}")

    states = {name: ZoneState(caps.get(name, 10)) for name in zones}
    events = []
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    rounds = loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    events.append((t, f"video loop {loops} (source "
                                      f"restarted; baselines kept)"))
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            rounds += 1
            signals = zone_signals(frame, zones)
            for name in zones:
                states[name].update(name, signals[name], t,
                                    3.0 / FPS, events)
        canvas = draw_canvas(frame, zones, states, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Warehouse Pallet Inventory Counter", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}", f"analysis rounds: {rounds}",
             f"video loops: {loops}"]
    total_alerts = 0
    for name in zones:
        st = states[name]
        total_alerts += st.alerts
        lines.append(
            f"zone {name}: final {st.state} occupancy "
            f"{(st.ema or 0):.1f}% ~{st.units():.1f}/"
            f"{st.capacity:.0f} units, min occupancy "
            f"{min(st.min_ema, 999):.1f}%, alerts {st.alerts}, "
            f"time " + ", ".join(
                f"{k} {v:.1f}s" for k, v in st.time_in_state.items()))
    lines.append(f"total LOW STOCK alerts: {total_alerts}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
