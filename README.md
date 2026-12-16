# Warehouse Pallet Inventory Counter

How stocked is each warehouse rack zone, from one fixed camera —
with LOW STOCK alerts. Pure OpenCV/NumPy pixels, no model file.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## What it does

- **Rack zones** — configurable rectangles over the racking
  (`--zones "A:110,60,580,275;B:..."` in the 1280×720 working
  frame), each with a nominal capacity in box-units
  (`--capacities "A:12,B:12,C:10"`). Defaults suit the demo
  footage: three shelf levels of one bay.
- **Occupancy** — per zone, Canny edge density (box outlines,
  labels, tape seams) plus saturated-colour coverage (cardboard
  and packaging colour vs bare racking and shadow), each compared
  with that zone's own **stocked baseline from the first 1.5 s**:

  `occupancy % = 100 × (0.4 × edge/baseline_edge + 0.6 × sat/baseline_sat)`

  capped at 115% so a person or clipboard crossing a zone cannot
  fake a huge over-stock reading. Estimated visible box-units =
  occupancy × capacity, never above capacity.
- **States** per zone, from the smoothed occupancy (EMA):
  **STOCKED ≥ 75%**, **LOW 45–74%**, **EMPTY < 45%**. A state
  change needs 2 s of persistence; LOW/EMPTY held for 3 s raises
  one **LOW STOCK** alert, latched until the zone recovers to
  STOCKED. Live count board plus a timestamped event log and
  end-of-run summary next to the output video.

Typical use: a fixed camera on racking that flags "this bay is
running low" for a human to check, without RFID or barcode scans
of every box.

## Demo (honest note)

The demo video is this code running in **real mode** on fresh
free-licence stock footage (Mixkit 4705, "Young worker doing
inventory" — a worker with a clipboard beside stocked racking,
15.4 s looped to 30 s, downloaded for this build and never used
by any earlier project). Result: 900 frames, 300 analysis
rounds, all three zones **STOCKED for the whole 30 s, 0 LOW
STOCK alerts** — correctly quiet on stocked shelves. Final
occupancy A 97.5% (~11.7/12 units), B 100.2% (~12/12),
C 104.8% (~10/10); minimum smoothed occupancy 90.3% / 92.9% /
94.7%. Occupancy reads over 100% at times (peak ~114% in zone B)
because the worker's green clipboard and shirt add saturated
colour inside the zones — that occlusion effect is disclosed
here rather than hidden, and estimated units are capped at
capacity. Frames were inspected at 6 s and 22 s.

Emptying/restocking was verified in **simulation mode only**
(rendered racking, same edge/colour pipeline, judged from
pixels): shelf B empties → LOW at 14.3 s → LOW STOCK alert at
17.3 s → EMPTY at 18.4 s (min occupancy 15.3%); shelf C partly
empties → LOW at 20.8 s → alert at 23.8 s (min 46.7%); both
restock → STOCKED and alerts cleared at ~37 s; shelf A stayed
STOCKED throughout. The simulation is an internal logic check,
never presented as the demo.

## Honest limits

- This measures **visible occupancy change against a stocked
  baseline** — it is not a stock ledger. It cannot count
  individual boxes, see behind the front row, or tell one big
  box from four small ones. "Box-units" are an estimate scaled
  by the capacity you configure.
- The baseline is learned from the first 1.5 s: start with the
  racks stocked, or readings are relative to whatever was there.
- The camera must be **fixed** and zones placed on the racking.
  A worker standing in a zone adds edges/colour and can hold the
  reading up (seen in the demo); persistence and the 115% cap
  soften this, they do not remove it.
- Big lighting changes move both signals; recalibrate the
  baseline afterwards.

## Run it

```bash
pip install -r requirements.txt

# choose a video with a file picker (also: no arguments)
python warehouse_pallet_inventory_counter.py --source pick

# a video file, looped, writing an annotated demo
python warehouse_pallet_inventory_counter.py --source warehouse.mp4 --loop --out demo.mp4

# webcam, custom zones/capacities
python warehouse_pallet_inventory_counter.py --source 0 --zones "A:100,80,600,320;B:100,340,600,600" --capacities "A:20,B:20"

# simulation (internal logic check only)
python warehouse_pallet_inventory_counter.py --simulate --duration 40 --out sim.mp4
```

Press **Q** to quit. Outputs: the annotated video plus
`<output>_events.log` and `<output>_summary.txt`.

## Tech

Python, OpenCV, NumPy. One pipeline for real footage, webcam and
simulation; the simulation is judged through the same pixel
measurements, with no ground-truth peeking.

Author: Abdul Hanan — Computer Vision developer
(Python · OpenCV · PyTorch · YOLOv8).
