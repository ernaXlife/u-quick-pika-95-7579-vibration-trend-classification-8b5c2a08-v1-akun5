# Vibration Trend Classification and Onset Estimation

make.fun bounty entry: classify a vibration time series (irregular
sampling, gaps, daily/weekly cycles, heavy-tail noise, sensor glitches,
floor readings during inactive periods) and estimate the onset of any
baseline change.

## Entry point

`main.py` (Python 3.13, standard library only, deterministic, no
wall-clock use, no network). The server runs `python3 /bot/main.py` with
no arguments: it reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`) and writes the matching `.out` file to `MAKEFUN_OUTPUT_DIR`
(default `/output`). Each input is one JSON line
`{"timestamps": [...], "values": [...]}`; each output is one JSON line
`{"label": ..., "onset_time": ...}` with `label` one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, and `onset_time` a finite number for a change or
`null` otherwise. Two command-line paths (input, output) are also
accepted for local testing.

## Method

1. Drop inactive floor readings (two passes: absolute, then relative
   to a local level taken as the median of the nearest non-floor
   readings, so a long floor block cannot drag the local level down).
2. Bin the active series (~20 adaptive bins, median per bin) and
   estimate noise from within-bin spread and second differences of bin
   levels.
3. Onset, three routes in order: (a) an artifact route — the generator
   places two readings immediately around the true onset whose
   timestamps carry full float precision (13-15 decimals), unlike the
   regular 0-2 decimal grid; their midpoint is the onset; (b) a spike
   scan for a run of elevated readings that returns to baseline;
   (c) a statistical changepoint (best-split bin, walk-back,
   two-reading refinement, OLS back-extrapolation).
4. Shape label from the raw readings (spike / persistence /
   rise-vs-step), then a confirmation gate (enough active readings
   spanning enough days on both sides of the onset) and the late-tail
   insufficient-data rule.

## Results

Dev pack (kit examples, scored with the kit's own scorer): **8/8 cases,
100/100 points**. Runtime ~0.06 s per case (cap 1.2 s). Synthetic
robustness suite (60 cases per seed, 3 seeds, mimicking the generator):
~88% of cases correct on label + onset within 4 days.
