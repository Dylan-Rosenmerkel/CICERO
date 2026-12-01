# CICERO for the CCD-array commissioning (Phases 1-3)

Each step of the commissioning plan (slides "(CCD Array) Commissioning Plan", P.P.), the CICERO command for its data,
and what to look at. Put every packet of one cooldown into one campaign folder (`--campaign DIR`), with the module
list (`--module-list modules.csv`) on the first run; a later run adds only the new files. A study (`--tracks`,
`--illumination`, ...) works on the images of the run it is given in.

Open `index.html` of the campaign folder: a box per module and extension; click a module for its summary and
its phase pages (one per phase: the datasets of that phase, compared, with their reports and the Fe-55 composite),
and an image for the viewer and every number. Images given with `--phase N` land on the module's phase-N page.

Every phase preset clusters with A_GMX, writes g(n)-corrected cluster files, runs the Fe-55 composite on them and
makes the defect maps (median composite images). Each phase has a preset that switches on its options: `--phase 1`, `--phase 2`, `--phase 3` (options you give
yourself win). Every image always gets its dark-current fit unmasked and with the clusters masked; each module's Dark current tab
compares the extensions (per image and over time), the phase pages per dataset.

Status of each tool: tested on real data unless it says otherwise; see [STATUS.md](STATUS.md). Limits are
placeholders until the group sets them (`--criteria FILE`).

## Phase 1: basic tests of the CCD modules (shielding open) -- `--phase 1`

| Step (slides) | Command | Look at |
|---|---|---|
| PSD, trace (one module at a time) | `run_CICERO traces.txt --campaign DIR` | `packet/`: trace view, noise spectrum per CCD; `L0/` |
| 180x6300 image, Nskip 1, 1x1 | `run_CICERO img.txt --campaign DIR --tracks --hist pixels:-10:30` | `images/` (noise, gain, hot columns, glow, baseline, crosstalk, event-rate check), `tracks/` |
| 25x630 image, 10x10, Nskip 500 (or SR image) | `run_CICERO img.txt --campaign DIR` (SR images: `--sr`) | `images/` (binned calibration), `sr/` |
| The whole sequence as a packet | `run_CICERO packet.txt --packet --campaign DIR` | `packet/` per module |
| L1 data, resetless readout (CTS) | `run_CICERO l1.txt --campaign DIR --l1-skips 1,10,100,500` | `L1/`: one image per N, noise vs N, diagnostics. `--l1-cds auto` (default) uses CTS when it gives the smaller pixel spread (logged); force with `--l1-cds cts` |
| All modules on, synchro mode | `run_CICERO synchro.txt --campaign DIR --correlated-noise` | `correlated_noise/`: pixel and row-to-row baseline correlations between every channel and module |
| Anomalies: missing clocks / biases, hot pixels / columns / regions, CTI | (any image run) | `images/`: event rate vs the other CCDs (low: missing clock or bias?), hot columns, glow, saturation, CTI (first look); `defects/` |
| Tracks look normal | `... --tracks` | `tracks/`: zoom-ins (brightest, tracks, x-rays, random), widths vs the diffusion limit |
| Electronic noise (grounding) | (traces, images) | `packet/` PSD, `images/` noise, `correlated_noise/` |
| Single-electron resolution | `run_CICERO imgs.txt --scan NSAMP` (or the varied keyword) | `scan/`: noise vs the setting; `L1/` noise vs N |
| Skip variance, NDCMPRE = 3 / 5 / 10 / 15 | `run_CICERO list.txt --skip-variance` (list: the avg_ AND var_ images) | `skip_variance/`: skip variance vs NDCMPRE; tells whether var_ holds variance or std; level-1 data give the curve directly |
| Hot pixels / columns (>= 6 full-array images) | `run_CICERO img4.txt --defect-map --campaign DIR` | `defects/` |
| LED / hot wire | `run_CICERO led.txt --illumination` | `illumination/`: uniformity per CCD and over the array, photon-transfer gain (`gains_ptc.json` -> `--gain-file`) |

## Phase 2: dark current (shielding closed) -- `--phase 2`

| Step (slides) | Command | Look at |
|---|---|---|
| SR measurement: continuous runs 16x6300 100x1, 32x3150 100x2, 80x1260 100x5, 160x630 100x10 | `run_CICERO sr_runs.txt --campaign DIR --phase 2` | `dc_fits/` (each image's fit, unmasked and masked), `dc_series/` (rate vs time), `images/` (dark charge in the overscan columns and in the rows after the CCD) |
| Active area: 16x6300 100x1, exposure 0 / 2 / 4 / 8 h | `run_CICERO exp.txt --campaign DIR --phase 2` | `dc_fits/`, `dc_series/`: each image's dark charge and rate |
| Continuous 1x1 (2 days to steady state), 10x1, 20x1, 30x1 | `run_CICERO cont.txt --campaign DIR --phase 2` | `dc_series/` (settling plateau), `dc_fits/` |
| Pedestal drifts / instabilities, variance | `... --scan time` | `scan/`: pedestal level, noise, dark charge vs time per CCD |
| Temperature cycles (reproducibility) | `--dataset cooldown2` on the second cycle | each tool's overview: one view per data set |

## Phase 3: optimisation for the science run -- `--phase 3`

| Step (slides) | Command | Look at |
|---|---|---|
| Parameter scans (horizontal clocks; CTI vs SR dark current) | `run_CICERO scan.txt --scan auto` (or `--scan KEY1,KEY2`) | `scan/`: every CCD's noise, gain, dark charge, CTI, SR dark charge, events vs each header value that changes |
| Vertical / horizontal binning science-run tests | `run_CICERO bin.txt --campaign DIR --phase 3` | `images/`, `dc_fits/`, `tracks/` (widths in bins; `agmx_sxy_px` in the cluster files for depth cuts) |
| Resetless / charge-accumulating ("dumpless") readout | `run_CICERO l1.txt --l1-cds cts` | `L1/` (noise vs N with CTS) |

## Input still needed

- An example resetless L1 file (the per-skip layout is assumed to be the same as the standard L1 files).
- What the var_ images hold (the skip-variance study tells it from the data when the avg_ image is in the same run).
- LED / hot-wire settings (level, exposure) and what "uniform" should mean.
- The header keywords of the clock voltages and timings in the Phase 3 scans (`--scan auto` finds them meanwhile).
- The acceptance limits (`--criteria FILE`).
