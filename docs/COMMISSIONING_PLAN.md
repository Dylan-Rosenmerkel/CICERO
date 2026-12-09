# CICERO for the CCD-array commissioning (Phases 1-3)

Each step of the commissioning plan (slides "(CCD Array) Commissioning Plan", P.P.), the CICERO command for its data,
and the page to look at.

## How to run it

Put every run of one cooldown into one campaign folder and give each run its phase:

```bash
run_CICERO /data/day1/        --phase 1 --campaign DIR --dry-run       # what it finds; nothing processed
run_CICERO phase1_day1.txt --phase 1 --campaign DIR --module-list modules.csv   # first run: the module list (kept)
run_CICERO phase1_day2.txt --phase 1 --campaign DIR                             # later runs: only new files are processed
run_CICERO phase2.txt      --phase 2 --campaign DIR
run_CICERO phase3.txt      --phase 3 --campaign DIR
```

- **INPUT can be the DAQ's data folder.** CICERO searches it with its subfolders and takes what it can analyse:
  traces (`trace_*`), PSD traces (`psd_*`), averaged images, raw skip-resolved images and L1 files. It leaves out the
  rest and says what. Add `--dry-run` first to see what it found. A `.txt` list of files and folders works too.
- **Something belongs to another phase?** Give it again with that phase (e.g. a trace taken during Phase 2:
  `run_CICERO trace_x.RJ45ADCDATA1 --phase 2 --campaign DIR`); it moves without being fitted again.
- **Something should not be in the campaign?** `run_CICERO --campaign DIR --remove '*pattern*'` lists it; add
  `--yes` to delete its results. The data files are never touched.
- **Need an extra check?** `run_CICERO --campaign DIR --analysis my_check.py --phase N` runs your script on the
  phase's data and keeps it for later runs (see HOW_TO_USE.md, "Extra analyses").
- **What each preset switches on.** Every preset clusters with A_GMX, writes g(n)-corrected cluster files, runs the
  Fe-55 composite on them and makes the defect maps. Phase 1 adds `--tracks --correlated-noise
  --skip-variance --scan auto`. Phase 2 adds `--dc-series --scan time`. Phase 3 adds `--scan auto --tracks`. Options you type
  yourself win.
- **Steps that need their own data have their own flag:** `--illumination` for LED / hot-wire images, `--sr` for
  serial-register images.
- **Fits on every image.** Every image gets its dark-current fit twice: with all pixels and with the clusters
  removed.
- **The phase page is the checklist.** Every step below is a row of the phase page with the
  data found for it, the results, and a Normal? YES / NO check with comments. `summaries/phase<N>/` holds the text
  (basic-test layout, every comment); `run_CICERO --campaign DIR --export-summary --phase N` adds the PDF.
- **Traces as text** (`trace_ch<k>_<ACM>_...csv`, `psd_ch<k>_...csv`, from the basic-test DAQ) are read like the
  binary ones.

## Where to look

Open `DIR/index.html`. It has a box per module and extension; click a module.

| page | what it holds |
|---|---|
| **Summary** | each extension's numbers and the reasons for its verdict, the phases with data, the trends, the reviews |
| **Phase 1 / 2 / 3** | the steps below, one row each (data found, key number, check); click a step for its datasets, fits, plots, links (image pages, interactive traces, defect maps, Fe-55 composite) and the YES / NO check; **More in this phase** for the rest; **Export summary** |
| **Dark current**, **Clusters & gain**, **Noise**, **Defects**, **Images** | one topic over every image of the module, numbered #1, #2, … in time order |
| an image (click it anywhere) | the ds9-like viewer, every number, both dark-current fits, its cluster zoom-ins |
| **all CCDs** (top right) | every CCD of the campaign: the grid, what needs attention, distributions, every number (CSV), the studies over several modules, the criteria |

Each input lands on the page of the phase it was last given with. Without `--phase`, new images go to "Other" and
new traces to Phase 1; `--phase other` sends data to "Other" on purpose. An image that fits none of a phase's steps
stays in that phase ("Other data in this phase"). Steps are recognised by skips, binning and exposure (and full
array or not), not by the exact size: the sizes below are the plan's. Sections that
unfold (▸) start closed; click them to open.

Status of each tool: tested on real data unless it says otherwise; see [STATUS.md](STATUS.md). The limits are
placeholders until the group sets them (`--criteria FILE`).

## Phase 1: basic tests of the CCD modules (shielding open) -- `--phase 1`

| Step (slides) | Command | Look at |
|---|---|---|
| PSD, trace (one module at a time) | `run_CICERO traces.txt --phase 1 --campaign DIR` (or in the same list as the images) | Phase 1 / Noise tab: **Traces and noise spectra** (traces, PSD σ raw and CDS, verdict per extension) → **trace view and noise spectrum**; `L0/` for the raw decode |
| 180x6300 image, Nskip 1, 1x1 | `run_CICERO img.txt --phase 1 --campaign DIR --hist pixels:-10:30` | the image page (viewer, noise, gain, hot columns, glow, baseline, crosstalk, event-rate check); Noise tab; cluster zoom-ins |
| 25x630 image, 10x10, Nskip 500 (or SR image) | `run_CICERO img.txt --phase 1 --campaign DIR` (SR images: add `--sr`) | Phase 1 dataset (binned calibration); Defects tab (serial register) |
| The whole sequence as one list | `run_CICERO packet.txt --phase 1 --campaign DIR` | Phase 1: images, traces and spectra together |
| L1 data, resetless readout (CTS) | `run_CICERO l1.txt --phase 1 --campaign DIR --l1-skips 1,10,100,500` | the L1 images on Phase 1; `L1/`: noise vs N, diagnostics. `--l1-cds auto` (default) uses CTS when it gives the smaller pixel spread (logged); force it with `--l1-cds cts` |
| All modules on, synchro mode | `run_CICERO synchro.txt --phase 1 --array-noise --campaign DIR` (put the L1 files of the same readouts in the list too) | Noise tab and all CCDs → Studies: pixel and row-to-row baseline correlations between every channel and module; `--array-noise`: shared noise sources and module groups (compare with the ACM / crate / supply layout), pickup lines, clock alignment, crosstalk between any two CCDs, few-electron coincidences, noise vs skips averaged |
| Anomalies: missing clocks / biases, hot pixels / columns / regions, CTI | (any image run) | all CCDs → Needs attention; the Defects tab (hot columns, CTI first look, glow, defect maps); event rate vs the other CCDs (low: a missing clock or bias?) |
| Tracks look normal | (on in `--phase 1`) | image pages and the Clusters & gain tab: zoom-ins (brightest, tracks, x-rays, random), widths vs the diffusion limit |
| Electronic noise (grounding) | (traces, images) | Noise tab: traces and noise spectra, read noise per image, correlated noise; `--array-noise`: which channels share which noise, and how much common-mode subtraction would gain |
| Single-electron resolution | `run_CICERO imgs.txt --phase 1 --scan NSAMP` (or the varied keyword) | all CCDs → Studies: noise vs the setting; `L1/` noise vs N |
| Skip variance, NDCMPRE = 3 / 5 / 10 / 15 | `run_CICERO list.txt --phase 1 --campaign DIR` (list: the avg_ AND var_ images) | Noise tab and Studies: skip variance vs NDCMPRE; tells whether var_ holds variance or std; level-1 data give the curve directly |
| Hot pixels / columns (>= 6 full-array images) | `run_CICERO img4.txt --phase 1 --campaign DIR` | Phase 1 and Defects tab: composite images, defect maps → interactive defect map |
| LED / hot wire | `run_CICERO led.txt --phase 1 --campaign DIR --illumination` | Noise tab and Studies: uniformity per CCD and over the array, photon-transfer gain (`illumination/gains_ptc.json` → `--gain-file`) |

## Phase 2: dark current (shielding closed) -- `--phase 2`

| Step (slides) | Command | Look at |
|---|---|---|
| SR measurement: continuous runs 16x6300 100x1, 32x3150 100x2, 80x1260 100x5, 160x630 100x10 | `run_CICERO sr_runs.txt --phase 2 --campaign DIR` (SR images: add `--sr`) | Phase 2: datasets compared in three units (per binned pixel, per unbinned pixel, rate); Dark current tab; Defects tab (serial-register charge) |
| Active area: 16x6300 100x1, exposure 0 / 2 / 4 / 8 h | `run_CICERO exp.txt --phase 2 --campaign DIR` | Phase 2 and Dark current tab: each image's dark charge and rate; the series report |
| Continuous 1x1 (2 days to steady state), 10x1, 20x1, 30x1 | `run_CICERO cont.txt --phase 2 --campaign DIR` | Dark current tab: the trend and the series report (settling plateau) |
| Pedestal drifts / instabilities, variance | (on in `--phase 2`: `--scan time`) | all CCDs → Studies: pedestal level, noise, dark charge vs time per CCD |
| Temperature cycles (reproducibility) | `--dataset cooldown2` on the second cycle | the phase pages: one dataset each; the newest gives the verdict |

## Phase 3: optimisation for the science run -- `--phase 3`

| Step (slides) | Command | Look at |
|---|---|---|
| Parameter scans (horizontal clocks; CTI vs SR dark current) | `run_CICERO scan.txt --phase 3 --campaign DIR` (or add `--scan KEY1,KEY2`) | all CCDs → Studies: every CCD's noise, gain, dark charge, CTI, SR dark charge, events vs each header value that changes |
| Vertical / horizontal binning science-run tests | `run_CICERO bin.txt --phase 3 --campaign DIR` | Phase 3: datasets compared; Clusters & gain tab (widths in bins; `agmx_sxy_px` in the cluster files for depth cuts) |
| Resetless / charge-accumulating ("dumpless") readout | `run_CICERO l1.txt --phase 3 --campaign DIR --l1-cds cts` | `L1/` (noise vs N with CTS); the images on Phase 3 |

## Input still needed

- An example resetless L1 file (the per-skip layout is assumed to be the same as the standard L1 files).
- What the var_ images hold (the skip-variance study tells it from the data when the avg_ image is in the same run).
- LED / hot-wire settings (level, exposure) and what "uniform" should mean.
- The header keywords of the clock voltages and timings in the Phase 3 scans (`--scan auto` finds them meanwhile).
- The acceptance limits (`--criteria FILE`).
