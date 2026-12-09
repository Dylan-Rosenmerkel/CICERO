# CICERO

**CCD Image Calibration, Event Recognition, and Optimization**: adaptive software for skipper-CCD image calibration
and energy-event analysis.

From averaged images or raw DAQ files, `run_CICERO` produces:
- calibrated fits per CCD (pedestal, gain, read noise, dark current);
- clusters in panaSKImg's ROOT format, with the clustering chosen per CCD from what the image is;
- the gain-vs-charge correction g(n), Fe-55 composites, and the commissioning reports (packets, dark-current series,
  defect maps, serial-register images, L0 / L1 data).

It needs no other repository and no panaSKImg: everything it runs is in this repository, and the only requirement
is the Python environment below.

## Install

1. Get the code: `git clone https://github.com/Dylan-Rosenmerkel/CICERO.git`, or download the ZIP from GitHub and
   unpack it anywhere.
2. Make the Python environment once (conda, mamba or micromamba from conda-forge; Linux or macOS):
   ```bash
   cd CICERO
   conda env create -f environment.yml
   ```
   If you do not have conda yet, install [Miniforge](https://github.com/conda-forge/miniforge) first.
3. Run `./run_CICERO` (or put this folder on your `PATH` and run `run_CICERO`). It finds the environment named
   `damic` by itself; `--env NAME` or `$CICERO_ENV` chooses another one.

## Run

```bash
run_CICERO INPUT [-o PARENT] [-j N] [options]   # INPUT: one file, or a .txt list (one path per line)
run_CICERO -h                                   # every flag;   -h -v: the full guide
```

Results go to `PARENT/CICERO_<input name>/`. Open `index.html`; `summary.txt` has the same numbers as text.

## Commissioning: start here

Keep every run of the commissioning in one campaign folder and tell CICERO the phase. Each phase switches on what it
needs; anything you type yourself wins.

```bash
run_CICERO phase1.txt --phase 1 --campaign ~/comm/LSM2026 --module-list modules.csv   # traces, PSD traces, first images
run_CICERO phase2.txt --phase 2 --campaign ~/comm/LSM2026                             # dark-current runs (add --sr for SR images)
run_CICERO phase3.txt --phase 3 --campaign ~/comm/LSM2026                             # binning / science-run settings
```

| flag | for | switches on |
|---|---|---|
| `--phase 1` | basic tests of the modules: level-0 traces, PSD traces, first images | A_GMX clusters, g(n) correction, Fe-55 composite, defect maps, `--tracks`, `--correlated-noise`, `--skip-variance`, `--scan auto` |
| `--phase 2` | dark current: exposure series, continuous readout | A_GMX clusters, Fe-55 composite, defect maps, `--dc-series`, `--scan time` (`--gain-correction` only when given) |
| `--phase 3` | optimisation for the science run: binning, skips, voltages | A_GMX clusters, g(n) correction, Fe-55 composite, defect maps, `--scan auto`, `--tracks` |

- **INPUT can be a data folder.** CICERO searches it and its subfolders. It takes:
  - averaged images, and skip-resolved images that have no `avg_` image beside them;
  - traces and PSD traces;
  - L1 files;
  - `var_` images, when `--skip-variance` is on (it is in `--phase 1`).

  It leaves out DAQ binaries of averaged images, `bcfiles/`, plots, logs and earlier results, and lists what it left
  out. `--dry-run` shows all this, and what is new to the campaign, without processing anything. INPUT can also be a
  single file, or a `.txt` list of files and folders, and the list can mix every kind of file.
- **Traces** (`trace_*`) and **PSD traces** (`psd_*`) are recognised by their names, binary (`.RJ45ADCDATA<ch>`) or
  text (`trace_ch<k>_<ACM>_<date>_<time>_<n>.csv`, columns `clk,...,RU,RD,val`, as the basic-test DAQ writes them). They appear under "Traces and
  noise spectra" on the phase page and the **Noise** tab, with the numbers per extension and a link to the
  interactive trace view and noise spectrum. You do not need `--packet`.
- **The phase belongs to the data.** Give a file or folder again with another `--phase` to move it, for example a
  trace into Phase 2: `run_CICERO trace_x.RJ45ADCDATA1 --phase 2 --campaign DIR`. Only what the new phase adds is
  computed.
- **Data that belongs to no phase:** `--phase other` puts it on the **Other** tab (no options switched on); given
  again with `--phase 1` (2, 3) it moves there.
- **An image that fits no step of the phase** still belongs to that phase: it shows under "Other data in this phase"
  on the phase page. Steps are recognised by the number of skips, the binning and the exposure (and full array or
  not), not by the exact image size, so the sizes may change from the plan.
- **Without `--phase`:**
  - no preset options are switched on;
  - new images go to **Other**, a tab that appears when there is such data;
  - new traces go to Phase 1;
  - inputs already in the campaign keep their phase.
- **Traces and PSDs:** the steps PSD and Trace of the phase page have the buttons "Trace (interactive)" and "PSD
  (interactive)", which open the interactive trace view and noise spectrum on that tab.
- **The phase page is the checklist:** `modules/<m>_phase<N>.html` lists the steps of the
  commissioning plan, one row each (click a row to unfold it) (slides by P.P.) with the data CICERO found for each (by size, binning, skips, exposure), the
  results, and a **Normal? YES / NO** check with comments per step (✔ approved = YES, ▲ / ✖ = NO). Phase 1 adds the
  numbers of the basic-test script (single-skip resolution in ADU and e-, calibration and resolution with many
  skips). `campaign/phase<N>_summary.html` shows every module; every run writes
  `summaries/phase<N>/Summary_<ACM>_<module>_phase<N>.txt` (the basic-test layout, with every comment of the phase).
  **Export PDF** (the full image header once at the start; for each dataset a page with the four extensions' pixel-charge fits on separate axes (dark current λ, noise σ; with only the zero peak resolved, its Gaussian and σ) and a page with a still of the four images and only the header values that differ; then the traces of the four extensions (the first 2.5 ms, and the first skips of the first pixel at every sample with the pedestal and signal windows) and their PSDs, the phase's noise, and the checks and every comment; the browser's Save as PDF; the text size follows **A− / A+** at the top right of every page) and **Export summary** (.txt) on the page downloads it with the latest comments; `run_CICERO --campaign DIR --export-summary
  [--phase N]` writes it with a PDF of the plots.
- **Comments:** the comment panel stays on the right while you scroll (**fold** hides it) and records the section
  you are looking at.
- **Run the same command again as data arrive:** only new files are processed.
- **Take data out:** `run_CICERO --campaign DIR --remove '*Image_5*'` (or a file, a folder, a `.txt` list).
  - It first lists what matches; add `--yes` to delete those results for good and remake the pages. The data files
    themselves are never touched.
  - Removed files are not taken again when their folder is given again; `--restore` takes them back.
- **Your own analysis:** `run_CICERO --campaign DIR --analysis my_check.py --phase 2`.
  - The script defines `analyse(inputs, out_dir)`; see
    [analyses/example_noise_vs_time.py](analyses/example_noise_vs_time.py).
  - The campaign keeps a copy and runs it again whenever Phase 2 gets data.
  - Its text, table and plots appear on the Phase 2 page and the Studies tab.
  - `--drop-analysis NAME` takes it out.
- `--module-list modules.csv` names the modules (ACM → module); give it once, the campaign keeps it.
- To check a step: [docs/COMMISSIONING_PLAN.md](docs/COMMISSIONING_PLAN.md) gives the command and the page for every step
  of the plan. [docs/CICERO_user_guide.md](docs/CICERO_user_guide.md) explains every page and number.

**The pages** go from the general to the detail, and every page has a bar to go home, to the same page of another
module (menu or ◀ ▶, also the keyboard arrows) and, on image pages, to another image. Sections that unfold (▸) start
closed; click to open them:

| page | shows |
|---|---|
| `index.html` (home) | a box per module, a box per extension inside it: best dark-current rate, best noise, gain, verdict |
| `modules/<module>.html` | each extension's performance and the reasons of its verdict, the phases with data, trends over time, the reviews (and a form to add one) |
| `modules/<module>_phase<N>.html` | one commissioning phase: its datasets (labelled by time and image parameters), each with the dark current by extension, numbers, histograms and images; datasets compared; Phase 1 also has the traces and noise spectra; the phase's composite images, defect maps, plots and reports |
| `modules/<module>_<topic>.html` | tabs next to the phases, over every image of the module: **Dark current** (clusters removed and all pixels, by image and extension, in three units; every fit), **Clusters & gain** (gain, events, cluster zoom-ins, g(n), Fe-55 composites), **Noise** (noise, baseline, traces and noise spectra, crosstalk, correlated noise), **Defects** (defect maps, hot columns, CTI, serial register), **Images** (the list, with filters) |
| `image/<file>.html` | one image: a ds9-like viewer (CCD frames, blink, zoom, scale, pixel values, row / column cuts), every CCD's numbers (fits, CTI, events, serial register), both dark-current fits, its cluster zoom-ins |
| `campaign/*.html` | every CCD of the campaign ("all CCDs"): a grid, what needs attention, distributions, all numbers (sortable, CSV), studies over several modules (tables and plots), the criteria |
| full reports | interactive pages opened from the module's pages: trace view and noise spectrum (`packet/`), dark-current series (`dc_series/`), defect map (`defects/`), serial register (`sr/`); each links back to its module |

The tools' folders (`root/`, `hist/`, `tracks/`, `scan/`, …) hold the data files (ROOT, CSV, PNG, JSON) that the pages
show; open the pages, not the folders.

**Every command and option:** [HOW_TO_USE.md](HOW_TO_USE.md).

**Inputs** (any mix, in any order): averaged images (`.fits`, `.fz`, `.fits.gz`, `.fits.bz2`; any size, binning or
number of skips), skip-resolved raw FITS files (averaged first), level-0 traces and PSD traces (`trace_*` / `psd_*`
`.RJ45ADCDATA<ch>`), and level-1 images (`*_L1_*.RJ45ADCDATA0..3` with their `.meta`).

| task | command | output |
|---|---|---|
| fits and clusters | `run_CICERO images.txt` | `root/`, `summary.txt`, `fit_quality.csv`; `dc_fits/`: every image and CCD's dark-current fit, with all pixels and with the clusters removed (shown on the Dark current tab) |
| gain-corrected energies (g(n)) | `... --gain-correction [pooled\|per-image\|both]` | `gain_vs_charge/`, `root_gaincorr*/` |
| Fe-55 analysis | `... --composite --module-list modules.csv` | `composite/`: K-alpha / K-beta fits front and back per CCD, CTI, plots, `energy_summary.csv` |
| histograms in given ranges | `... --hist pixels:-1:5 --hist clusters:5:7` | `hist/`: per image and CCD, binning chosen automatically (CSV, PNG; on the image pages) |
| commissioning phases | `... --phase 1`, `--phase 2`, `--phase 3` | the options of that phase switched on (above; [commissioning plan](docs/COMMISSIONING_PLAN.md)) |
| commissioning studies | `... --tracks`, `--illumination`, `--correlated-noise`, `--array-noise`, `--skip-variance`, `--scan auto` | zoom-ins on tracks (image pages, Clusters & gain tab), LED uniformity, correlated noise, the whole array's noise and crosstalk, NDCMPRE, parameter scans (Studies tab, Noise tab) |
| correlated noise and crosstalk over the whole array | `... --array-noise` (averaged images and L1 skips of modules read at the same time); standalone `python commissioning/array_noise.py OUT FILES...`; simulated test array `commissioning/sim_array.py` | `array_noise/`: every channel against every other (104 x 104 for 26 modules): noise correlations, shared noise sources and module groups, pickup lines, clock alignment, crosstalk between any two CCDs (slope and pixels below the 0 e- peak), few-electron coincidences, noise vs skips averaged |
| fits only | `... --no-clusters` | no cluster files (much faster) |
| CCDs without an electron comb | `... --gain 1.3`, `--gain EXT1=1.3,EXT4=0.82` or `--gain-file gains.json` | flagged in `summary.txt` |
| L0 traces / PSD traces | `run_CICERO traces.txt` (in Phase 1: in the phase-1 list) | "Traces and noise spectra" on the Phase 1 page and Noise tab; `packet/` (trace view and noise spectrum per module), `L0/` |
| L1 images | `run_CICERO l1.txt --l1-skips 1,10,100,1000` | `L1/`: one FITS per number of skips, noise vs N, skip variance vs NDCMPRE; standard or resetless (CTS) readout chosen automatically; then processed as images |
| commissioning packet (reports only) | `run_CICERO packet.txt --packet --module-list modules.csv` | `packet/`: one report per module from its traces, PSD traces and images (no fits or clusters; `--phase` is not applied) |
| dark current over a series | `run_CICERO series.txt --dc-series [--dc-limit X]` | `dc_series/` |
| defect maps | `run_CICERO images.txt --defect-map` (groups of at least 6 images of one size and binning; `--defect-min-images N` to change) | `defects/` |
| serial-register images | `run_CICERO sr.txt --sr` | `sr/` |
| continuous readout | `... --stitch time` | consecutive images joined row by row before clustering |

Every task runs on its own (a fresh folder per run) or inside a campaign (below); the tools can be combined in one
run, except `--packet`, which makes only the packet reports. `--composite` needs `Image_<N>` in the file names (or
`--image-number N`). There is no dedicated Am-241 fit: the composite plots the 10-30 keV spectrum, and the cluster
files carry the energies for your own fits.

## Clustering, chosen per CCD

Each image and CCD is characterised before fitting (`engine/characterise.py`: geometry, dead channels, gain source,
noise, dark charge, occupancy). The chain is then chosen per CCD (`--clusterer auto`, the default):

| CCD | chain |
|---|---|
| electron counting, sparse | A_GMX, with the Bayesian few-electron finder in sparse, low-dark-charge regions |
| electron counting, crowded (core fill >= 0.10) | A_GMX crowded mode |
| read noise >= 1 e-, or a structured background | A_GMX 'unmodelled' (hysteresis) |
| flooded or peaks not resolved | threshold clusterer |

`--clusterer agmx` or `--clusterer threshold` uses one clusterer everywhere. Every choice and fallback is written to
`summary.txt`, `characterisation/<image>.json` and each ROOT file. Besides panaSKImg's branches, clusters carry
`finder` (0 threshold, 1 A_GMX, 2 Bayes), the A_GMX branches (`agmx_*`) and, on binned images, `agmx_sxy_px` (the
width in unbinned pixels: use it for front / back cuts).

## Campaigns: data arriving packet by packet

```bash
run_CICERO day1.txt --phase 1 --campaign ~/comm/LSM2026 --module-list modules.csv
run_CICERO series_day3.txt --phase 2 --campaign ~/comm/LSM2026
```

With `--campaign DIR`, each run processes only inputs that are new or changed, and rebuilds the pages from
everything the folder holds. Useful flags: `--dataset NAME` (a module measured again, e.g. after a repair),
`--criteria FILE` (new pass / warn / fail limits; re-judges everything without new fits), `--reprocess`,
`--refresh-all`.

- **Campaign pages:** `campaign/` (every CCD with every tool's verdict): a module × CCD grid, what needs attention,
  distributions, a sortable table with CSV, the studies over several modules, and the criteria. A campaign
  started with an older CICERO gets the new pages on its next run; the older pages are deleted then.
- **Verdicts:** come from `criteria.json` (default `commissioning/criteria_default.json`). The default limits are
  placeholders until the group sets them.
- **Reviews:** a name, a status and a comment, typed on any page, are saved into `DIR/reviews.js`. A small local
  helper started by each run does the saving (`--no-review-helper` to skip it); `run_CICERO --campaign DIR` with no
  input starts it on another computer.
- **Sharing:** copy or zip the whole folder; the pages link to each other.
- **Working over ssh (no browser on the analysis computer):** `run_CICERO --campaign DIR --serve` serves the pages
  and prints the `ssh -L` line that opens them in your laptop's browser; comments are saved on the analysis computer.
  See [docs/REMOTE_SSH.md](docs/REMOTE_SSH.md).

## Status

Checked on real data: the engine against panaSKImg, the clustering on Fe-55, muon and Am-241 images, g(n), L0
traces, L1 files and the packet and dark-current tools. Few-electron, crowded, heavily binned and skip-resolved data
run, but parts of those chains are checked only on synthetic or injected data. Details and open items:
[docs/STATUS.md](docs/STATUS.md).

## Layout

```
run_CICERO       the command
engine/          per image: pedestal, fits, calibration, clustering chain, ROOT files; characterisation; g(n)
clustering/      A_GMX (incl. crowded mode) and the Bayesian few-electron finder
commissioning/   campaigns, the pages (site_pages.py, site_campaign.py) and reviews; packet, dark-current, defect-map, SR and L0 / L1 tools;
                 copies kept in sync with their sources: raw_levels/ (ccd_opt_ml DAQ decoders),
                 lsm_defects/ and lsm_composite/ (LSM_Module_Testing_Analysis)
HOW_TO_USE.md    every command and option
docs/            STATUS.md, the user guide (every page and number explained), plans and notes
tests/           python -m unittest discover -s tests
environment.yml  the conda environment
tools/           keep the copies in commissioning/ in sync with their sources
```

The copies in `commissioning/` are updated from their source repositories with `tools/sync_from_ccd_opt_ml.py` and
`tools/sync_from_lsm_analysis.py` (maintainers only; users need nothing but this repository).
