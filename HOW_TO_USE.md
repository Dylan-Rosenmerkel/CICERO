# How to use CICERO

Every command and option of `run_CICERO`. For what the program is and how it decides, see [README.md](README.md); for
what every page, plot and number means, see [docs/CICERO_user_guide.md](docs/CICERO_user_guide.md).

## 1. Setup (once)

```bash
git clone https://github.com/Dylan-Rosenmerkel/CICERO.git && cd CICERO   # or download and unpack the ZIP
conda env create -f environment.yml     # or: mamba env create -f ... / micromamba create -f ...
```

Then run `./run_CICERO`, or put the folder on your `PATH` and run `run_CICERO` from anywhere. It finds the environment
called `damic` by itself; you do not need to activate it.

## 2. The command

```bash
run_CICERO INPUT [options]
```

`INPUT` is one file, a data folder, or a `.txt` list with one path per line: files and / or folders, relative paths
relative to the list, `#` starts a comment, any order, any mix of types. A folder is searched with its subfolders for
what CICERO can analyse:
- **taken:** averaged images, skip-resolved images without an `avg_` image beside them, traces and PSD traces, L1
  files, and `var_` images (with `--skip-variance`);
- **left out:** DAQ binaries of averaged images, lone `.meta` files, plots, logs, ROOT files, `bcfiles/`, and
  `CICERO_*` and campaign folders.

The run lists what it took and what it left out, and why. `--dry-run` shows this, what is new to the campaign and
which phase it goes to, without processing anything.

| input | files |
|---|---|
| averaged images | `.fits`, `.fz`, `.fits.gz`, `.fits.bz2`; any size, binning or number of skips |
| skip-resolved raw FITS images | averaged over the skips first (`--skip-start K`) |
| level-0 traces, PSD traces | `trace_*.RJ45ADCDATA<ch>`, `psd_*.RJ45ADCDATA<ch>` (+ `.meta`); or as text: `trace_ch<k>_<ACM>_..._<n>.csv`, `psd_ch<k>_<ACM>_..._<n>.csv` (basic-test DAQ) |
| level-1 images | `*_L1_*.RJ45ADCDATA0..3` + `.meta` |

Results go to `CICERO_<name>/` (name of the image or the list) in the current folder, or in `-o PARENT`. Open
`index.html` (home: every module and extension at a glance; click through to the module, its phases, its topic tabs
and each image); `summary.txt` has the numbers as text. Sections that unfold (▸) start closed; click to open them.

**For the commissioning**, one campaign folder and the phase flag are all you need (section 4, "Commissioning
phases"):

```bash
run_CICERO phase1.txt --phase 1 --campaign ~/comm/array --module-list modules.csv   # traces, PSD traces, images
run_CICERO phase2.txt --phase 2 --campaign ~/comm/array
run_CICERO phase3.txt --phase 3 --campaign ~/comm/array
```

## 3. Recipes

```bash
# fits and clusters (clustering chosen per CCD)
run_CICERO images.txt
run_CICERO images.txt -o ~/results -j 4               # elsewhere, 4 images at a time
run_CICERO images.txt --overwrite                     # replace an earlier CICERO_images/

# fits only, no cluster files (much faster)
run_CICERO images.txt --no-clusters

# gain-corrected energies: measure g(n), write corrected cluster files too
run_CICERO images.txt --gain-correction               # one curve per module (pooled)
run_CICERO images.txt --gain-correction both          # pooled and per image

# histograms with automatically chosen binning: pixel charge (e-) and cluster energy (keV) in given ranges
run_CICERO images.txt --hist pixels:-1:5 --hist clusters:5:7 --hist clusters:13:30

# Fe-55: the group's composite (K-alpha / K-beta fits front and back per CCD, CTI, plots)
run_CICERO images.txt --gain-correction --composite --module-list modules.csv
run_CICERO images.txt --composite --image-number 5    # file names without Image_<N>

# CCDs whose electron comb cannot be measured (e.g. ultra-low dark current): give the gain
run_CICERO l2.txt --gain 1.3
run_CICERO l2.txt --gain EXT1=1.3,EXT2=1.3,EXT3=1.3,EXT4=0.82
run_CICERO l2.txt --gain-file gains.json              # or an earlier run's native_summary.json

# one clusterer on every CCD instead of the automatic choice
run_CICERO images.txt --clusterer agmx
run_CICERO images.txt --clusterer threshold --thresholds 2.5,9.5

# continuous readout: join consecutive images row by row before clustering
run_CICERO images.txt --stitch time

# raw DAQ data
run_CICERO traces.txt                                 # L0 traces / PSD traces -> "Traces and noise spectra", packet/, L0/
run_CICERO l1.txt --l1-skips 1,10,100,1000            # L1 images -> one FITS per number of skips -> processed

# commissioning phases: the options of each phase switched on (options you give win); see docs/COMMISSIONING_PLAN.md
run_CICERO phase1.txt --phase 1 --campaign ~/comm/array --module-list modules.csv   # traces, PSD traces and images together
run_CICERO dark.txt --phase 2 --campaign ~/comm/array
run_CICERO scan.txt --phase 3 --campaign ~/comm/array

# commissioning studies (shown on the module's tabs and the campaign's Studies tab)
run_CICERO imgs.txt --tracks                          # zoom-ins on clusters, widths vs the diffusion limit
run_CICERO led.txt --illumination                     # LED / hot wire: uniformity, photon-transfer gain
run_CICERO synchro.txt --correlated-noise             # noise correlation between channels and modules
run_CICERO synchro.txt --array-noise                  # the whole array: every channel against every other (also L1)
run_CICERO avg_and_var.txt --skip-variance            # skip variance vs NDCMPRE (avg_ and var_ images)
run_CICERO scan.txt --scan auto                       # numbers vs every header value that changes (or KEY, or time)

# commissioning tools
run_CICERO packet.txt --packet --module-list modules.csv   # packet reports only (no fits, no clusters, no --phase)
run_CICERO series.txt --dc-series --dc-limit 0.01 --no-clusters
run_CICERO images.txt --defect-map --no-clusters
run_CICERO sr.txt --sr --no-clusters

# a data folder: searched with its subfolders; --dry-run shows what it finds and does nothing
run_CICERO /data/2026-12-14_run3/ --phase 1 --campaign ~/comm/LSM2026 --dry-run
run_CICERO /data/2026-12-14_run3/ --phase 1 --campaign ~/comm/LSM2026

# move data to another phase: give it again with that --phase (only what the phase adds is computed)
run_CICERO trace_2x5x100_ch1_101_20261215_220300_2.RJ45ADCDATA1 --phase 2 --campaign ~/comm/LSM2026

# take data out of a campaign: first shows what matches; --yes deletes its results (never the data files)
run_CICERO --campaign ~/comm/LSM2026 --remove '*Image_5*'
run_CICERO --campaign ~/comm/LSM2026 --remove /data/2026-12-14_run3/ --yes
run_CICERO /data/2026-12-14_run3/ --phase 1 --restore --campaign ~/comm/LSM2026    # take removed files again

# your own analysis on a phase's data (kept by the campaign, run again when the phase gets data)
run_CICERO --campaign ~/comm/LSM2026 --analysis analyses/example_noise_vs_time.py --phase 1
run_CICERO --campaign ~/comm/LSM2026 --drop-analysis example_noise_vs_time

# campaigns: data arriving packet by packet into one folder
run_CICERO day1.txt --phase 1 --campaign ~/comm/LSM2026 --module-list modules.csv
run_CICERO day2.txt --phase 1 --campaign ~/comm/LSM2026              # new files only
run_CICERO series_day3.txt --phase 2 --campaign ~/comm/LSM2026       # new images only
run_CICERO retest.txt --phase 1 --dataset retest --campaign ~/comm/LSM2026
run_CICERO any.txt --campaign ~/comm/LSM2026 --criteria limits.json  # new limits: everything re-judged, no new fits
run_CICERO --campaign ~/comm/LSM2026                                 # open a campaign (and save reviews) elsewhere
```

Tools can be combined in one run (e.g. `--dc-series --defect-map --sr`), except `--packet`, which makes only the
packet reports. Everything works with or without `--campaign`.

## 4. All options

### General

| option | default | what it does |
|---|---|---|
| `-o DIR`, `--parent DIR` | current folder | where `CICERO_<name>/` is made |
| `-j N`, `--jobs N` | 2 | images processed at the same time (one process each) |
| `--overwrite` | off | replace an existing `CICERO_<name>/` (not with `--campaign`) |
| `--env NAME` | `$CICERO_ENV`, else `damic` | conda environment to run in |
| `-h`, `-h -v` | | the flags; the full guide |

### Clustering and calibration

| option | default | what it does |
|---|---|---|
| `--clusterer auto\|agmx\|threshold` | `auto` | `auto`: one chain per CCD (A_GMX, Bayesian few-electron finder, crowded mode, 'unmodelled', threshold); `agmx` / `threshold`: that clusterer everywhere |
| `--thresholds auto\|sigma0\|PIX,SEED` | `auto` | threshold clusterer: from the dark charge (auto), panaSKImg's 10 / 30 sigma0, or pixel and seed thresholds in electrons |
| `--no-clusters` | off | fits only, no cluster files |
| `--gain G` or `EXT1=G1,...` | | gain [ADU/e-] for CCDs without a measurable comb (flagged) |
| `--gain-file JSON` | | gains: `{EXTn: G}`, `{acm: {EXTn: G}}` or a `native_summary.json` |
| `--skip-start K` | 0 | skip-resolved raw files: first skip used in the average |
| `--tune` | off | per CCD: pedestal method and fit window chosen by the smallest fit error |
| `--autoconfig-args "ARGS"` | | extra geometry / measurement settings, quoted, e.g. `"--ccd-cols 6200"` |
| `--stitch time\|order` | off | join consecutive images of one setting row by row (by DATEINI / DATEEND, or list order) |
| `--stitch-gap S` | 5 | `--stitch time`: largest gap [s] between images |

### Gain vs charge, g(n)

| option | default | what it does |
|---|---|---|
| `--gain-correction [pooled\|per-image\|both]` | off (`pooled` if given alone) | measure g(n) and write corrected cluster files (`root_gaincorr/`, `root_gaincorr_per_image/`) |
| `--gain-model smooth\|interpolated\|broken\|linear` | `smooth` | form of g(n) |
| `--gain-combine incoherent\|coherent` | `incoherent` | several images of a module: comb powers added, or pixels pooled |
| `--gain-memory off\|auto` | `off` | remove the horizontal readout memory before measuring g(n) |
| `--gain-periods auto\|off` | `auto` | a curve per gain period where a module's gain steps by > 1 % |
| `--gain-anchor comb\|fit` | `comb` | low-charge gain from the comb, or each image's fitted gain |
| `--temperature K` | `$COMM_TEMPERATURE_K`, else 130 | CCD temperature for the energy per electron, epsilon(T) |

### Histograms

| option | default | what it does |
|---|---|---|
| `--hist pixels:LO:HI` | | pixel charge of each CCD's active area, LO..HI electrons (repeat for several ranges) |
| `--hist clusters:LO:HI` | | cluster energy, LO..HI keV (the g(n)-corrected energies with `--gain-correction`) |

The binning is chosen per image, CCD and range, and written in each output:
- **comb** (pixel charge on a CCD whose electron peaks are resolved): an odd number of bins per electron (1, 3, 5, 9,
  15 or 45), so a bin is centred on every whole electron; the range is widened to the half-integers around LO and HI.
  The number is chosen by Knuth's rule (the most probable piecewise-constant density).
- **knuth** (everything else): equal-width bins over LO..HI, their number chosen by Knuth's rule (up to 1000).

Output in `hist/`: `<image>_EXT<n>_<pixels|clusters>_<LO>-<HI>.csv` (a minus sign written as `m`; low edge, high edge, count; the binning in the
header lines) and a PNG of each, shown on the image pages and the module's Clusters & gain tab. Pixel
charge uses the linear gain (no g(n)); for large charges use cluster energies. Histograms are per image; images
already in a campaign get them with `--reprocess`. Not with `--packet`.

### Fe-55 composite and module names

| option | default | what it does |
|---|---|---|
| `--composite` | off | run the Fe-55 composite macro per image type and module (needs cluster files) |
| `--composite-macro PATH` | `$MAKECOMPOSITE_MACRO`, else `commissioning/lsm_composite/...` | another version of the macro |
| `--image-number N` | `Image_<N>` from the name | image type for the macro |
| `--module ACM=NAME` | | module name of an ACM (repeat for several) |
| `--module-list FILE` | | module names per ACM or CCD (format in section 6); kept in a campaign |

Module names come from `--module-list`, `--module`, a `..._DMa_DMb_DMc_...` data folder name, else `ACM<id>`.

### Raw data and commissioning tools

| option | default | what it does |
|---|---|---|
| `--l1-skips auto\|N,N,...` | `auto` (1, 2, 5, 10, ... and all) | level-1 images: one FITS image per number of skips |
| `--l1-skip-first K` | 0 | level-1 images: leave out the first K skips of every pixel |
| `--l1-cds auto\|standard\|cts` | `auto` | level-1 per-skip value: P - S (standard CDS) or (P_k + P_k+1)/2 - S (cts: resetless readout, correlated triple sampling); auto uses the one whose averaged pixels spread less (logged) |
| `--l0-no-html` | off | level-0 traces: no interactive viewer in `L0/` |
| `--packet` | off | the list is a commissioning packet: one report per module (`packet/`) from its traces, PSD traces and images; no fits, no clustering, no `--phase`. Traces and PSD traces get their pages without it too |
| `--dc-series` | off | dark current over the series (`dc_series/`) |
| `--dc-limit E` | | with `--dc-series`: flag CCDs above E e-/pix/day |
| `--defect-map` | off | median composites and defects per module and image size (`defects/`) |
| `--defect-sigma N` | 5 | hot / cold pixels at N × the local spread |
| `--sr` | off | serial-register images: streaks along a read (`sr/`) |
| `--sr-threshold N` | 4 | with `--sr`: N × noise |
| `--sr-min-length PIX` | 3 | with `--sr`: shortest streak |

### Commissioning phases

| option | switches on |
|---|---|
| every phase | `--clusterer agmx --gain-correction --composite --defect-map`: A_GMX clusters, g(n)-corrected cluster files, the Fe-55 composite on them, the defect maps (median composite images) |
| `--phase 1` | basic tests of the modules (level-0 traces, PSD traces, first images): + `--tracks 8 --correlated-noise --skip-variance --scan auto` |
| `--phase 2` | dark current: + `--dc-series --scan time` |
| `--phase 3` | optimisation for the science run: + `--scan auto --tracks 8` |

Options given on the command line win over the phase's (e.g. `--clusterer auto`). Not applied with `--packet`; with
`--no-clusters` the cluster steps are left out. Steps that need their own data are separate flags: `--illumination`
(LED / hot-wire images), `--sr` (serial-register images, Phase 2).

**The phase belongs to the data.** Each input keeps the phase it was last given with, on a page per phase and module
(`modules/<module>_phase<N>.html`).
- **Moving data:** giving an input again with another `--phase` moves it. Nothing is fitted again; only what the new
  phase adds is computed, such as the dark-current series for Phase 2.
- **Without `--phase`:**
  - no options are switched on;
  - a new image goes to **Other** (its own tab);
  - a new trace or PSD trace goes to Phase 1;
  - an input already in the campaign keeps its phase.

**Traces and PSD traces:** "Traces and noise spectra" on each phase page gives, per extension, the number of traces,
the PSD noise σ (raw and after CDS) and the verdict, and links to the interactive trace view and noise spectrum
(`packet/`; another phase's traces are in `packet/phase<N>/`). The Noise tab shows every phase. A module with only
traces so far gets its phase page too.

### Extra analyses (`--analysis`)

```python
"""Title shown on the pages."""
def analyse(inputs, out_dir):
    # inputs: one dict per input of the phase: path, name, kind ('image', 'trace', 'psd', 'L1', 'var'), phase,
    #   module, acm, added; images also stem, meta (FITS header), ccds {EXTn: {gain, noise_e, dc_e, dc_masked_e, ...}}
    # out_dir: empty folder for PNG / CSV files; <module>_*.png shows only on that module's pages
    return dict(text=["..."], table=dict(head=["a", "b"], rows=[[1, 2]]))    # or a list of lines, or nothing
```

`--analysis FILE.py --phase N` runs it on all of the campaign's Phase N data; without `--phase` it runs on every
input.
- **Kept by the campaign:** the campaign keeps a copy (`DIR/analyses/<name>.py`) and runs it again whenever a run
  brings data of its phase, or data are removed.
- **Where the results show up:** on the Phase N page (on the module summary without a phase) and on the campaign's
  Studies tab.
- **If it fails:** the error is shown on the page, with the traceback in `logs/analysis_<name>.log`.
- **Example:** [analyses/example_noise_vs_time.py](analyses/example_noise_vs_time.py). Traces and PSD traces always belong to **Phase 1**. On the Phase 1 page and the Noise tab, "Traces and
noise spectra" gives per extension the number of traces, the PSD noise σ (raw and after CDS) and the verdict, and
links to the interactive trace view and noise spectrum (`packet/`). A module with only traces so far gets a Phase 1
page too.

### Dark-current fits (always)

Every image and CCD gets two fits of its pixel-charge histogram (Gaussian electron peaks with Poisson weights):
**all pixels** (every active pixel) and **clusters removed** (the pixels of every cluster of >= 3 e- and a 1-pixel halo left out,
gain held; without cluster files, the pixels above 3 e-). The difference is the charge of the events and their faint
tails. Both are in `summary.txt`, `fit_quality.csv` (`dc`, `dc_masked`, `chi2ndf_masked`, `masked_pct`), the
pages, and as PDFs (`*_FitDarkCurrentProcess_DCfit_EXTn.pdf`, `*_DCfit_masked_EXTn.pdf`).

Each module's **Dark current** tab (`modules/<module>_dc.html`) puts every image's extensions next to each other
(clusters removed filled, all pixels open), in three units: per recorded pixel, per unbinned pixel (/ NPBIN x NSBIN) or
the rate per unbinned pixel per day (also / (exposure + readout / 2)); a table with the spread between the extensions,
the trends, and every fit. The phase pages do the same per dataset: each extension's dark current, the pixel-charge
histograms of all extensions overlaid (clusters removed or all pixels), a table, and the trends within the dataset; with several
datasets, a chart compares them in the same three units (plain divisions, so charge that does not grow with binning
or time, e.g. serial register or readout, stays in the number). CCDs whose electron peaks are not resolved (e.g.
1-skip images) have no measured dark current: "n/r" in the charts and tables.

The fit plots (`dc_fits/`, on the image and phase pages) are drawn as Fig. 22 of the serial-register note: the pixels,
the Poisson ⊗ Gaussian fit and its one-electron term, with λ, σ and the number of pixels. **Dark charge along the
serial register** (image page; per dataset on the phase pages): the clusters-removed pixels in bands of columns, λ of
each band from the Poisson ⊗ Gaussian with the zero-peak position, noise and gain of the whole-CCD fit held, and a
straight line through the bands: λ₀ at the output and the slope (charge made in the register while the pixels ahead
are read grows with the distance from the output; R = slope / t_pix, t_pix = readout time / recorded pixels). Only
for CCDs with resolved peaks (noise < 0.35 e-).

### Phase summaries (`--export-summary`)

For every module and phase, the phase page `modules/<m>_phase<N>.html` lists the steps of the commissioning plan: the data
found for each step (matched by size, binning, number of skips and exposure; e.g. Phase 2 \"SR measurement 100×5\"
takes the images binned 100×5 with >= 100 skips) and its key number, one row per step. Unfolded, a step shows its
datasets, fits, plots and links (image pages, interactive traces, topic tabs) and its check: choose
✔ approved (YES), ▲ concern or ✖ rejected (NO) and comment. On Phase 1 the table of the basic-test script
(`commissioning_basictest.py`): the single-skip resolution in ADU of the 1-skip image, in e- with the gain of the image
with resolved peaks closest to 500 skips, and that image's calibration and resolution. `campaign/phase<N>_summary.html`
shows which steps have data and which are checked for every module.

Every run writes `summaries/phase<N>/Summary_<ACM>_<module>_phase<N>.txt` in the layout of the basic-test summary,
with the checks and every comment of the phase (also those on the phase, image and trace pages). **Export PDF** (the full image header once at the start; for each dataset a page with the four extensions' pixel-charge fits on separate axes (dark current λ, noise σ; with only the zero peak resolved, its Gaussian and σ) and a page with a still of the four images and only the header values that differ; then the traces and the PSDs of the four extensions, the phase's noise, and the checks and every comment; the browser's Save as PDF; the text size follows **A− / A+** at the top right of every page) and **Export summary** (.txt)
on the page downloads the text with the comments added since; `run_CICERO --campaign DIR --export-summary [--phase N]`
writes it again and adds the same PDF (printed with Chrome / Chromium when one is installed; otherwise a plainer PDF of the text and the fits).

### Commissioning studies

Each works on the images processed in the run, writes its own folder (plots, a CSV, `study.json`) and is reported in
`summary.txt`. The results are on the module's tabs (Clusters & gain, Noise), on the phase pages, and, with their
tables, on the campaign's Studies tab (`campaign/studies.html`). Not with `--packet`. Step by step for the commissioning phases:
[docs/COMMISSIONING_PLAN.md](docs/COMMISSIONING_PLAN.md).

| option | output | what it does |
|---|---|---|
| `--tracks [N]` | `tracks/` | zoom-ins on up to N (default 8) clusters per kind (brightest, tracks, x-rays, random) per image and CCD (on the image pages and the Clusters & gain tab; click for a large view with pixel values); cluster width vs energy against the diffusion limit (1.52 px, unbinned) |
| `--illumination` | `illumination/` | LED / hot wire: mean level and uniformity per CCD (blocks), the array map, photon-transfer gain; `gains_ptc.json` for `--gain-file` |
| `--correlated-noise` | `correlated_noise/` | images read at the same time (start within 10 s, same size) and each image's own channels: pixel-noise correlation (charge masked) and row-to-row baseline-change correlation for every pair; slow drifts given apart |
| `--array-noise` | `array_noise/` | every channel of the array against every other, for modules read at the same time (one ACM per module, shared clock), added over all readouts; averaged images (`avg_*`) and level-1 skips (`l1_*`). See below |
| `--skip-variance` | `skip_variance/` | var_ images (put their avg_ images in the same list): what they hold (variance or std, from the avg_ image's noise), skip variance vs NDCMPRE; with level-1 data the curve from every skip |
| `--scan KEY[,KEY]\|auto\|time` | `scan/` | every CCD's noise, gain, dark charge, pedestal level, CTI, serial-register dark charge, events vs header values (auto: all that change) or time (drifts) |

### Array noise and crosstalk (`--array-noise`)

For modules read out at the same time (one ACM per module, all on one clock): pixel k, and in level 1 skip s of pixel
k, of every channel was read at the same moment, so every channel can be compared with every other (26 modules x 4
CCDs = 104 channels). Give the averaged images and, if you have them, the level-1 files of the same readouts; more
readouts make weak effects visible. Channels without a CCD are left out. One image geometry per run.

```bash
run_CICERO synchro.txt --array-noise                         # in a run (gains: the pipeline's fits)
python commissioning/array_noise.py OUT data/ [--gains g.json] # standalone (gains measured from the images)
```

| result | file | what it tells |
|---|---|---|
| noise correlation | `avg_correlation.png`, `avg_pixel_corr*.csv`, `avg_baseline_corr.csv` | how much the noise of two channels moves together (pixel by pixel; within rows only; row-to-row baselines). The uncertainty comes from comparing *different* readouts, where nothing can correlate |
| shared noise sources | `avg_modes.png` | each shared source is a pattern over the array (all channels: grounding / cryocooler; a few modules: a board, a supply); per channel the share of its noise that is shared |
| module groups, noisy ACMs | `avg_modules.png`, `avg_modules.csv` | modules that share noise beyond the array-wide level (compare with the crate / supply / feedthrough layout; a group inside a group shows at a higher threshold); ACMs whose own CCDs share extra noise |
| common-mode subtraction | `avg_channels.csv`, `l1_noise_vs_skips.png` | each channel's noise after subtracting its module's other CCDs, and the least possible with all other channels |
| pickup lines | `avg_spectra.png`, `*_lines.csv` | frequencies (cycles per pixel / skip, Hz) at which modules are coherent, and which modules |
| clock alignment | `*_alignment.png`, `*_alignment.csv` | a module read out of step with the others (in pixels; in skips from level 1) |
| crosstalk | `avg_crosstalk.png`, `avg_crosstalk.csv` | every ordered pair, also between modules: victim shift against source charge (e- per e-, same and next pixel) and the victim's pixels below the 0 e- peak where the source has charge. Flagged only when it holds with any half-image left out (one readout finds the strong pairs; the rest stay in the CSV as candidates) |
| negative tails, coincidences | `avg_channels.png`, `avg_coincidences.png`, `avg_pairs.csv` | channels with too many pixels below the 0 e- peak; few-electron pixels (and pixels below zero) in two channels at the same time, against chance: fake events from correlated noise or crosstalk |
| level 1 | `l1_correlation.png`, `l1_noise_vs_skips.png`, `l1_*.csv` | the same from every skip (the pixel's charge drops out, nothing is masked): a correlation that grows with the number of skips averaged is slow common noise that averaging does not remove |

The 0 e- peak measures need resolved peaks at low occupancy; for other CCDs they are left out (listed in
`summary.json`). Test it on a simulated array with known effects:
`python commissioning/sim_array.py SIM; python commissioning/array_noise.py RES SIM; python commissioning/sim_array.py SIM --check RES`.

### Campaigns and reviews

| option | default | what it does |
|---|---|---|
| `--campaign DIR` | off | add the inputs to campaign folder DIR (made on first use); only new or changed inputs are processed |
| `--criteria FILE` | `commissioning/criteria_default.json` | pass / warn / fail limits; replacing them re-judges everything without new fits |
| `--reprocess` | off | process the given inputs again |
| `--refresh-all` | off | rebuild every tool's results, not only this run's |
| `--dry-run` | off | show what INPUT holds (a folder with its subfolders), what is new to the campaign and its phase; process nothing |
| `--remove TARGET ...` | | take inputs out of the campaign: a file, a folder (also one no longer on disk), a `.txt` list, or a pattern on the name or path (`'*Image_5*'`); lists them, and with `--yes` deletes their results (records, cluster files, plots, pages, L0 / L1 products) and makes the pages again; the defect-map groups they were in are made again from their other images. The data files are never touched. Fe-55 composites and g(n) curves made with them stay until those are run again |
| `--yes` | off | with `--remove`: do it |
| `--export-summary` | off | the phase summaries as text and PDF (`summaries/phase<N>/`), with the comments as they are now; only `--phase N`, else every phase; also without INPUT |
| `--restore` | off | take inputs removed earlier again (they are left out otherwise, also when their folder is given) |
| `--analysis FILE.py` | | an extra analysis (below); repeat for several; also without INPUT |
| `--drop-analysis NAME` | | take an extra analysis and its results out of the campaign |
| `--dataset NAME` | default data set | a module measured more than once (e.g. after a repair): its own reports per data set; the newest gives the verdict |
| `--reviews FILE ...` | | merge review files downloaded from the pages into `DIR/reviews.js` |
| `--no-review-helper` | off | do not start the local helper through which pages save reviews |
| `--port PORT` | 8765 | first port the review helper tries |

Reviews can also be added from the command line:

```bash
python commissioning/reviews.py DIR --add --reviewer NAME --status concern --module DM03 --ext EXT2 --comment "..."
```

## 5. Environment variables

| variable | what it sets |
|---|---|
| `CICERO_ENV` | the conda environment (as `--env`) |
| `MAKECOMPOSITE_MACRO` | the composite macro (as `--composite-macro`) |
| `COMM_TEMPERATURE_K` | CCD temperature for epsilon(T) (as `--temperature`) |

A_GMX also reads expert switches (`AGMX_CROWDED`, `AGMX_CROWDED_SHAPES`, `AGMX_LINK_STD`, `AGMX_XSAT`, `AGMX_XSAT_STD`,
`AGMX_PHYS_FIXES`, `AGMX_PIX_EXACT`, `AGMX_NUMBA`). Their defaults are the validated settings; change them only to
compare with earlier behaviour.

## 6. Files

**Module list** (`--module-list`): one line per ACM, or per CCD; comma, tab or space separated:

```
# ACM, module[, EXT<n> or CCD name]
101, DM24
103, PA03, EXT2
```

**Output folder** (`CICERO_<name>/` or the campaign folder):

| file | content |
|---|---|
| `index.html` | home: a box per module and extension -> `modules/` (module, phase and topic pages) -> `image/` (image pages) |
| `campaign/` | every CCD with every number: grid, needs attention, distributions, the full table (CSV), studies, criteria |
| `summary.txt` | the fits per CCD, the clustering chain of every CCD and why, verdicts, every run, as text |
| `packet/`, `dc_series/`, `defects/`, `sr/` | each tool's interactive module reports (opened from the module's pages; each links back) |
| `root/` | cluster files, one per CCD (`panaSKImg_clustersRec_<image>_ext<n>.root`); `root_files.txt` lists them |
| `root_gaincorr*/`, `gain_vs_charge/` | with `--gain-correction` |
| `hist/` | with `--hist` |
| `tracks/`, `illumination/`, `correlated_noise/`, `array_noise/`, `skip_variance/`, `scan/` | with the study of the same name: plots, CSV, `study.json` (shown on the pages) |
| `dc_fits/` | always: every image and CCD's dark-current fit with all pixels and with the clusters removed (shown on the pages) |
| `summaries/` | always: `phase<N>/Summary_<ACM>_<module>_phase<N>.txt` (+ `.pdf` with `--export-summary`) |
| `composite*/` | with `--composite` (`Fe_55_Analysis_Plots/<module>/...`, `energy_summary.csv`) |
| `fit_quality.csv` | gain, noise, dark current per CCD, errors scaled by sqrt(chi2/ndf) |
| `native_summary.json` | everything per image and CCD |
| `characterisation/<image>.json` | the front end's record per image and CCD |
| `plots/` | fit and pedestal plots (`*_DCfit_EXTn.pdf`, `*_DCfit_masked_EXTn.pdf`, `*_Baseline_EXTn.pdf`, `*_Sigma_EXTn.pdf`) |
| `image/data/` | the pictures of each CCD for the image pages' viewer |
| `L0/`, `L1/`, `compressed/` | raw-data products |
| `analyses/` | the extra analysis scripts (a copy each) and their results |
| `reviews.js`, `reviews.csv`, `reviews.txt` | the reviews written on the pages |
| `campaign.json`, `criteria.json`, `records/`, `modules.csv` | the campaign's ledger, limits, kept results, module list |
| `logs/` | failures and composite output |

The pages work offline. To share results, copy or zip the whole folder. A campaign started with an older CICERO
version gets these pages on its next run; the pages of the older layout (`overview.html`, `legacy/`, the tools'
`index.html`) are deleted then.

## 7. Tests

```bash
python -m unittest discover -s tests      # from the CICERO folder
```
