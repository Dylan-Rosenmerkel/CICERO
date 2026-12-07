# Decay-sequence searches (`run_sequences`, `sequences/`)

Same-place, delayed decay pairs in skipper CCDs, following DAMIC 2015 (JINST 10 P08014, sec. 3-4), for any data-set
size and any row/column binning: 32Si→32P, 210Pb→210Bi (bulk and surface), 210Bi→210Po (beta then alpha).
Branch `decay-sequences` (not committed yet).

## Use

```bash
# cluster files (CICERO / superWADERs root/) -> compact store (a few chunk files, any size)
run_sequences build  OUT_6152_OR_CAMPAIGN_DIR -o STORE --npbin 100 [--nsbin 1]
run_sequences build  RAW_FOLDER_OR_LIST -o STORE --raw -j 4          # runs run_CICERO on local /tmp first; binning from headers
# search (quality cuts per CCD-week, optional split merging for continuous readout)
run_sequences search STORE -o OUT --chains si32,pb210,pb210_surface,bipo210 -R 100 --inject 400 [--continuous-readout]
# synthetic data sets with known rates, and closure (simulate + search + truth)
run_sequences simulate -o STORE --ccds 26 --days 365 --npbin 1 --nsbin 1 --bkg-rate 0.85 --si32 12.1 --pb210-surface 56
run_sequences closure  -o OUT --ccds 26 --days 365 ...
```
Run under `ionice -c3 nice -n 10 systemd-run --user --scope -p MemoryMax=16G` on Saturn; builds call `saturn_safety wait-ok`.

Outputs per chain: `<chain>_candidates.csv` (every candidate pair: CCD, times, positions, dt, end-point distance,
energies, **P_related**, likelihood ratio, local chance expectation `mu_local`, `p_chance_local`), `<chain>_summary.json`
(n, background B, efficiency, fitted signal S with 68/95 % intervals, significance Z, Feldman-Cousins counting interval,
rate with intervals in /kg-day or nBq/cm² per face), `<chain>_fit.png` (dt: data vs background vs background+signal;
P_related histogram).

## Method (sequences/)
| file | what |
|---|---|
| `store.py` | catalogues → chunked store (pixels kept above 1 keV); raw data via run_CICERO; binning per image (NPBIN/NSBIN) |
| `mc.py` | electron transport (ICRU-37 stopping power, Highland scattering; CSDA ranges within ~4 % of ESTAR), beta spectra with relativistic Fermi functions (Si32, P32, H3, Pb210 with IC, Bi210 shape-tuned), DAMIC-M diffusion, alpha clouds (plasma / bloom), saturation with serial-register spill, track library |
| `chains.py` | chain definitions (energy windows, half-life, time window, match distance, overlap, first-cluster width) |
| `search.py` | geodesic end points (bin sizes as weights), split merging, alpha selection (saturated streak or compact), bucketed pair finding, bin-centre distance in physical pixels (same bin = 0; alpha: distance to its footprint), background by moving the later clusters (per-first-cluster chance expectation mu_i), factorised likelihood (dt, d, E1, E2) and fit |
| `inject.py` | catalogue-level injection of decay series into any store (real timeline and background) → efficiency (incl. live time) and signal templates |
| `simulate.py` | synthetic data sets: N CCDs, days, image length, downtime, binning, saturation, background rate/spectrum, 32Si, bulk/surface 210Pb series (210Pb→210Bi→210Po), unsupported alphas, true decay times |
| `pipeline.py` | one chain end to end; CCD-week quality cuts |

## Validation so far (2026-12-02)
- Raw-image injection + CICERO on LBC (1,928 32Si pairs, 1,884 210Pb pairs): track reconstruction 99 %; this is what the
  catalogue-level injection assumes.
- Small simulated sets (4 CCDs, 60-120 d, boosted rates): 32Si 400 /kg-d injected → 404 (95 % 350-464) recovered,
  195/198 true pairs found, mean P_related 0.996 for true pairs; surface 210Pb recovered in 1x1 and 100x1 binning.
- Results: `~/data/Si32_search/closure/` (quick closure, overnight ensembles, closure_summary.md).

## Day 2 (2026-12-03)
- **Readout modes:** binning is read from the FITS headers (`build --images LISTS_OR_FOLDERS`); every
  (CCD, readout mode) is its own detector key `<ccd>|<npbin>x<nsbin>` (positions, background, saturation, efficiency).
  Day 1 forced 100-row binning on the LBC 1x1 run: 322 of 543 "32Si" candidates came from it (fake Z = 9.4).
- **Errors:** the efficiency's binomial error is added to the rate intervals; default injection 1500 series.
- **210Bi->210Po:** counted per alpha (an alpha can follow both its 210Pb and its 210Bi), efficiency from the full
  210Pb->210Bi->210Po series; alpha selection for any binning (saturation, or > 1 MeV with physical extent <= 80 px).
- **Joint fit** (`sequences/joint.py`, `run_sequences search ... --joint`): 32Si, bulk and surface 210Pb fitted together
  on the union candidate set. Mixed test (400 /kg-d 32Si, 150 /kg-d bulk, 1500 nBq surface): 346 (305-389), 168
  (136-201), 1555 (1350-1769); the single-chain fit had given 1047 for 32Si.

- **Joint fit status (afternoon):** not validated. 3 components: bulk 210Pb 1.4-1.8x in simulation and 16 /kg-d fitted
  with none injected in real LBC data; 2 components (no bulk): unbiased without bulk 210Pb, +15-20 % on both when bulk
  210Pb is present. Background constraint width (0-5 %) does not matter. **Single-chain fits are the primary result**
  (biased upward on mixtures -> conservative limits); the joint fit is opt-in (`--joint`, `--sequences ...,joint`).

- **Speed:** `sequences/fastpairs.py` (numba): pair search on a per-CCD grid index and geodesic end points; identical
  outputs to the reference (`search.find_pairs_py`, `search.endpoints_py`; `SEQUENCES_PURE=1` selects them), checked on
  simulated 1x1 / 100x1 / 10x10 and real LBC (~/data/Si32_search/speed/equiv.py). 26 CCDs x 10 d at 10x LBC background:
  510 s -> 18 s per chain.

- **Review fixes (2026-12-03 late):** analysis random streams salted (`default_rng([seed, salt])`): closures had
  replayed the simulation's draws (injected decays on top of simulated ones); injected clusters merge with a cluster
  within `SEQUENCES_MERGE_DIL` = 1 pixel (busy images: Image_6 raw/model 0.61 -> 0.93); 210Bi->210Po efficiency counted
  before the one-per-alpha step; alpha windows: 238U subtracts the back-surface 210Po leak (front face from bloomed
  alphas), 5.1-5.5 MeV window = 210Po + 222Rn + 228Th with a net bulk 210Po; tritium module `sequences/tritium.py`
  (`--tritium`, per-mode backgrounds, shared activity). The 2-component joint fit was tried after T4s (single-chain
  32Si 2.8x too high with surface 210Pb present) and also failed (below).

## Day 3 (2026-12-04): sequential design (the method used)
- **Order** (`pipeline.sequential`, used by `run_sequences search` and `run_CICERO --sequences`): 32Si first with
  E1 = 65-230 keV (above every 210Pb first deposit, so 210Pb pairs cannot enter; `si32_wide` keeps the DAMIC 2015
  5-230 keV window), then `pb210_surface` and `pb210` with the measured 32Si as a fixed component (`run_chain(subtract=)`:
  number and shape by injection at the measured rate, error propagated by refitting at rate +- error).
- **210Pb:** bulk and surface pairs are degenerate (bulk selection inside the surface one). `pb210_surface` is reported
  as surface-equivalent 210Pb; the same excess is also read as all-bulk (`as_if`, `run_chain(alt=)`); `pb210` (bulk)
  is an upper limit only.
- **Joint fit:** 3 and 2 components both fail closures -> `--joint` for development only.
- **Systematics:** `Chain.eps_model_sys` (response-model, from cross-model closures): 32Si 0.15 (the 65-230 keV
  efficiency differs 7-18 % between the two response models), surface 210Pb 0.05.
- **210Bi->210Po:** one-per-alpha tie rule (closest end point, then shortest delay, stable sort) identical for data
  and template (fixed 0.86 -> 0.98 at LBC-like background); rate from a counting fit (`search.CountModel`), shape model
  only for P_related; row-binned (NPBIN >= 50) efficiency calibration `rowbinned_eps_scale` = (0.92, 0.02) from 48
  simulated 100x1 data sets, cause not identified (`SEQUENCES_NO_ROWBIN_CAL=1` switches it off).
- **Validation:** ~/data/Si32_search/closure/final (inputs) -> make_validation_report.py -> validation_report.html
  (published). Known limit: at 10x LBC background (T3) 32Si is not covered (4.3 for 12.6, 95% 0-9.7).

## Open items (next)
1. Separate bulk / surface 210Pb (depth sigma_x, the 46.5 keV 210Pb line, finer dt; bipo210 as a constraint).
1b. Geant4/MCNP efficiency for the 65-230 keV 32Si window (largest systematic, 15 %); cause of the row-binned Bi->Po -8 %;
   high-background (T3) failure; per-CCD geometry option; same-image alpha-beta search; alpha-alpha closure.
2. Bin-dependent tuning of dmax / wmax / E windows (blind, Punzi), as done for LBC by hand (`tune`).
3. Depth (sigma_x, sigma_y unbinned) as a likelihood variable: bulk vs front vs back.
4. Speed: prepare() is still pandas-bound (per-cluster pixel look-ups); randomisations could run in parallel.
5. Campaign plug-in `analyses/decay_sequences.py` (run on every CICERO campaign).
6. Tests in `tests/` (closure on a tiny simulated set).
