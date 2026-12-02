# CICERO: efficiency notes (2026-11-12)

> Development notes, written while CICERO was developed inside the comm_scripts repository: paths such as `wip/`,
> `src/` and `utils/` refer to that repository, where the benchmarks and validation harnesses are kept.

## 2026-12-02: A_GMX, Bayes finder and CCD-parallel speed-ups (results unchanged)

Every change below gives the same bits as the code it replaces. The rule was checked against a copy of the committed
code. Every cluster field and pixel list matched, as did every ROOT branch and every record apart from timings, on:
- DM09 Image_5 (4 CCDs);
- Fe-55 DM28 Image_8 (4 CCDs, crowded mode);
- AMtest (4 CCDs, very crowded);
- binned 20x20 and 10x10;
- L2 103, real and with injected 2-10 e- events (1098 Bayes clusters);
- fewe auto / on;
- `AGMX_NUMBA=0`.

`tests/test_CICERO.py` (FastPathsIdentical) keeps the exact-match checks.

| change | where | what |
|---|---|---|
| no scipy.stats in the pixel null probability | `gmx.pix_null_logp` | same formulas; the read-noise terms depend on d and s only |
| blank simulations: null probabilities tabulated once | `gmx.count_threshold`, `null_logp_table`, `_group_stats(tab=)` | lam, s are the same in every blank |
| crowded mode: the first pass stops after the fit | `gmx.general_cluster(mix_only=)`, `crowded_shapes.shape_cluster` | its clusters were discarded |
| crossing split: all RANSAC pairs at once | `crowded._lines` | same pairs, order, tie-breaks |
| EM pass: erf per footprint row / column | `gmx._em_pass` | the exact pixel integral is separable |
| EM loop compiled (M-step, table inversion) | `gmx.em_loop` | ~20000 small EMs per crowded CCD |
| evaluate() compiled | `gmx.evaluate` | same entries in the same order |
| interp / ndtr bit-identical in numba | `clustering/exact_numba.py` | see below |
| neck test: own connected components | `crowded_shapes._components` | scipy's per-call checks dominated |
| Bayes: pooled-pass evidences reused in the worker | `finder.NB_CACHE`, `pipeline.process_group(keep_nb_cache=)`, `agmx_switch.apply(nb_cache=)`, `adaptive_cluster(fewe_cache=)`, `fewe_pool[n][4]` | keyed by a hash of all inputs |
| CCDs of an image in parallel | `native_pipeline.process_image(ccd_jobs=)`; `-j` of native_pipeline / run_CICERO | spare processes only: -j stays the number of working processes |

**Exactness.** numpy's interp and scipy's cephes ndtr are compiled with FMA contraction on arm64 macOS: a plain numba
port differs by 1 ulp in a few % of the values. exact_numba finds the variant that reproduces the library at import
(`INTERP_FMA`, `NDTR_FMA`); when neither does, gmx keeps the numpy / scipy code. erf / erfc are not mutually
recursive: recursion breaks numba's disk cache, which segfaults.

**Times per CCD (A_GMX):**

| image | before | after |
|---|---|---|
| DM09 | 9 s | 2.7 s |
| DM28 | 39 s | 11.5 s |
| AMtest EXT3 / EXT4 | 86 / 124 s | 24 / 41 s |
| L2 + injected events, Bayes catalogue stage | 11.0 s | 6.5 s |

**Whole pipeline, one image (native_pipeline):**

| image | before | after these changes | with `-j 4` (parallel CCDs) |
|---|---|---|---|
| DM09 | 45 s | 17 s | 6.9 s |
| DM28 | 177 s | 62 s | 21 s |

run_CICERO on DM09: 29 s with `-j 1`, 12 s with `-j 4`.

**Tried, not kept:**
- EM early stopping: never triggers with thousands of clouds.
- Compiled labelling of the blanks: no gain, because half of count_threshold is the random draws.
- Exact shortcuts in the Bayes evidence kernel: < 4 %.
- Threads over its sigma nodes: unbalanced, no gain.

**Threshold reuse across images: studied, NOT applied (it changes results).**
- Setup: count_threshold inputs of DM09 (3 images) and DM28 (6 images) x 4 CCDs. Fake rates measured on 2700 Mpix of
  fresh blanks.
- The original is noisy itself: changing only its seed changes 7.6 of 31 (DM09) and 91 of 1584 (DM28) few-electron
  clusters.
- The dark charge varies image to image (DM28: 0.09-1.1 e-/pix):
  - one threshold per run ('pooled') or the first image's is unsafe: 13.7 fakes / Mpix on DM09;
  - 'matched' grouping (median lam within 10 %) seldom groups, and saves ~10 %.
- 20 instead of 50 blanks per image:
  - clusters changed 6 (DM09) / 47 (DM28), within the seed noise;
  - fake rate 0.059 / 0.106 per Mpix (original 0.113 / 0.104);
  - count_threshold time -45 to -55 %.
  - But on small unbinned images (L2 100 x 500: F = 0.004 fakes per image, the threshold is the blanks' maximum) the
    fake rate went 0.33 -> 0.72 per Mpix. So a flat 20 was rejected.

**Applied (2026-12-02, changes results within the noise): `count_threshold(n_fast=20)`.**
- Rule: blanks = min(ceil(5 / F) within [10, 50], max(20, ceil(1 / F))). Large images use about 20 blanks and keep
  >= 1 expected fake in them; small images keep 50 and binned images keep 10, so their thresholds are unchanged.
- `n_fast=None` gives the earlier thresholds.
- Validated against 50 blanks on fresh blanks (2700 Mpix):

| data | blanks | fakes / Mpix | few-electron clusters changed (a seed change alone) |
|---|---|---|---|
| DM09, 12 CCD-images | 50 -> 21 | 0.104 -> 0.119 (75 -> 86 fakes, ~1.2 sigma) | 2 of 31 (6.3) |
| DM28, 24 CCD-images | 38 -> 20 | 0.097 -> 0.095 | 47 of 1584 (84) |
| L2 103, 32 CCD-images | 50 -> 50 | unchanged | 0 |

- A_GMX per CCD: DM09 2.7 -> 2.0 s, DM28 11.5 -> 11.0 s.
- Side finding (not changed): on small unbinned images the threshold is the maximum of the blanks, so the original
  is ~4x over its fake budget there (0.33 / Mpix against 0.08).

**2026-11-13: E1-E3 applied** after the check on real data (DM09 Image_5, Fe-55 DM28 Image_8, AMtest, single skip):
same cluster counts and total energies in every file, DM09 and single skip identical, a few cluster energies on
crowded CCDs moved by up to 9e-4 (relative); 10-45 % faster (docs/CICERO_plan_binned_crowded.md, section 0).
The text below is the record from before.

Found in the audit of 2026-11-12. **None of these changes is applied.** They are kept here, with the measurements,
until they have been checked on real data.

Profiled on synthetic images of 4 CCDs × 500 × 1300 with 4 cores. PyROOT was not available, so ROOT files were
written by a stand-in; all other code paths are the real ones.

## Where the time goes (3 images, one process)

| stage | time | notes |
|---|---|---|
| front end + run pooling | 38 s | Bayesian `prepare_run` 20 s, the pooling pre-pass's fits 15 s, characterisation 3 s |
| final pass | 272 s | A_GMX `background_map` (via `characterise.decide_ccd`) **166 s (61 %)**, A_GMX clustering 76 s, pedestal 9 s, cluster table 5 s |

Inside `background_map`:
- **`fit_comb`** (95 s): a Nelder-Mead comb fit on noisy rows, calling `scipy.stats.poisson.pmf` 550,000 times. The
  cost is the distribution object built on every call.
- **`smooth_local_linear`** (21 s): a pure-Python O(n²) LOWESS loop.
- **`truncated_poisson_mle`** with `stats.poisson.isf`: 18 s.

On a CCD with 1.5 e- read noise, `background_map` alone took 25 s, against about 5 s on an electron-counting CCD.

## Applied 2026-11-13: `docs/patches/CICERO_efficiency_E1-E3.patch`

Applied 2026-11-13 after checking on real data (docs/CICERO_plan_binned_crowded.md, section 0); the patch
is kept for reference.

| # | change | file | measured effect | outputs |
|---|---|---|---|---|
| E1 | Poisson pmf / isf as closed forms (`pois_pmf`, `pois_isf`): the formulas scipy evaluates, without the object overhead | `clustering/agent_methods.py` | part of the 2.8× below | pmf bit-identical; isf identical on 3000 λ values |
| E2 | LOWESS (`smooth_local_linear`) as five `np.correlate` passes instead of a Python loop over rows | `clustering/agent_methods.py` | 7.6 s → 0.003 s for a 3500-row CCD | equal to 6e-15 |
| E3 | no `background_map` when the read noise is ≥ 1 e-: A_GMX then takes the 'unmodelled' path on the read noise alone and never uses the map | `engine/characterise.py`, `clustering/adaptive.py` | 1.5 e- noise CCD: 25 s → 0.2 s | clusters identical; only the recorded background spread / λ change |

E1 + E2 together: `background_map` on an electron-counting CCD goes from 5.3 s to 1.9 s.

End to end (3 images, `-j 2`, `--sr`, with the former SR re-fit): 182 s → 121 s.

**Not bit-identical.** E2 changes the background map at the 1e-15 level.
- Cluster energies then differ by 1e-14 to 1e-9 (relative).
- On one crowded CCD, 2597 → 2595 clusters, with the total energy equal to 0.1 keV in 136,674 keV: a floating-point
  near-tie in a split.
- Before applying, compare a real run (DM09 Image_5, an Fe-55 Image_8) with `utils/compare_runs.py`, and accept the
  result as the new reference or add a tolerance.

**Already resolved (E4):** `--sr` fitted every image again. Since the campaign design, the SR part is computed in the
worker from the arrays of the main pass. This also removed an inconsistency: SR had run without the front end, so a
'quiet' CCD was missing from its output and a CCD without a comb got a different dark charge.

## Proposed, not prototyped (largest first)

| # | what | expected gain | risk |
|---|---|---|---|
| P1 | **A_GMX `count_threshold`** simulates 10-50 blank copies of every CCD to set the few-electron threshold (30-40 % of the remaining A_GMX time). Cache by (λ, s) bins across images of one run setting, or draw only the occupied pixels. | ~2-3 s per CCD | random draws change, so thresholds change statistically: needs validation |
| P2 | **Fits done twice.** The pooling pre-pass and the `--gain-correction` pre-pass run the full pedestal and fits, then the final pass does them again. Hand the pre-pass results (pedestal, fits, calibrated image) to the final pass. | ~1/3 of the non-clustering time per image | low |
| P3 | **Parallel CCDs** within an image. One big image (packet, full-frame 1-skip) is processed one CCD at a time. | up to 4× on single images | memory |
| P4 | **Gaussian row pedestal:** `least_squares` with a numerical Jacobian, ~1500 calls per image (~3 s). Use the analytic Jacobian, or one vectorised fit for all rows. | ~2-3 s per image | panaSKImg agreement must stay |
| P5 | **Repeated reads.** The worker reads the image again for `ccd_metrics` and `packet_report.image_data`; the defect map reads each image of a group about 5 times. Pass the arrays already in memory. | I/O on big files | low |
| P6 | **Bayesian `prepare_run`** runs the full finder even where every block later goes to A_GMX. | depends on the run | low |

## Campaign mode (since 2026-11-12): costs of an append

Each run processes only the new inputs, but rebuilds every page from the records. Measured on a synthetic campaign
(26 modules, 104 CCDs):

| run | time |
|---|---|
| 13 new images (packet of 13 modules) | 80 s |
| no new image, `--dc-series --defect-map` re-rendered (criteria changed) | 41 s |

Of the 41 s, about 38 s is `dc_report.pdf` (matplotlib, one page per CCD), written again on every run. The other pages
take seconds.

Proposals:
- **dc-series PDF:** write `dc_report.pdf` only when the series changed (a new image in the dark-current tool), or one
  PDF per module, written when that module changes.
- **Pages:** write module pages only for modules with new data. The overviews must always be rewritten.
- **Records:** loaded whole (gzip JSON). A campaign of thousands of images would want an index of the per-CCD
  numbers, so the overviews don't open every record.
- **Defect-map page size:** each `defects/<group>/defect_map.html` embeds the group script's PNG (~3.5 MB for a small
  240 × 568 image; the PNG also sits next to it) and the composite. A 26-module synthetic campaign had 294 MB of
  defect maps out of 357 MB. Linking the PNG instead of embedding it, and storing the composite view as 8-bit or
  float16, would make these pages several times smaller.
