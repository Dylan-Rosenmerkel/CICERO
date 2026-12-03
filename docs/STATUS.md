# CICERO: what has been checked, on which data, and what is still open (2026-11-30)

Ready for standard electron-counting images (Fe-55, muons, Am-241, unbinned or moderately binned) and for the
commissioning tools on L0 / L1 / averaged images. Few-electron, crowded, heavily binned and skip-resolved data run,
but parts of those chains are checked only on synthetic or injected data. The details are below; the plans behind
the open items are in [CICERO_plan_binned_crowded.md](CICERO_plan_binned_crowded.md).

## Checked

| part | data | result |
|---|---|---|
| engine vs panaSKImg (pedestal, gain / noise / DC fits, threshold clusters, ROOT format) | DM09 Image_5; board-103 skip-noise images (80 CCD-images); L2 surface run | same gain, noise and DC (median difference 0.00 %); same clusters with `--thresholds sigma0` |
| `--clusterer auto` = A_GMX | DM09 Image_5, 3 images, g(n) | identical to `--clusterer agmx` and to `run_WADERs --engine native --clusterer agmx`: 12/12 files, same clusters |
| Fe-55 energy scale | DM07 / DM27 / DM28 Image_8 (crowded mode) | K-alpha within 0.2-0.9 eV of A_GMX + g(n) once the eV per electron is matched (3.7486 vs 3.74) |
| energies vs truth | injections into every image type (physics audit 2026-11-14) | unbiased to <= 0.1 % for 1-60 keV at every depth, unbinned and binned; 'unmodelled' chain +0.7-1.3 % at 0.3-6 keV |
| g(n) (`--gain-correction`) | DM09, DM07/27/28, PD06 settings A/B/C; a fresh clone of only CICERO (2026-11-24) | curves per module and per image; corrected cluster files written |
| chain choice on other data | PD06 A/B/C, AMtest (Am-241), L2 ACM 103, real 10x10 and 20x20 binned images, single-skip, std images | every case runs; flooded CCDs -> threshold, noisy -> 'unmodelled', std images refused |
| binned images | DM09 binned in software (truth benchmark) | gain right in every shape; K-alpha within 7 eV up to 10x10; few-electron and X-ray efficiency at or near the oracle ceiling for every binning except 100x100 |
| Bayesian few-electron finder | events injected into real L2 noise; 90-image halo and boundary tests; real L2 ACM 103 | 58 of 64 injected events found (N exact); 0.9 % lost / 0.1-0.3 % double-counted at block boundaries; 0 events in the real L2 data (as expected) |
| crowded mode | L2 ACM 101 with injected tracks; Fe-55 Image_8 | muons' foreign charge 0.28 -> 0.085; Fe-55 K-alpha moves < 1 eV, ~8 % more front clusters kept |
| L0 traces and PSD traces | 2026-09-16 PA03 / DR03 | decoder checks agree; plots, trace viewer and the trace / PSD pages render; since 2026-11-24 every L0 input gets the commissioning trace / PSD pages (`packet/`), also without `--packet` |
| L1 -> FITS | synthetic unbinned file (round trip); real binned 20x20 file (2026-10-06) | exact round trip, noise 1/sqrt(N); 80/80 rows, levels match the DAQ's own image |
| commissioning tools | packet report (68 PA03 / DR03 files); DC series (DM24-26, 6 images over 19 h); defect maps (L2 surface run, DM26 Image_5) | pages build, numbers consistent; defect thresholds not yet tuned |
| campaigns | synthetic 26-module campaign | only new inputs processed; 9 injected faults flagged, no healthy CCD flagged |
| row overscan (2026-11-24) | DM07/27/28 Image_4 (1600 rows of a 1536-row CCD), Image_6 / Image_7 | rows read after the last CCD row (readout dark charge only) are no longer counted as active area |
| `--hist` (2026-11-24) | DM25 Image_5 (resolved, g(n)); DM21 Image_4 (1 skip) | bins centred on whole electrons; K-alpha at 5.893 keV; equal-width bins where not resolved |
| level-1 CTS / auto (2026-11-30) | synthetic resetless ramps; the real 2026-10-06 20x20 L1 file (standard readout) | CTS recovers the charge exactly under a linear ramp; auto picks CTS on a ramping baseline and standard on the real file (pixel spread 7.8 vs 20.3 ADU). No real resetless file yet |
| skip variance / NDCMPRE (2026-11-30) | synthetic L1 with a 4-skip transient; a synthetic var_ image | suggested NDCMPRE 5 for a 4-skip transient; what var_ holds is told from the avg_ image's noise. No real var_ image yet |
| `--tracks` (2026-11-30) | DM21-23 Image_5 synchro set, ACM 106 Image_3 to 7 | 288 zoom-ins; for X-rays the charge in the stamp matches the cluster energy (median 1.02) |
| `--correlated-noise` (2026-11-30) | DM21 / DM22 / DM23 Image_5 read at the same time | pixel noise correlated 6-12 % between CCDs of one module, 1-3 % between modules; row-to-row baseline changes ~0.06 |
| `--array-noise` (2026-12-03) | simulated synchronous arrays (`sim_array.py`: 26 modules x 4 CCDs, two seeds; 12 modules; averaged images and L1; injected global mode, noisy ACMs, a crate, a power line, a lagged module, 5 crosstalk pairs, coincident bursts, a glitching channel); real 2-module data (ACM 101 / 102, 2026-10-06) | 15/15 checks with 3 readouts: gains within 4 % (median 0.8 %), exactly the 5 crosstalk pairs (coefficients within 6 %, down to -2e-4), the line, the lag (1 pixel / 3 skips), the groups, the noisy ACMs, the bursts; one readout: the 3 strongest crosstalk pairs, no false ones. Real data: dead channels left out, gains as the pipeline's; the averaged image is high occupancy (noise correlations not measurable there), L1 shows slow common noise (6.7 x white at 1024 skips) and lines at 0.082 / 0.36 cycles/skip. No 26-module data yet |
| `--scan` (2026-11-30) | ACM 106 Image_3 / 4 / 5 / 6 / 7; DM21-23 synchro set | finds the changing keywords (e.g. NPBIN, NSBIN, NDCM, VTRANSF) and plots every CCD's numbers against them |
| masked / unmasked DC fits (2026-11-30) | DM21-23 Image_5 (Fe-55); synthetic dark charge with injected event tails | masked fit within 0.004 e-/pix of the true dark current where the unmasked is +60 % high; on Image_5 0.117 -> 0.086 e-/pix with 19-28 % of the pixels masked |
| `--phase 1/2/3`, gallery with g(n) (2026-11-30) | DM21-23 Image_5 with --gain-correction | Phase 1 options switched on; gallery energies g(n)-corrected (2.2 % above the linear gain, 2.5 % above 10 keV) |
| `--illumination` (2026-11-30) | synthetic photon-transfer points; runs on real (non-LED) images | PTC gain within 4 % of the true gain; no LED image yet |
| CTI first look, event-rate check (2026-11-30) | synthetic deferred charge; real images | 1 % deferred charge recovered; values on real underground data are small and noisy (few bright pixels) |

## Open

1. **Crowded cut:** core fill 0.10 decides crowded mode per CCD; PD06 sits at it, so CCDs of one setting can differ.
   A run-level decision with a band is planned.
2. **Muons in crowded images** are often cut at crossings (56 % keep >= 90 % of their charge in one cluster).
3. **Heavily binned, ultra-low background:** 100x100 at 1e-5 e-/pix is below the ceiling; the flooded rule on the real
   20x20 images gives ~340 clusters per CCD (not understood yet). Real binned images with an X-ray source are needed.
4. **Dark current below ~1e-5 e-/pix** cannot be measured from a couple of images (per-image fit floor ~1e-3); pooled
   over a run it is prior-dominated without dark electrons.
5. **CCDs without an electron comb** (e.g. L2 ACM 103): the gain must be given (`--gain`, `--gain-file`); it is
   flagged.
6. **Skip-resolved raw data:** tested on a synthetic file only; no per-skip veto of readout spikes yet.
7. **Asymmetric read-noise tails** (L2 EXT4): the empirical noise model exists but is off by default.
8. **High-noise images (single skip):** no matched-filter detection of diffuse low-energy deposits.
9. **Saturation and hot columns** are reported, not masked.
10. **Defect-map thresholds and the serial-register streak finder** are not tuned (no SR images yet).
11. **Bayesian events in real data:** none seen yet; the path is verified on injected events.
12. **Sibling gains** (a CCD's gain from its neighbours) are tested on constructed records only.
13. **Row overscan** is left out but not yet used as a measurement of the readout dark charge.

14. **No real data yet for:** resetless L1 files, var_ images, LED / hot-wire images, the Phase 2 binning and
    exposure runs, serial-register images (`--sr` is checked on synthetic images only), parameter scans.
15. **Assumptions to replace:** the CTI first look (deferred
    charge behind bright pixels), the correlated-noise flags (|pixel| > 0.05, |baseline change| > 0.5) and the
    event-rate limits (0.3 / 0.1 of the other CCDs) are placeholders.

## Data that would close items

Binned images of CCDs whose unbinned images exist, ideally with a source (3); crowded surface runs with known content
(1, 2); real skip-resolved L1 files with known events, e.g. an LED or source run (6); SR images (10); a dark-current
series with the group's limits; LED or high-DC images for gains of comb-less CCDs (5).
