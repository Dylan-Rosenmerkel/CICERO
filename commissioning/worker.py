"""One image -> its campaign record, in a worker process (run_CICERO: -j images at a time).

image_job((path, out_dir, process_image keyword arguments, options)) runs native_pipeline.process_image (fits,
clustering chain, cluster files as asked) and makes the record kept in the campaign (campaign.py), so that every
report can be written again later without fitting the image again:
    stem, path, acm, setting, meta      header (json-safe), ACM, image setting (skips, binning)
    summary                             the native summary without its arrays
    char                                the front end's record of the image (characterise.py), if any
    metrics, crosstalk                  ccd_metrics.image_metrics (baseline, columns, glow, saturation, crosstalk)
    fit_cards                           {ext number: the dark-current fit card of the pages (histogram, model, profiles)}
    packet                              options['packet']: {ext number: [fit card, viewer, log]} for the packet pages
    packet_numbers                      options['packet']: packet_report.image_numbers
    sr                                  options['sr'] = (threshold, min length): {ext: sr_images.image_part item}
    hist                                options['hist'] = [pixel range specs]: {ext: [histograms.pixel_part item]}
    tracks                              options['tracks'] = N: {ext: tracks.worker_part item} (zoom-ins)
    illum                               options['illum']: {ext: illumination.worker_part item} (LED blocks)
    geo                                 the image geometry (prescan, first overscan column / row)
    viewer                              {ext: image_view.worker_part item}: the picture of each CCD for the image page
    phase                               options['phase']: the commissioning phase the image was given with (--phase)
Returns (path, record or None, error text or None).
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SW = os.path.dirname(HERE)
for _d in ("commissioning", "clustering", "engine"):
    _d = os.path.join(SW, _d)
    if _d not in sys.path:
        sys.path.insert(0, _d)

ARRAYS = ("ps", "mu_row", "sig_row", "e_img")


def strip(s):
    """The native summary without arrays (also the per-output cluster tables)."""
    out = dict(s, ccds={})
    for e, c in s["ccds"].items():
        c = {k: v for k, v in c.items() if k not in ARRAYS}
        for k, v in list(c.items()):
            if isinstance(v, dict) and "table" in v:
                c[k] = {kk: vv for kk, vv in v.items() if kk not in ("table", "q_img")}
        out["ccds"][e] = c
    return out


def header(path):
    from astropy.io import fits
    import campaign as CA
    h = fits.getheader(path)
    return CA.jsonable({k: v for k, v in h.items() if k and k not in ("COMMENT", "HISTORY", "")
                        and isinstance(v, (str, int, float, bool))})


def make_record(path, s, kw, opts):
    import campaign as CA
    import ccd_metrics as CM
    import naming
    import native_pipeline as NP
    import packet_report as PR
    args = kw.get("autoconfig_args", ())
    meta = header(path)
    stem = s["stem"]
    acm = meta.get("ACMID") or naming.acm_id(stem)
    rec = dict(stem=stem, path=os.path.abspath(path), acm=int(acm) if acm else 0, meta=meta, setting=CA.setting_of(meta),
               summary=None, char=kw.get("characterisation"), version=getattr(NP, "VERSION", ""))
    img = NP.read_image(path, args)
    geo = img["geo"]
    # dark-current fit cards (and the packet viewer) from the arrays of this run
    try:
        per_ext, _ = PR.image_data(path, args, s)
    except Exception as e:                            # the record still holds everything else
        per_ext = {}
        rec["fit_cards_error"] = f"{type(e).__name__}: {e}"
    rec["fit_cards"] = {str(n): summ for n, (summ, _, _) in per_ext.items()}
    if opts.get("packet"):
        rec["packet"] = {str(n): [summ, view, log] for n, (summ, view, log) in per_ext.items()}
        rec["packet_numbers"] = {str(k): v for k, v in PR.image_numbers(s, meta).items()}
    gains = {e: c.get("gain") for e, c in s["ccds"].items() if "gain" in c}
    try:
        rec["metrics"], rec["crosstalk"] = CM.image_metrics(path, gains, (geo["n_cols_prescan"], geo["ccd_cols"], geo["first_overscan_row"]),
                                                          {e: bool(c.get("resolved")) for e, c in s["ccds"].items()})
    except Exception as e:
        rec["metrics"], rec["crosstalk"] = {}, {}
        rec["metrics_error"] = f"{type(e).__name__}: {e}"
    event_rates(rec["metrics"], s, geo)
    if opts.get("sr"):
        import sr_images as SR
        thr, ml = opts["sr"]
        rec["sr"] = SR.image_part(path, s, geo, meta, thr, ml, {n: summ for n, (summ, _, _) in per_ext.items()})
        rec["sr_settings"] = [thr, ml]
    rec["geo"] = {k: v for k, v in geo.items() if isinstance(v, (int, float, bool))}
    rec["phase"] = opts.get("phase")
    if opts.get("_out"):
        try:
            import image_view as IV
            rec["viewer"] = IV.worker_part(s, geo, stem, opts["_out"])
        except Exception as e:                        # the record still holds everything else
            rec["viewer_error"] = f"{type(e).__name__}: {e}"
    for key, mod, fn in (("tracks", "tracks", "worker_part"), ("illum", "illumination", "worker_part")):
        if opts.get(key):
            try:
                m_ = __import__(mod)
                rec[key] = m_.worker_part(s, opts[key]) if key == "tracks" else m_.worker_part(s, geo)
            except Exception as e:                    # the record still holds everything else
                rec[key + "_error"] = f"{type(e).__name__}: {e}"
    if opts.get("hist"):
        import histograms as H
        try:
            rec["hist"] = H.pixel_part(s, geo, opts["hist"])
        except Exception as e:                        # the record still holds everything else
            rec["hist_error"] = f"{type(e).__name__}: {e}"
    rec["summary"] = strip(s)
    return rec


def event_rates(metrics, s, geo):
    """events_per_mpix (clusters of the first cluster output per million active pixels) and event_rate_ratio (that over
    the median of the image's other CCDs, which are read at the same time): a CCD with far fewer events than its
    neighbours points to a missing clock or bias. Added to metrics in place."""
    import numpy as np
    rate = {}
    for e, c in s["ccds"].items():
        outs = [v for v in c.values() if isinstance(v, dict) and "n_clusters" in v]
        img = c.get("e_img")
        if not outs or img is None:
            continue
        rows = img.shape[0] - geo.get("id_row_start", 0) - max(img.shape[0] - geo.get("first_overscan_row", img.shape[0]), 0)
        n_act = max(rows, 1) * max(geo["ccd_cols"] - geo["n_cols_prescan"], 1)
        rate[e] = outs[0]["n_clusters"] / n_act * 1e6
    for e, r in rate.items():
        others = [v for k, v in rate.items() if k != e]
        m = metrics.setdefault(e, {})
        m["events_per_mpix"] = float(r)
        if others and np.median(others) > 0:
            m["event_rate_ratio"] = float(r / np.median(others))


def image_job(task):
    path, out, kw, opts = task
    import native_pipeline as NP
    s, err = NP._job((path, out, dict(kw, keep_arrays=True)))
    if err:
        return path, None, err
    try:
        return path, make_record(path, s, kw, dict(opts or {}, _out=out)), None
    except Exception as e:                            # the cluster files are written; the record failed
        return path, None, f"{path}: record: {type(e).__name__}: {e}\n{traceback.format_exc()}"
