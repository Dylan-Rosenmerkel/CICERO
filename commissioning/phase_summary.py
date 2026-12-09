"""Phase summaries: for every module and phase, the steps of the commissioning plan (slides "(CCD Array) Commissioning
Plan", P.P.) with the data CICERO found for each, its results, a "Normal? YES / NO" check with comments, and the
basic-test numbers of commissioning_basictest.py (single-skip resolution, calibration and resolution with many skips).

  modules/<module>_phase<N>.html           the phase page is the checklist: one row per step, unfolded it shows the
                                           step's data and plots and its check (site_pages.write_phase)
  campaign/phase<N>_summary.html           every module of the phase: which steps have data, which are checked
  summaries/phase<N>/Summary_<ACM>_<module>_phase<N>.txt   the summary as text, in the layout of the basic-test
                                           summary file, with every comment of the phase (written by every run; the
                                           page's Export button writes it with the comments added since)
  summaries/phase<N>/Summary_<ACM>_<module>_phase<N>.pdf   the text and the plots (run_CICERO --export-summary)

A check is a review of the step (target tool phase<N>, page "summary", tab <step>): approved = Normal: YES, concern or
rejected = NO.
"""
import datetime
import glob
import json
import os
import re

import site_pages as SP

# the steps of each phase: (key, label, what to look at, match(image entry) -> bool, or a data kind)
_bin = lambda im: (im["params"].get("npbin") or 1, im["params"].get("nsbin") or 1)
_nsk = lambda im: int(im["params"].get("ndcm") or 1)
_exp = lambda im: float(im["params"].get("exposure") or 0)
_l1 = lambda im: "/L1/" in (im.get("path") or "") or "_L1_" in im["stem"]


def _full(im):
    """the whole CCD read: rows x vertical binning cover its physical rows (PHYSROW; >= 90 %), so a full-array image
    is recognised whatever its exact size; without PHYSROW: >= 1000 rows read"""
    p = im["params"]
    nrow, phys = int(p.get("nrow") or 0), p.get("physrow")
    return nrow * _bin(im)[0] >= 0.9 * float(phys) if phys else nrow >= 1000


# Steps are recognised by the number of skips, the binning and the exposure (and full-array or not), not by the exact
# image size: the sizes in the labels are the plan's and may change

STEPS = {
    1: [("psd", "PSD (one module at a time)", "Traces and noise spectra → PSD tab", "psd"),
        ("trace", "Trace (one module at a time)", "Traces and noise spectra → Trace tab", "trace"),
        ("img1", "Nskip = 1, binning 1×1 (plan: 180×6300)", "the image page: noise, gain, hot columns, glow",
         lambda im: _nsk(im) == 1 and _bin(im) == (1, 1) and not _l1(im)),
        ("img500", "Nskip ≥ 100, binning ≥ 2×2 (plan: 25×630, 10×10, Nskip 500)", "the dataset on the phase page; fits",
         lambda im: _nsk(im) >= 100 and min(_bin(im)) >= 2 and not _l1(im)),
        ("l1", "L1 data with resetless readout (CTS)", "L1/: noise vs N skips", _l1),
        ("anomalies", "Anomalies: missing clocks / biases, hot pixels / columns / regions, CTI",
         "Defects tab; events vs the other CCDs (low: a missing clock or bias?)", lambda im: True),
        ("tracks", "Tracks in the CCDs look normal", "image pages: cluster zoom-ins; widths vs the diffusion limit",
         lambda im: bool(im["exts"]) and any((x.get("clusters") or 0) > 0 for x in im["exts"].values())),
        ("noise", "Electronic noise (grounding)", "Noise tab; correlated noise; --array-noise", "noise"),
        ("ser", "Single-electron resolution", "noise of the images with resolved peaks",
         lambda im: any(x.get("resolved") for x in im["exts"].values())),
        ("skipvar", "Skip variance: Nskip ≥ 100 with NDCMPRE = 3 / 5 / 10 / 15 (plan: 25×630, 10×10, Nskip 500)", "Noise tab: skip variance",
         lambda im: str(im["params"].get("ndcmpre") or 0) not in ("0", "") and _nsk(im) >= 100),
        ("hot", "Hot pixels / columns: full-array images, binning 1×1 (at least 6)", "Defects tab: composite image, defect maps",
         lambda im: _bin(im) == (1, 1) and _full(im)),
        ("led", "LED / hot wire: uniformity of the illumination", "run with --illumination; campaign Studies", None)],
    2: [("sr100x1", "SR measurement: continuous run, binning 100×1, Nskip ≥ 100 (plan: 16×6300, Nskip 500)",
         "Dark charge along the serial register; datasets compared",
         lambda im: _bin(im) == (100, 1) and _nsk(im) >= 100 and _exp(im) < 1),
        ("sr100x2", "SR measurement: binning 100×2, Nskip ≥ 100 (plan: 32×3150)", "as above",
         lambda im: _bin(im) == (100, 2) and _nsk(im) >= 100),
        ("sr100x5", "SR measurement: binning 100×5, Nskip ≥ 100 (plan: 80×1260)", "as above",
         lambda im: _bin(im) == (100, 5) and _nsk(im) >= 100),
        ("sr100x10", "SR measurement: binning 100×10, Nskip ≥ 100 (plan: 160×630)", "as above",
         lambda im: _bin(im) == (100, 10) and _nsk(im) >= 100),
        ("exposure", "Active area: binning 100×1, with exposure (EXPOSURE ≥ 1; plan: 16×6300, Nskip 500, exposure 0 / 2 / 4 / 8 h)",
         "Dark current tab: dark charge vs exposure", lambda im: _bin(im) == (100, 1) and _exp(im) >= 1),
        ("cont1", "Active area: continuous run, binning 1×1, Nskip ≥ 100 (plan: 16×6300, Nskip 500; 2 days to steady state)",
         "Dark current tab: the trend; the series report", lambda im: _bin(im) == (1, 1) and _nsk(im) >= 100),
        ("cont10", "Active area: continuous run, binning 10×1, Nskip ≥ 100", "as above",
         lambda im: _bin(im) == (10, 1) and _nsk(im) >= 100),
        ("cont20", "Active area: continuous run, binning 20×1, Nskip ≥ 100", "as above",
         lambda im: _bin(im) == (20, 1) and _nsk(im) >= 100),
        ("cont30", "Active area: continuous run, binning 30×1, Nskip ≥ 100", "as above",
         lambda im: _bin(im) == (30, 1) and _nsk(im) >= 100),
        ("drift", "Pedestal drifts / instabilities, variance", "campaign Studies (--scan time); Noise tab",
         lambda im: True),
        ("cycles", "Temperature cycles: reproducibility", "the datasets of each cool-down (--dataset)", lambda im: True)],
    3: [("scans", "Parameter scans: horizontal clocks (CTI vs SR dark current)", "campaign Studies (--scan)",
         lambda im: True),
        ("vbin", "Vertical binning science-run test", "datasets compared; Clusters & gain tab",
         lambda im: _bin(im)[0] > 1 and _bin(im)[1] == 1),
        ("hbin", "Horizontal binning science-run test", "datasets compared; Clusters & gain tab",
         lambda im: _bin(im)[1] > 1),
        ("dumpless", "Resetless / charge-accumulating (\"dumpless\") readout", "L1/: noise vs N (CTS)", _l1)],
}


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def basic_numbers(ims):
    """the numbers of commissioning_basictest.py per extension: the single-skip resolution [ADU] of the latest 1-skip
    image, recalibrated to e- with the gain of the latest image with many skips and resolved peaks (the one with the
    number of skips closest to 500), and that image's calibration and resolution. dict(single, multi, rows) or None."""
    single = [im for im in ims if _nsk(im) == 1 and im["exts"]]
    multi = [im for im in ims if _nsk(im) >= 100 and any(x.get("resolved") for x in im["exts"].values())]
    if not single and not multi:
        return None
    s = single[-1] if single else None
    m = sorted(multi, key=lambda im: (abs(_nsk(im) - 500), -(im["t"].timestamp() if im["t"] else 0)))[0] if multi else None
    rows = []
    for e in SP.EXTS:
        xs = (s or {}).get("exts", {}).get(e) or {}
        xm = (m or {}).get("exts", {}).get(e) or {}
        if not xs and not xm:
            continue
        s_adu = xs["noise"] * xs["gain"] if xs.get("noise") is not None and xs.get("gain") else None
        g = xm.get("gain") if xm.get("resolved") else None
        rows.append(dict(ext=e, single_adu=s_adu, single_e=(s_adu / g) if (s_adu is not None and g) else xs.get("noise"),
                         single_e_gain="many-skip" if (s_adu is not None and g) else "prior", gain=g,
                         res_e=xm.get("noise") if xm.get("resolved") else None))
    return dict(single=s["stem"] if s else None, multi=m["stem"] if m else None, nskips=_nsk(m) if m else None, rows=rows)


def basic_sets(ims):
    """basic_numbers per ACM (a module read through several boards, or at several sessions, is not mixed):
    [dict(basic_numbers, acm, label)]"""
    out = []
    for acm in sorted({im.get("acm") for im in ims}, key=str):
        sel = [im for im in ims if im.get("acm") == acm]
        b = basic_numbers(sel)
        if b:
            ts = [im["t"] for im in sel if im.get("t")]
            day = sorted({t.strftime("%d %b %Y") for t in ts}, key=lambda d: datetime.datetime.strptime(d, "%d %b %Y"))
            out.append(dict(b, acm=acm, label=f"ACM {acm}" + (f" · {' – '.join([day[0], day[-1]] if len(day) > 1 else day)}" if day else "")))
    return out


def basic_table(sets, esc, fmt, cols):
    """the HTML tables of basic_sets (one per ACM)"""
    h = ""
    for b in sets:
        h += (f"<h3>{esc(b['label'])}</h3><div class='tw'><table><tr><th>extension</th><th>single-skip resolution [ADU]</th>"
              f"<th>single-skip resolution [e-]</th><th>{b['nskips'] or '–'} skips: calibration [ADU/e-]</th>"
              f"<th>{b['nskips'] or '–'} skips: resolution [e-]</th></tr>"
              + "".join(f"<tr><td><span class='dot' style='background:{cols[r['ext']]}'></span>{r['ext']}</td><td>{fmt(r['single_adu'])}</td>"
                        f"<td>{fmt(r['single_e'])}{'' if r['single_e_gain'] == 'many-skip' else ' <span class=muted>(prior gain)</span>'}</td>"
                        f"<td>{fmt(r['gain'], 4)}</td><td>{fmt(r['res_e'])}</td></tr>" for r in b["rows"])
              + f"</table></div><div class='small muted'>single skip: {esc(b['single'] or '–')}; calibration: "
                f"{esc(b['multi'] or '–')}</div>")
    return h


def _f(v, n=3):
    return SP.f(v, n)


def step_data(p, ims, prows):
    """[(key, label, look, [files], [result lines])] of a phase for one module"""
    out = []
    for key, label, look, how in STEPS.get(p, []):
        files, res = [], []
        if how in ("psd", "trace"):
            files = sorted({f for r in prows for f in [x[0] for x in ((r.get("history") or {}).get("rows") or [])]
                            if os.path.basename(f).startswith(how + "_")})
            k = "psd_sigma_adu" if how == "psd" else None
            for r in sorted(prows, key=lambda r: r["ext"]):
                v = r.get("values") or {}
                if how == "psd" and v.get("psd_traces"):
                    res.append(f"{r['ext']}: σ {_f(v.get('psd_sigma_adu'))} ADU, σ CDS {_f(v.get('psd_sigma_cds_adu'))} ADU"
                               f" ({r.get('verdict')})")
                if how == "trace" and v.get("traces"):
                    why = "; ".join(x[2] for x in r.get("reasons") or [] if len(x) > 2 and "trace" in str(x[2]))
                    res.append(f"{r['ext']}: {r.get('verdict')}" + (f" ({why})" if why else ""))
            del k
        elif how == "noise":
            files = sorted({f for r in prows for f in [x[0] for x in ((r.get("history") or {}).get("rows") or [])]})
            files += [im["stem"] for im in ims]
            for e in SP.EXTS:
                v = [im["exts"][e].get("noise") for im in ims if (im["exts"].get(e) or {}).get("resolved")]
                if v:
                    res.append(f"{e}: read noise {_f(min(v))} – {_f(max(v))} e- ({len(v)} image(s) with resolved peaks)")
        elif callable(how):
            sel = [im for im in ims if how(im)]
            files = [im["stem"] for im in sel]
            res = _results(key, sel, ims)
        out.append((key, label, look, files, res))
    return out


def _results(key, sel, ims):
    res = []
    per = lambda e, k: [im["exts"][e].get(k) for im in sel if im["exts"].get(e) and im["exts"][e].get(k) is not None]
    if not sel:
        return res
    if key == "img1":
        for e in SP.EXTS:
            x = [(im["exts"][e].get("noise"), im["exts"][e].get("gain")) for im in sel if (im["exts"].get(e) or {}).get("gain")]
            if x:
                n, g = x[-1]
                res.append(f"{e}: single-skip noise {_f(n * g if n is not None else None)} ADU ({_f(n)} e- with gain {_f(g, 4)})")
    elif key in ("img500", "ser", "l1", "dumpless", "vbin", "hbin") or key.startswith(("sr", "cont")):
        for e in SP.EXTS:
            g, n, d = per(e, "gain"), per(e, "noise"), per(e, "dc_m")
            if g or n:
                res.append(f"{e}: gain {_f(_mean(g), 4)} ADU/e-, resolution {_f(_mean(n))} e-"
                           + (f", dark current {_f(_mean(d), 4)} e-/pix (clusters removed)" if d else ", peaks not resolved"))
            sr = [im["exts"][e].get("sr") for im in sel if (im["exts"].get(e) or {}).get("sr")]
            if sr and key.startswith("sr"):
                q = sr[-1]
                res.append(f"    along the serial register (latest): λ0 {_f(q['lam0'])} ± {_f(q['lam0_err'], 2)} e-/pix, "
                           f"slope {_f(q['slope'] * 1000 / (q.get('nsbin') or 1))} e-/pix per 1000 pixels"
                           + (f", R = {_f(q['rate'])} ± {_f(q['rate_err'], 2)} e-/s" if q.get("rate") is not None else ""))
    elif key == "exposure":
        for e in SP.EXTS:
            pts = sorted((_exp(im), im["exts"][e].get("dc_m")) for im in sel if (im["exts"].get(e) or {}).get("dc_m") is not None)
            if pts:
                res.append(f"{e}: " + ", ".join(f"{t / 3600:.3g} h → {_f(d, 4)}" for t, d in pts) + " e-/pix")
    elif key == "anomalies":
        for e in SP.EXTS:
            hc, cx, er = per(e, "hot_columns"), per(e, "cti_x"), per(e, "event_ratio")
            if hc or cx or er:
                res.append(f"{e}: hot columns {_f(max(hc) if hc else None)}, CTI x {_f(_mean(cx))}, events vs the other "
                           f"CCDs {_f(_mean(er))}")
    elif key == "tracks":
        for e in SP.EXTS:
            c = per(e, "clusters")
            if c:
                res.append(f"{e}: {sum(c)} clusters in {len(c)} image(s)")
    elif key == "skipvar":
        v = sorted({str(im["params"].get("ndcmpre")) for im in sel})
        res.append(f"NDCMPRE values: {', '.join(v)}")
    elif key == "hot":
        res.append(f"{len(sel)} full-array image(s)" + ("" if len(sel) >= 6 else " (the plan asks for at least 6)"))
    elif key in ("drift", "cycles", "scans"):
        res.append(f"{len(sel)} image(s)")
    return res


# ---- the module's summary page and its text ------------------------------------------------------------------------
def module_text(m, p, ims, prows, steps, basic, acm):
    """the summary text with @@CHECK:<key>@@ (the check and comments of a step) and @@COMMENTS@@ (every comment of
    the phase) markers, filled by fill_text (here) or the page's Export button (with the comments added since)"""
    bar = "*" * 84
    dirs = sorted({os.path.dirname(im.get("path") or "") for im in ims if im.get("path")})
    lines = [bar, f"*************************** ACM {acm} , Module  {m}  ,  {SP.PHASES[p]}  ********************", bar, " ",
             "Directory: " + (", ".join(dirs) or "–"), f"Made: {datetime.datetime.now():%Y-%m-%d %H:%M} by CICERO", " "]
    for title, kind in (("Image files", None), ("Trace files", "trace_"), ("PSD files", "psd_")):
        lines.append(f"{title}: ")
        if kind is None:
            lines += [im["stem"] for im in ims] or ["(none)"]
        else:
            fs = sorted({os.path.basename(x[0]) for r in prows for x in ((r.get("history") or {}).get("rows") or [])
                         if os.path.basename(x[0]).startswith(kind)})
            lines += fs or ["(none)"]
        lines.append(" ")
    for key, label, look, files, res in steps:
        lines += [f"**************************** {label} ****************************",
                  f"Data: {len(files)} file(s)" if files else "Data: none found yet", *(f"  {r}" for r in res),
                  f"@@CHECK:{key}@@", " "]
    for basic in basic or []:
        lines += [f"****************** CCD analysis results (as commissioning_basictest.py), {basic['label']} ****************", " "]
        for r in basic["rows"]:
            lines.append(f"{r['ext']} : Single skip resolution: {_f(r['single_adu'])} ADU ;  {_f(r['single_e'])} e-"
                         + ("" if r["single_e_gain"] == "many-skip" else " (prior gain)"))
            lines.append(f"{r['ext']} :  {basic['nskips'] or '–'} skips - Calibration: {_f(r['gain'], 4)} ADU/e- ; "
                         f"Resolution: {_f(r['res_e'])} e-")
            lines.append(" ")
        lines += [f"(single skip: {basic['single'] or '–'}; calibration: {basic['multi'] or '–'})", " "]
    lines += ["****************** All comments of this phase ********************************************", "@@COMMENTS@@"]
    return "\n".join(lines) + "\n"


def _belongs(r, m, p, stems):
    t = r.get("target") or {}
    if t.get("module") != m and not (t.get("tool") == "image" and t.get("page") in stems):
        return False
    return (t.get("tool") == f"phase{p}" or (t.get("tool") == "image" and t.get("page") in stems)
            or (p == 1 and t.get("tool") == "packet"))


def _rv_line(r):
    t = r.get("target") or {}
    where = " · ".join(x for x in (t.get("tab") if t.get("page") == "summary" else None, t.get("ext"), t.get("section"),
                                   ("image " + t["page"]) if t.get("tool") == "image" else None,
                                   "trace / PSD page" if t.get("tool") == "packet" else None) if x)
    return (f"  [{str(r.get('updated') or r.get('created') or '')[:16].replace('T', ' ')}] {r.get('reviewer') or '?'} "
            f"({r.get('status')}{', ' + where if where else ''}): " + str(r.get("comment") or "").replace("\n", "\n    "))


def fill_text(text, reviews, m, p, stems):
    """the markers of module_text filled from the campaign's reviews"""
    rs = sorted([r for r in reviews if not r.get("deleted") and _belongs(r, m, p, stems)],
                key=lambda r: str(r.get("created") or ""))

    def check(mm):
        key = mm.group(1)
        mine = [r for r in rs if (r.get("target") or {}).get("page") == "summary" and (r.get("target") or {}).get("tab") == key]
        st = [r for r in mine if r.get("status") in ("approved", "concern", "rejected")]
        yes = ("YES" if st[-1]["status"] == "approved" else "NO") if st else "not checked yet (YES/NO)"
        return "\n".join([f"Normal?  {yes}", "COMMENTS: "] + [_rv_line(r) for r in mine])
    text = re.sub(r"@@CHECK:(\w+)@@", check, text)
    return text.replace("@@COMMENTS@@", "\n".join(_rv_line(r) for r in rs) or "  (none yet)")


def write_module(out, m, p, ims, prows, camp, reviews):
    """the steps of the plan for one module and phase, and summaries/phase<p>/Summary_<ACM>_<m>_phase<p>.txt; returns the
    data the phase page shows"""
    steps = step_data(p, ims, prows)
    basic = basic_sets(ims) if p == 1 else []
    acms = sorted({str(x.get("acm")) for x in list(ims) + list(prows) if x.get("acm")}, key=lambda a: (len(a), a))
    acm = "+".join(acms) or "?"                      # a module read through several boards: every ACM
    stems = [im["stem"] for im in ims]
    text = module_text(m, p, ims, prows, steps, basic, acm)
    tname = f"Summary_{acm}_{SP.safe(m)}_phase{p}"
    d = os.path.join(out, "summaries", f"phase{p}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, tname + ".txt"), "w") as fh:
        fh.write(fill_text(text, reviews or [], m, p, stems))
    tfiles = {os.path.basename(x[0]) for r in prows for x in ((r.get("history") or {}).get("rows") or [])}
    inputs = sorted(q for q in ((camp.data.get("inputs") if camp is not None else None) or {}) if os.path.basename(q) in tfiles)
    with open(os.path.join(d, "." + tname + ".json"), "w") as fh:          # for --export-summary
        json.dump(dict(module=m, acm=acm, phase=p, stems=stems, text=text, inputs=inputs, name=tname), fh)
    return dict(module=m, acm=acm, steps=[(k, bool(fs)) for k, _, _, fs, _ in steps], step_rows=steps, basic=basic,
                text=text, stems=stems, file=tname + ".txt")


def write_campaign(out, p, mods_info, camp):
    """campaign/phase<p>_summary.html: every module of the phase, the steps with data and the checks"""
    if not mods_info:
        return
    ph = SP.PHASES[p].split(" · ")[0]
    steps = STEPS.get(p, [])
    head = "".join(f"<th title='{SP.esc(label)}'>{i + 1}</th>" for i, (k, label, _, _) in enumerate(steps))
    rows = "".join(
        f"<tr><td><a href='../modules/{SP.safe(x['module'])}_phase{p}.html'>{SP.esc(x['module'])}</a> "
        f"<span class='muted small'>ACM {SP.esc(x['acm'])}</span></td>"
        + "".join(f"<td class='c' data-m='{SP.esc(x['module'])}' data-k='{k}'><a href='../modules/{SP.safe(x['module'])}_phase{p}.html#st_{k}'>{'●' if has else '·'}</a></td>"
                  for k, has in x["steps"]) + "</tr>" for x in mods_info)
    legend = "".join(f"<div class='small'><b>{i + 1}</b> {SP.esc(label)}</div>" for i, (k, label, _, _) in enumerate(steps))
    btabs = "".join(f"<a class='btn{' on' if q == p else ''}' href='phase{q}_summary.html'>{SP.esc(SP.PHASES[q].split(' · ')[0])}</a>"
                    for q in (1, 2, 3))
    basic = ""
    if p == 1 and any(x.get("basic") for x in mods_info):
        basic = ("<h2>CCD analysis results (as commissioning_basictest.py)</h2><div class='tw'><table><tr><th>module</th><th>ext</th>"
                 "<th>single skip [ADU]</th><th>single skip [e-]</th><th>calibration [ADU/e-]</th><th>resolution [e-]</th></tr>"
                 + "".join(f"<tr><td>{SP.esc(x['module'])} <span class='muted small'>{SP.esc(b['label'])}</span></td><td>{r['ext']}</td>"
                           f"<td>{_f(r['single_adu'])}</td><td>{_f(r['single_e'])}</td><td>{_f(r['gain'], 4)}</td><td>{_f(r['res_e'])}</td></tr>"
                           for x in mods_info for b in x.get("basic") or [] for r in b["rows"]) + "</table></div>")
    body = (f"<h1>{SP.esc(SP.PHASES[p])}: every module</h1><div class='btns'>{btabs}</div>"
            f"<div class='small muted'>● the step has data · the colour: green = checked Normal: YES, red = NO (from the "
            f"checks on each module's phase page). Click a module or a dot for that step; the text summaries (with every "
            f"comment) are in <code>summaries/phase{p}/</code>.</div>"
            f"<div class='tw'><table id='tb'><tr><th>module</th>{head}</tr>{rows}</table></div>{legend}{basic}")
    css = "td.c{text-align:center}td.yes{background:var(--passbg);color:var(--pass)}td.no{background:var(--failbg);color:var(--fail)}.btn.on{background:var(--accent);color:#fff}"
    script = (r"""const P=__P__;if(typeof SWR!=="undefined"){SWR.init({campaign:__CID__,root:"../",page:"Phase "+P+" summary",same:()=>true,onChange:()=>draw()});}
function draw(){const rs=typeof SWR==="undefined"?[]:SWR.all();document.querySelectorAll("td.c").forEach(td=>{const q=rs.filter(r=>{const t=r.target||{};return t.module===td.dataset.m&&t.tool==="phase"+P&&t.page==="summary"&&t.tab===td.dataset.k&&["approved","concern","rejected"].includes(r.status);});
 td.classList.remove("yes","no");if(q.length)td.classList.add(q[q.length-1].status==="approved"?"yes":"no");});}draw();""").replace(
        "__P__", str(p)).replace("__CID__", json.dumps(SP._campaign_id(camp) if camp is not None else ""))
    SP.page(os.path.join(out, "campaign", f"phase{p}_summary.html"), f"{ph} summary · CICERO", f"<style>{css}</style>" + body,
            "../", SP.topbar("../", [("Home", "../index.html"), ("all CCDs", "index.html"), (f"{ph} summary", None)]), "",
            script, reviews=camp is not None)


def export(out, phase=None, log=print):
    """run_CICERO --export-summary: every module's summary of the phase (all phases: None) written again with the
    comments as they are now, and its PDF. Returns summary lines."""
    import reviews as RV
    rs = RV.live(RV.load(out))
    lines = []
    for jf in sorted(glob.glob(os.path.join(out, "summaries", "phase*", ".Summary_*.json"))):
        info = json.load(open(jf))
        if phase not in (None, "other") and info["phase"] != phase:
            continue
        if not os.path.isfile(os.path.join(out, "modules", f"{SP.safe(info['module'])}_phase{info['phase']}.html")):
            continue                                     # a module no longer in the campaign
        d = os.path.dirname(jf)
        with open(os.path.join(d, info["name"] + ".txt"), "w") as fh:
            fh.write(fill_text(info["text"], rs, info["module"], info["phase"], info["stems"]))
        pdf = page_pdf(out, info, log) or export_pdf(out, info, info["phase"], info["inputs"], log=log)
        lines.append(f"  {os.path.relpath(pdf, out)} (+ .txt)")
    return [f"phase summaries (--export-summary): {len(lines)} module summaries"] + (lines or ["  none: run CICERO on data first"])


def _browser():
    """a Chrome / Chromium / Edge that can print a page to PDF headless, or None"""
    import shutil
    for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium",
              "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"):
        if os.path.isfile(c):
            return c
    for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
        if shutil.which(c):
            return shutil.which(c)
    return None


def page_pdf(out, info, log=print, text_size=None):
    """the report of the phase page's Export PDF button (per dataset the four extensions' fits, the noise, the image
    header; the phase's noise; the checks and comments), printed headless; None without a browser"""
    import subprocess
    b = _browser()
    if not b:
        return None
    pg = os.path.join(out, "modules", f"{SP.safe(info['module'])}_phase{info['phase']}.html")
    pdf = os.path.join(out, "summaries", f"phase{info['phase']}", info["name"] + ".pdf")
    url = "file://" + os.path.abspath(pg) + "?print" + (f"&ts={text_size}" if text_size else "")
    try:
        subprocess.run([b, "--headless=new", "--disable-gpu", f"--print-to-pdf={pdf}", "--no-pdf-header-footer",
                        "--virtual-time-budget=8000", url], capture_output=True, timeout=180)
    except (OSError, subprocess.SubprocessError) as e:
        log(f"  {os.path.basename(pg)}: not printed ({e}); the PDF is made without the browser")
        return None
    return pdf if os.path.isfile(pdf) else None


# ---- the PDF without a browser (run_CICERO --export-summary) -------------------------------------------------------------------------
def export_pdf(out, info, p, inputs, log=print):
    """summaries/phase<p>/Summary_<ACM>_<module>_phase<p>.pdf: the summary text (with the comments), then the plots: the
    dark-current fits of each image, the trace and PSD of each extension, the composites and defect maps"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    m = info["module"]
    name = info.get("name") or f"Summary_{info['acm']}_{SP.safe(m)}_phase{p}"
    d = os.path.join(out, "summaries", f"phase{p}")
    txt = open(os.path.join(d, name + ".txt")).read()
    path = os.path.join(d, name + ".pdf")
    with PdfPages(path) as pdf:
        lines = txt.splitlines()
        for i in range(0, max(len(lines), 1), 62):
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.05, 0.97, "\n".join(lines[i:i + 62]), family="monospace", fontsize=6.5, va="top", ha="left")
            pdf.savefig(fig)
            plt.close(fig)
        pngs = []
        for s in info["stems"]:
            pngs += [x for x in (os.path.join(out, "dc_fits", f"{s}_{e}.png") for e in SP.EXTS) if os.path.isfile(x)]
        pngs += sorted(glob.glob(os.path.join(out, "defects", "*", f"*{SP.safe(m)}*.png")))[:12]
        for x in pngs:
            img = plt.imread(x)
            fig = plt.figure(figsize=(11, 8.5))
            ax = fig.add_axes([0.03, 0.03, 0.94, 0.9])
            ax.imshow(img)
            ax.axis("off")
            fig.suptitle(os.path.relpath(x, out), fontsize=9)
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
        for f in inputs:
            try:
                fig = _trace_figure(f, plt)
            except Exception as e:                       # the file is no longer there, or cannot be read
                log(f"  {os.path.basename(f)}: not plotted ({type(e).__name__}: {e})")
                continue
            if fig is not None:
                pdf.savefig(fig, dpi=120)
                plt.close(fig)
    return path


def _trace_figure(path, plt):
    """the ADC trace (first 2.5 ms, pedestal and signal windows coloured) or the PSD trace's spectrum, as the
    basic-test plots"""
    import numpy as np
    import raw_data as RD
    t = RD.load_trace(path)
    v = t.values.astype(float)
    if not len(v):
        return None
    us = np.arange(len(v)) / 15.0
    if os.path.basename(path).startswith("trace_"):
        n = min(len(v), int(2500 * 15))
        z = SP.skip_zoom(t.rd, t.ru)
        fig, axs = plt.subplots(2 if z else 1, 1, figsize=(11, 8.5 if z else 6), squeeze=False)
        ax = axs[0, 0]
        ax.scatter(us[:n], v[:n], s=2, color="dimgrey", label="trace")
        ax.scatter(us[:n][t.rd[:n]], v[:n][t.rd[:n]], s=2, color="peru", label="pedestal (RD)")
        ax.scatter(us[:n][t.ru[:n]], v[:n][t.ru[:n]], s=2, color="forestgreen", label="signal (RU)")
        ax.set(xlabel="time [µs]", ylabel="ADC value", title="the first 2.5 ms")
        ax.legend()
        if z:                                            # the first skips of the first pixel, every sample
            i0, i1, zrd, zru, nk = z
            ax = axs[1, 0]
            for runs, c, lab in ((zrd, "peru", "pedestal (RD)"), (zru, "forestgreen", "signal (RU)")):
                for j, (a_, b_) in enumerate(runs):
                    ax.axvspan(us[i0 + a_], us[min(i0 + b_, len(us) - 1)], color=c, alpha=0.25, lw=0,
                               label=lab if j == 0 else None)
            ax.plot(us[i0:i1], v[i0:i1], color="black", lw=0.7)
            ax.set(xlabel="time [µs]", ylabel="ADC value", title=f"the first {nk} skips of the first pixel (every sample)")
            ax.legend(loc="upper right", fontsize=8)
    else:
        from scipy import signal
        x = v - v.mean()
        fw, pw = signal.welch(x, 15e6, nperseg=min(len(x), 5000))
        fig, ax = plt.subplots(1, 2, figsize=(11, 6))
        ax[0].plot(v[:min(len(v), 30000)], ".", ms=1)
        ax[0].set(xlabel="sample", ylabel="ADU", title=f"σ = {np.std(x):.2f} ADU")
        ax[1].loglog(fw[1:], np.sqrt(pw[1:]))
        ax[1].set(xlabel="frequency [Hz]", ylabel="ADU/√Hz")
    fig.suptitle(os.path.basename(path), fontsize=10)
    fig.tight_layout()
    return fig
