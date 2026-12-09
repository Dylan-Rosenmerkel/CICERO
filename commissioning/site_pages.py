"""The pages to start from (run_CICERO writes them after every run, from everything the campaign holds):

  index.html                    home: one box per module, one per extension inside it with the best dark current and
                                noise and the gain, in its verdict's colour; click -> the module page
  modules/<module>.html         the module: each extension's performance (best and latest numbers, the reasons of its
                                verdict), the commissioning phases with data, the module's reports, the reviews (and
                                a form to add one)
  modules/<module>_phase<N>.html  one phase of one module (N = 1, 2, 3, or 'other': images given without --phase):
                                its datasets (images of one setting taken in one go, labelled by time and image
                                parameters), each with the dark current by extension, the numbers, the histograms and
                                its images; datasets compared; the reports and studies of the phase; the Fe-55
                                composite (or how to make it)
  image/<stem>.html             one image: a ds9-like viewer (CCD frames, blink, zoom, pan, scale, colour map, pixel
                                values, row / column cuts), every CCD's numbers (fits, CTI, events, serial register),
                                both dark-current fits, its histograms
  modules/<module>_<topic>.html one topic of one module over all its images (tabs next to the phases): dc (dark
                                current), clusters (clusters and gain, the zoom-ins), noise, defects, images (the list)
  campaign/*.html               every CCD of the campaign (site_campaign.py)
Every page: a bar with home, where you are, the module (menu and arrows: the same page of the next module) and, on
image pages, the images of the module (menu and arrows); the keyboard arrows do the same.
"""
import datetime
import glob
import html
import json
import os
import re

import numpy as np

PHASES = {1: "Phase 1 · basic tests of the modules", 2: "Phase 2 · dark current", 3: "Phase 3 · optimisation for the science run",
          "other": "Other data (given without --phase)"}
PHASE_TOOLS = {1: ("packet", "defects", "images"), 2: ("dc_series", "sr", "images"), 3: ("images",), "other": None}
PHASE_STUDIES = {1: ("tracks", "hist", "correlated_noise", "array_noise", "skip_variance", "illumination"), 2: ("scan", "hist"),
                 3: ("scan", "tracks", "hist"), "other": None}
TOPICS = [("dc", "Dark current"), ("clusters", "Clusters & gain"), ("noise", "Noise"), ("defects", "Defects"),
          ("images", "Images")]
GAP_H = 12.0          # a dataset: consecutive images of one setting with no gap longer than this [h]
EXTS = ("EXT1", "EXT2", "EXT3", "EXT4")


def esc(x):
    return html.escape(str(x))


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.@-]+", "_", str(name))


def natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def _t(s):
    try:
        return datetime.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None


def f(v, n=3):
    """a number for the pages (as the pages' own f): n significant digits, '–' when missing"""
    if v is None:
        return "–"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return esc(v)
    if not np.isfinite(v):
        return "–"
    if v == 0:
        return "0"
    if v.is_integer() and abs(v) < 1e7:
        return str(int(v))
    return f"{v:.{n}g}" if 1e-3 <= abs(v) < 1e5 else f"{v:.{max(n - 1, 1)}e}"


def _num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# ---- the data of every image ---------------------------------------------------------------------------------------
def image_entry(rec, mods_of, camp):
    s = rec.get("summary") or {}
    if not s.get("ccds"):
        return None
    m = rec.get("meta") or {}
    acm = rec.get("acm") or 0
    t0, t1 = _t(m.get("DATEINI")), _t(m.get("DATEEND"))
    ro = (t1 - t0).total_seconds() if t0 and t1 else None
    p = dict(nrow=m.get("NROW"), ncol=m.get("NCOL"), npbin=int(m.get("NPBIN", 1) or 1), nsbin=int(m.get("NSBIN", 1) or 1),
             ndcm=m.get("NDCM", m.get("NSKIPS")), exposure=_num(m.get("EXPOSURE")) or 0.0, readout=ro,
             ndcmpre=m.get("NDCMPRE"), physrow=_num(m.get("PHYSROW")))
    try:
        ds = camp.dataset(rec["path"], "images") if hasattr(camp, "dataset") else None
    except Exception:
        ds = None
    exts = {}
    for e, c in sorted(s["ccds"].items()):
        mt = (rec.get("metrics") or {}).get(e, {})
        if "gain" not in c:
            exts[e] = dict(skipped=c.get("skipped") or "not processed")
            continue
        mf = c.get("masked_fit") or {}
        err = ((c.get("fits") or {}).get("final") or {}).get("lam", (None, None))[1]
        resolved = bool(c.get("resolved")) and not any(str(x).startswith("lam") for x in c.get("fit_at_limit") or [])
        ncl = next((v.get("n_clusters") for v in c.values() if isinstance(v, dict) and "n_clusters" in v), None)
        chain = next((v.get("chain") for v in c.values() if isinstance(v, dict) and "chain" in v), None)
        t_on = p["exposure"] + (ro or 0) / 2
        rate = (mf.get("dc_e", c.get("dc_e")) / (p["npbin"] * p["nsbin"]) * 86400 / t_on) if resolved and t_on > 0 else None
        exts[e] = dict(gain=c["gain"], noise=c.get("noise_e"), resolved=resolved,
                       dc=c.get("dc_e") if resolved else None, dc_err=err / c["gain"] if (err is not None and resolved) else None,
                       dc_m=mf.get("dc_e") if resolved else None, dc_m_err=mf.get("dc_err_e") if resolved else None,
                       chi2=c.get("chi2ndf"), chi2_m=mf.get("chi2ndf"),
                       masked_pct=100 * mf["masked_frac"] if mf.get("masked_frac") is not None else None, rate=rate,
                       hot_columns=mt.get("hot_columns"), cti_x=mt.get("cti_x"), cti_y=mt.get("cti_y"),
                       deferred_x=mt.get("deferred_x"), deferred_y=mt.get("deferred_y"), n_cti=mt.get("n_cti_pixels"),
                       events=mt.get("events_per_mpix"), event_ratio=mt.get("event_rate_ratio"),
                       sr_dc=mt.get("lam_overscan_cols"), extra_rows_dc=mt.get("lam_extra_rows"),
                       pedestal=mt.get("baseline_level_adu"), baseline_rms=mt.get("baseline_row_rms_adu"),
                       glow=mt.get("glow_index"), saturated=mt.get("saturated_pixels"), clusters=ncl, chain=chain,
                       hist=c.get("dc_hist") if "error" not in (c.get("dc_hist") or {"error": 1}) else None,
                       sr=c.get("sr_profile") if (c.get("sr_profile") or {}).get("x") else None)
    label_t = t0.strftime("%d %b %Y %H:%M") if t0 else "time unknown"
    return dict(stem=rec["stem"], path=rec.get("path"), acm=acm, module=mods_of(acm), meta=m, time=str(m.get("DATEINI") or ""), t=t0, t_end=t1,
                label=f"{label_t} · {settings_text(p)}", params=p, phase=rec.get("phase") or "other", dataset_name=ds,
                exts=exts, viewer=rec.get("viewer") or {}, has_tracks=bool(rec.get("tracks")),
                tracks=rec.get("tracks") or {}, crosstalk=rec.get("crosstalk"))


def settings_text(p):
    return (f"{p['nrow']}×{p['ncol']} · bin {p['npbin']}×{p['nsbin']} · {p['ndcm']} skips · exp "
            f"{p['exposure']:g} s")


def datasets(images):
    """[dict(key, label, images)]: consecutive images of one setting with gaps < GAP_H (and one --dataset name)"""
    out = []
    for im in sorted(images, key=lambda x: (x["t"] or datetime.datetime.min, x["stem"])):
        key = (settings_text(im["params"]), im.get("dataset_name"))
        last = out[-1] if out else None
        gap_ok = (last is not None and im["t"] and last["images"][-1]["t"]
                  and (im["t"] - (last["images"][-1]["t_end"] or last["images"][-1]["t"])).total_seconds() / 3600 < GAP_H)
        if last is not None and last["key"] == key and (gap_ok or not im["t"]):
            last["images"].append(im)
        else:
            out.append(dict(key=key, images=[im]))
    for i, d in enumerate(out):
        a, b = d["images"][0]["t"], d["images"][-1]["t"]
        when = (a.strftime("%d %b %Y %H:%M") + ("" if not b or b == a else (" – " + b.strftime("%H:%M" if b.date() == a.date()
                                                                                                else "%d %b %H:%M"))) if a else "time unknown")
        d["label"] = (f"{when} · {len(d['images'])} image{'s' if len(d['images']) > 1 else ''} · {d['key'][0]}"
                      + (f" · data set {d['key'][1]}" if d["key"][1] else ""))
        d["id"] = f"ds{i + 1}"
    return out


def mean_exts(images):
    """per extension: the mean over the images (and the spread) of the main numbers"""
    out = {}
    for e in EXTS:
        rows = [im["exts"].get(e) for im in images if im["exts"].get(e) and "gain" in im["exts"][e]]
        if not rows:
            continue
        o = {}
        for k in ("dc_m", "dc", "noise", "gain", "rate", "chi2_m", "masked_pct", "cti_x", "cti_y", "events", "sr_dc"):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                o[k], o[k + "_sd"] = float(np.mean(v)), (float(np.std(v)) if len(v) > 1 else None)
        o["resolved"] = any(r.get("resolved") for r in rows)
        o["n"] = len(rows)
        out[e] = o
    return out


# ---- writing -----------------------------------------------------------------------------------------------------
def build(out, cores, ccd_rows, mods_of, camp, reviews, cdata=None):
    """write index.html, modules/, image/, campaign/ from the campaign records (cdata: campaign_index's page data) and; returns one summary line"""
    imgs = [x for x in (image_entry(c, mods_of, camp) for c in cores) if x]
    pmap = camp.phase_of_stem() if hasattr(camp, "phase_of_stem") else {}
    for im in imgs:                                   # the phase the image was last given with (it can move)
        im["phase"] = pmap.get(im["stem"], im["phase"])
    import campaign as CA
    pk = {}                                           # traces / PSD traces per module (rows with their phase)
    for r in (cdata or {}).get("packet_rows") or []:
        pk.setdefault(CA.split_module(r["module"])[0], []).append(r)
    by_mod = {}
    for im in imgs:
        by_mod.setdefault(im["module"], []).append(im)
    for r in ccd_rows:
        by_mod.setdefault(r["module"], [])
    mods = sorted(by_mod, key=natural)
    os.makedirs(os.path.join(out, "modules"), exist_ok=True)
    os.makedirs(os.path.join(out, "image"), exist_ok=True)
    for x in glob.glob(os.path.join(out, "modules", "*.html")) + glob.glob(os.path.join(out, "image", "*.html")):
        os.remove(x)                                  # all made again below (a removed module / image leaves none)
    rows_of = {}
    for r in ccd_rows:
        rows_of.setdefault(r["module"], {})[r["ext"]] = r
    phases_of = {m: sorted({im["phase"] for im in by_mod[m]} | {r.get("phase") or 1 for r in pk.get(m, [])},
                           key=lambda p: (p == "other", str(p))) for m in mods}
    nav = dict(mods=mods, phases=phases_of, packet=pk)
    n_img = 0
    import phase_summary as PS
    summaries = {}
    for x in glob.glob(os.path.join(out, "campaign", "phase*_summary.html")):
        os.remove(x)
    for m in mods:
        ims = sorted(by_mod[m], key=lambda x: (x["t"] or datetime.datetime.min, x["stem"]))
        per_phase = {p: datasets([im for im in ims if im["phase"] == p]) if any(im["phase"] == p for im in ims) else []
                     for p in phases_of[m]}
        write_module(out, m, ims, per_phase, rows_of.get(m, {}), nav, camp, reviews)
        for p, dss in per_phase.items():
            info = None
            if p != "other":                          # the steps of the plan and the text summary of the phase
                info = PS.write_module(out, m, p, [im for im in ims if im["phase"] == p],
                                       [r for r in pk.get(m, []) if (r.get("phase") or 1) == p], camp, reviews)
                summaries.setdefault(p, []).append(info)
            write_phase(out, m, p, dss, rows_of.get(m, {}), nav, camp, info)
        ds_of = {im["stem"]: (p, d) for p, dss in per_phase.items() for d in dss for im in d["images"]}
        for im in ims:
            write_tracks_data(out, im)
        for i, im in enumerate(ims):
            write_image(out, m, im, ims, i, ds_of.get(im["stem"]), nav, camp)
            n_img += 1
        write_topics(out, m, ims, ds_of, rows_of.get(m, {}), nav, camp)
    import site_campaign as SC
    SC.remove_old(out)
    SC.write(out, ccd_rows, cdata or {}, mods, camp)
    for p, infos in summaries.items():
        PS.write_campaign(out, p, infos, camp)
    made = {f"Summary_{x['acm']}_{safe(x['module'])}_phase{p}" for p, infos in summaries.items() for x in infos}
    for x in glob.glob(os.path.join(out, "summaries", "phase*", "*Summary_*")):   # modules no longer in the campaign
        if re.sub(r"\.(txt|pdf|json)$", "", os.path.basename(x)).lstrip(".") not in made:
            os.remove(x)
    decorate_packet_pages(out, nav)
    write_home(out, mods, by_mod, rows_of, camp)
    return (f"Home      index.html             {len(mods)} module page(s) ({len(TOPICS)} topic tabs each), "
            f"{sum(len(v) for v in phases_of.values())} phase page(s), {n_img} image page(s), campaign/ ({len(SC.CTABS)} "
            f"tabs)")


# ---- page frame: head, top bar, tabs -------------------------------------------------------------------------------
CSS = r"""
:root{--bg:#fbfbfa;--panel:#fff;--fg:#1c1d1f;--muted:#686a70;--line:#dedfe3;--grid:#eef0f3;--accent:#2f6fde;
--pass:#2e9d5b;--warn:#c98200;--fail:#d23f3f;--na:#9a9ca3;--passbg:#e5f4ea;--warnbg:#fbf0d9;--failbg:#fbe3e3;--nabg:#ececee}
@media (prefers-color-scheme:dark){:root{--bg:#141518;--panel:#1c1d21;--fg:#e9e9ec;--muted:#a1a3aa;--line:#33353b;--grid:#25272c;
--accent:#6c9cf0;--passbg:#173a26;--warnbg:#3d300f;--failbg:#431c1c;--nabg:#2a2b30}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.top{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;padding:8px 16px}
.top .home{font-weight:700}.crumb{color:var(--muted)}.crumb a{color:var(--fg)}.crumb b{color:var(--fg)}
.sw{display:inline-flex;align-items:center;gap:4px}.sw select{font:inherit;max-width:420px}.arr{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:0 8px;color:var(--fg);background:var(--bg)}
.arr.off{opacity:.35;pointer-events:none}.right{margin-left:auto;display:flex;gap:12px;font-size:13px}
.tabs{display:flex;gap:4px;flex-wrap:wrap;padding:8px 16px 0;max-width:1280px;margin:auto}.tabs a{border:1px solid var(--line);border-bottom:none;border-radius:8px 8px 0 0;padding:5px 12px;color:var(--fg);background:var(--bg)}
.tabs a.on{background:var(--accent);color:#fff;border-color:var(--accent)}.tabs .tsep{width:14px}.tabs a.off{opacity:.4;pointer-events:none}.tabs .n{font-size:11px;opacity:.8;margin-left:4px}
main{max-width:1280px;margin:auto;padding:12px 16px 48px}h1{font-size:21px;margin:6px 0 2px}h2{font-size:16px;margin:24px 0 8px}h3{font-size:14px;margin:12px 0 6px}
.muted{color:var(--muted)}.small{font-size:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(290px,1fr))}
.v-pass{border-left:5px solid var(--pass)}.v-warn{border-left:5px solid var(--warn)}.v-fail{border-left:5px solid var(--fail)}.v-na{border-left:5px solid var(--na)}
.chip{display:inline-block;border-radius:10px;padding:0 8px;font-size:12px;font-weight:600}.c-pass{background:var(--passbg);color:var(--pass)}
.c-warn{background:var(--warnbg);color:var(--warn)}.c-fail{background:var(--failbg);color:var(--fail)}.c-na{background:var(--nabg);color:var(--na)}
table{border-collapse:collapse;font-size:13px;margin:6px 0}td,th{border:1px solid var(--line);padding:3px 8px;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:var(--grid)}.tw{overflow-x:auto}
details{margin:8px 0}summary{cursor:pointer;color:var(--accent);font-weight:600}
svg.ch{width:100%;max-width:640px;border:1px solid var(--line);border-radius:8px;background:var(--panel)}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:900px){.row2{grid-template-columns:1fr}}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.thumbs img{border:1px solid var(--line);border-radius:6px;background:#fff}
code{background:var(--grid);padding:1px 5px;border-radius:4px}.cmd{display:flex;gap:8px;align-items:center}.cmd code{flex:1;overflow-x:auto;white-space:nowrap;padding:6px}
button{font:inherit;cursor:pointer}
#lb{display:none;position:fixed;inset:0;z-index:20;background:rgba(0,0,0,.75);align-items:center;justify-content:center}
.lbin{background:var(--panel);border-radius:10px;padding:10px;max-width:96vw;max-height:94vh;display:flex;flex-direction:column;gap:8px}
.lbbar{display:flex;gap:10px;align-items:center;font-size:13px}.lbbar span{flex:1;color:var(--muted)}.lbbar button{border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;padding:2px 10px}
#lbi{max-width:94vw;max-height:84vh;object-fit:contain;background:#fff}
.btns{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}.btn{border:1px solid var(--line);border-radius:8px;padding:4px 12px;background:var(--panel);color:var(--fg)}.btn:hover{border-color:var(--accent);text-decoration:none}
#rvp{position:fixed;right:12px;top:96px;bottom:12px;width:340px;z-index:6;display:flex;flex-direction:column;background:var(--panel);border:1px solid var(--line);border-radius:10px;box-shadow:0 4px 18px rgba(0,0,0,.18)}
#rvp .rvh{display:flex;align-items:center;gap:8px;padding:8px 12px;border-bottom:1px solid var(--line)}#rvp .rvh b{flex:1}
#rvp .rvh button{border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;padding:1px 8px}
#rvp .rvs{padding:4px 12px;font-size:12px;color:var(--muted)}#rvp #rv{flex:1;overflow-y:auto;padding:4px 12px 10px;border:none;margin:0}
#rvp .swr-form{position:sticky;bottom:-10px;background:var(--panel);padding-bottom:6px}
body.rvon main{margin-right:364px}@media (min-width:1700px){body.rvon main{margin-right:auto}}
body:not(.rvon) #rvp{top:auto;bottom:12px;width:auto}body:not(.rvon) #rvp .rvs,body:not(.rvon) #rvp #rv{display:none}
@media (max-width:1100px){#rvp{left:8px;right:8px;top:auto;width:auto;max-height:55vh}body.rvon main{margin-right:auto;padding-bottom:58vh}}
@media print{#rvp{display:none}}
.jump{position:sticky;top:41px;z-index:4;display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center;background:var(--bg);padding:6px 0;margin:6px 0;border-bottom:1px solid var(--line);font-size:13px}
.jump a.jb{border:1px solid var(--accent);border-radius:8px;padding:1px 9px}h2[id],div[id]{scroll-margin-top:90px}
.tsz button{font:inherit;font-size:12px;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;padding:0 6px;margin-left:2px}
#printdoc{display:none}
.thumbs{display:flex;flex-wrap:wrap;gap:6px}.thumbs a{display:block;width:calc(25% - 6px);min-width:220px}.thumbs img{width:100%;min-width:0;margin:0}.thumbs .cap{font-size:11px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
"""

LIB = r"""
const COL={EXT1:"#0072B2",EXT2:"#E69F00",EXT3:"#009E73",EXT4:"#CC79A7"},col=e=>COL[e]||"#888";
const ICOL=["#4e79a7","#f28e2b","#59a14f","#e15759","#76b7b2","#edc948","#b07aa1","#ff9da7","#9c755f","#bab0ac"];
const esc=x=>String(x??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f=(v,n=3)=>v==null||!isFinite(v)?"–":(Number.isInteger(v)&&Math.abs(v)<1e7?String(v):v===0?"0":(Math.abs(v)>=1e-3&&Math.abs(v)<1e5?(+v).toPrecision(n):(+v).toExponential(Math.max(n-1,1))));
function nice(mx){if(!(mx>0))return {top:1,ticks:[0,0.5,1]};const raw=mx/4,p=Math.pow(10,Math.floor(Math.log10(raw)));const st=[1,2,2.5,5,10].map(k=>k*p).find(v=>v>=raw);const top=Math.ceil(mx/st)*st;const t=[];for(let v=0;v<=top+st/2;v+=st)t.push(+v.toPrecision(6));return {top,ticks:t};}
// dot chart: groups [{name,sub,pts:[{y,e,y2,e2,c,lab,short}]}]
function dots(groups,title,ylab,medv){const n0=groups.reduce((a,g)=>a+g.pts.length+1,0),W=Math.max(620,44*n0+90),H=320,L=66,R=12,T=30,B=groups.some(g=>g.sub)?66:50;
 const vals=groups.flatMap(g=>g.pts.flatMap(p=>[p.y!=null?p.y+(p.e||0):null,p.y2!=null?p.y2+(p.e2||0):null])).filter(v=>v!=null&&isFinite(v));
 const nk=nice(Math.max(...vals,medv||0,1e-9)*1.12),Y=v=>H-B-(v/nk.top)*(H-T-B),step=(W-L-R)/(n0||1);
 let s=`<div class="tw"><svg class="ch" viewBox="0 0 ${W} ${H}" style="${W>1000?`width:${W}px;max-width:none`:`max-width:${W}px`}" role="img" aria-label="${esc(title)}"><text x="${L}" y="18" font-size="13" font-weight="600" fill="var(--fg)">${esc(title)}</text>`;
 for(const v of nk.ticks)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${L-6}" y="${Y(v)+4}" font-size="11" text-anchor="end" fill="var(--muted)">${v}</text>`;
 s+=`<text transform="translate(13 ${(T+H-B)/2}) rotate(-90)" font-size="11" text-anchor="middle" fill="var(--muted)">${esc(ylab)}</text>`;
 if(medv!=null)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(medv)}" y2="${Y(medv)}" stroke="var(--muted)" stroke-dasharray="5 4"/><text x="${W-R}" y="18" font-size="11" text-anchor="end" fill="var(--muted)">- - median ${f(medv)}</text>`;
 let x=L+step/2;for(const g of groups){const x0=x;for(const p of g.pts){
  if(p.y2!=null){s+=`<line x1="${x}" x2="${x}" y1="${Y(p.y2-(p.e2||0))}" y2="${Y(p.y2+(p.e2||0))}" stroke="${p.c}"/><circle cx="${x}" cy="${Y(p.y2)}" r="5" fill="var(--panel)" stroke="${p.c}" stroke-width="1.5"><title>${esc(p.lab)} (open): ${f(p.y2,4)}</title></circle>`;}
  if(p.y!=null){s+=`<line x1="${x}" x2="${x}" y1="${Y(p.y-(p.e||0))}" y2="${Y(p.y+(p.e||0))}" stroke="${p.c}" stroke-width="2"/><circle cx="${x}" cy="${Y(p.y)}" r="6" fill="${p.c}" stroke="var(--panel)" stroke-width="1.5"><title>${esc(p.lab)}: ${f(p.y,4)} ± ${f(p.e,2)}</title></circle><text x="${x}" y="${Y(p.y)-11}" font-size="10" text-anchor="middle" fill="var(--fg)">${f(p.y)}</text>`;}
  else s+=`<text x="${x}" y="${H-B-8}" font-size="10" text-anchor="middle" fill="var(--muted)">n/r</text>`;
  s+=`<text x="${x}" y="${H-B+15}" font-size="11" text-anchor="middle" fill="var(--fg)">${esc(p.short)}</text>`;x+=step;}
  if(g.name)s+=`<text x="${(x0+x-step)/2}" y="${H-B+32}" font-size="11" text-anchor="middle" fill="var(--fg)">${esc(g.name)}</text>`;
  if(g.sub)s+=`<text x="${(x0+x-step)/2}" y="${H-B+46}" font-size="10" text-anchor="middle" fill="var(--muted)">${esc(g.sub)}</text>`;x+=step;}
 return s+`<text x="${L}" y="${H-5}" font-size="10" fill="var(--muted)">filled: clusters removed · open: all pixels · n/r: peaks not resolved (no dark current)</text></svg></div>`;}
// histograms overlaid: series [{name,c,h(dc_hist)}], tag masked|unmasked
function hists(series,tag,title,logy=true){const W=640,H=320,L=58,R=118,T=30,B=42;const S=series.filter(q=>q.h&&q.h["counts_"+tag]);
 if(!S.length)return `<div class="muted small">no histograms</div>`;let ymax=0,ymin=1,xmax=0;
 const D=S.map(q=>{const n=q.h["n_"+tag]||1,y=q.h["counts_"+tag].map(v=>v/n),m=(q.h["model_"+tag]||[]).map(v=>v/n);y.forEach(v=>{if(v>ymax)ymax=v;if(v>0&&v<ymin)ymin=v;});xmax=Math.max(xmax,q.h.x0+q.h.bin*y.length);return {...q,y,m};});
 ymin=Math.max(ymin,1e-7);const x0=-0.5,X=u=>L+(u-x0)/(xmax-x0)*(W-L-R),Y=v=>logy?(v>0?H-B-(Math.log10(v)-Math.log10(ymin))/(Math.log10(ymax*2)-Math.log10(ymin))*(H-T-B):H-B):H-B-v/(ymax*1.05)*(H-T-B);
 let s=`<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}"><text x="${L}" y="18" font-size="13" font-weight="600" fill="var(--fg)">${esc(title)}</text>`;
 for(let k=0;k<=Math.floor(xmax);k++)s+=`<line x1="${X(k)}" x2="${X(k)}" y1="${T}" y2="${H-B}" stroke="var(--grid)"/><text x="${X(k)}" y="${H-B+14}" font-size="11" text-anchor="middle" fill="var(--muted)">${k}</text>`;
 if(logy)for(let k=Math.ceil(Math.log10(ymin));k<=Math.floor(Math.log10(ymax*2));k++)s+=`<text x="${L-5}" y="${Y(10**k)+4}" font-size="10" text-anchor="end" fill="var(--muted)">1e${k}</text>`;
 s+=`<text x="${(L+W-R)/2}" y="${H-6}" font-size="11" text-anchor="middle" fill="var(--muted)">pixel charge [e-] (fraction of pixels per bin)</text>`;
 D.forEach((q,j)=>{let p="";q.y.forEach((v,i)=>{const a=X(q.h.x0+i*q.h.bin),b=X(q.h.x0+(i+1)*q.h.bin),yy=Y(v);p+=(i?"L":"M")+a+" "+yy+"L"+b+" "+yy;});
  s+=`<path d="${p}" fill="none" stroke="${q.c}" stroke-width="1.3"/>`;if(q.m.length){let pm="";q.m.forEach((v,i)=>{pm+=(i?"L":"M")+X(q.h.x0+(i+.5)*q.h.bin)+" "+Y(Math.max(v,ymin));});s+=`<path d="${pm}" fill="none" stroke="${q.c}" stroke-dasharray="4 3" opacity=".8"/>`;}
  s+=`<rect x="${W-R+10}" y="${T+j*16}" width="10" height="10" fill="${q.c}"/><text x="${W-R+24}" y="${T+9+j*16}" font-size="10" fill="var(--fg)">${esc(q.name)}</text>`;});
 return s+"</svg>";}
// time trends: series [{name,c,pts:[{t (ms),y,lab}]}]
function trend(series,title,ylab){const W=640,H=260,L=62,R=60,T=28,B=40;const P=series.flatMap(s=>s.pts).filter(p=>p.y!=null&&isFinite(p.y));
 if(!P.length)return `<div class="muted small">${esc(title)}: no values</div>`;let t0=Math.min(...P.map(p=>p.t)),t1=Math.max(...P.map(p=>p.t));if(t1===t0){t0-=3.6e6;t1+=3.6e6;}
 const nk=nice(Math.max(...P.map(p=>p.y))*1.12),X=t=>L+(t-t0)/(t1-t0)*(W-L-R),Y=v=>H-B-(v/nk.top)*(H-T-B);
 let s=`<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}"><text x="${L}" y="17" font-size="13" font-weight="600" fill="var(--fg)">${esc(title)}</text>`;
 for(const v of nk.ticks)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${L-5}" y="${Y(v)+4}" font-size="10" text-anchor="end" fill="var(--muted)">${v}</text>`;
 for(let k=0;k<=4;k++){const t=t0+(t1-t0)*k/4,d=new Date(t);s+=`<text x="${X(t)}" y="${H-B+14}" font-size="10" text-anchor="middle" fill="var(--muted)">${new Date(t-d.getTimezoneOffset()*6e4).toISOString().slice(5,16).replace("T"," ")}</text>`;}
 s+=`<text transform="translate(12 ${(T+H-B)/2}) rotate(-90)" font-size="10" text-anchor="middle" fill="var(--muted)">${esc(ylab)}</text>`;
 const ends=[];for(const se of series){const q=se.pts.filter(p=>p.y!=null&&isFinite(p.y)).sort((a,b)=>a.t-b.t);if(!q.length)continue;
  s+=`<path d="${q.map((p,i)=>(i?"L":"M")+X(p.t)+" "+Y(p.y)).join("")}" fill="none" stroke="${se.c}" stroke-width="1.5"/>`+q.map(p=>`<circle cx="${X(p.t)}" cy="${Y(p.y)}" r="3.5" fill="${se.c}"><title>${esc(se.name)} · ${esc(p.lab)}: ${f(p.y,4)}</title></circle>`).join("");ends.push([X(q[q.length-1].t),Y(q[q.length-1].y),se]);}
 ends.sort((a,b)=>a[1]-b[1]);for(let i=1;i<ends.length;i++)if(ends[i][1]-ends[i-1][1]<12)ends[i][1]=ends[i-1][1]+12;
 return s+ends.map(([x,y,se])=>`<text x="${x+7}" y="${y+4}" font-size="10" fill="${se.c}">${esc(se.name)}</text>`).join("")+"</svg>";}
// dark charge along the serial register: S {ext: sr_profile}, one band per point, the straight-line fit per extension
function srplot(S,prm){const E=Object.keys(S).sort(),W=640,H=300,L=70,R=14,T=30,B=44;const all=E.flatMap(e=>S[e].x.map((x,i)=>[x,S[e].lam[i],S[e].err[i]||0]));
 const xmax=Math.max(...all.map(a=>a[0]))*1.05,ymax=Math.max(...all.map(a=>a[1]+a[2]))*1.15||1,nk=nice(ymax),X=x=>L+x/xmax*(W-L-R),Y=v=>H-B-(v/nk.top)*(H-T-B);
 let s=`<svg class="ch" viewBox="0 0 ${W} ${H}" role="img" aria-label="dark charge along the serial register"><text x="${L}" y="18" font-size="13" font-weight="600" fill="var(--fg)">λ per recorded pixel along the serial register</text>`;
 for(const v of nk.ticks)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${L-6}" y="${Y(v)+4}" font-size="10" text-anchor="end" fill="var(--muted)">${f(v)}</text>`;
 const nt=nice(xmax/1.05);for(const v of nt.ticks)if(v<=xmax)s+=`<text x="${X(v)}" y="${H-B+14}" font-size="10" text-anchor="middle" fill="var(--muted)">${v}</text>`;
 s+=`<text x="${(L+W-R)/2}" y="${H-8}" font-size="11" text-anchor="middle" fill="var(--muted)">position along the serial register [pixels from the output]</text><text transform="translate(13 ${(T+H-B)/2}) rotate(-90)" font-size="11" text-anchor="middle" fill="var(--muted)">λ [e-/pix]</text>`;
 E.forEach((e,j)=>{const q=S[e],c=col(e),dx=(j-(E.length-1)/2)*4;q.x.forEach((x,i)=>{s+=`<line x1="${X(x)+dx}" x2="${X(x)+dx}" y1="${Y(q.lam[i]-(q.err[i]||0))}" y2="${Y(q.lam[i]+(q.err[i]||0))}" stroke="${c}"/><rect x="${X(x)+dx-3.5}" y="${Y(q.lam[i])-3.5}" width="7" height="7" fill="${c}"><title>${e} at ${Math.round(x)}: λ = ${f(q.lam[i],3)} ± ${f(q.err[i],2)} e-/pix (${q.n[i]} pixels)</title></rect>`;});
  const x1=xmax/1.05,y=x=>q.lam0+q.slope*x/(q.nsbin||1);s+=`<line x1="${X(0)}" x2="${X(x1)}" y1="${Y(y(0))}" y2="${Y(y(x1))}" stroke="${c}" stroke-width="1.6"/>`;});
 s+="</svg>";
 const tb=`<table><tr><th>extension</th><th>λ₀ at the output [e-/pix]</th><th>slope [e-/pix per 1000 pixels]</th><th>R = slope / t<sub>pix</sub> [e-/s]</th></tr>`+E.map(e=>{const q=S[e],k=1000/(q.nsbin||1);
  return `<tr><td><span class="dot" style="background:${col(e)}"></span>${e}</td><td>${f(q.lam0,3)} ± ${f(q.lam0_err,2)}</td><td>${f(q.slope*k,3)} ± ${f(q.slope_err*k,2)}</td><td>${q.rate!=null?f(q.rate,3)+" ± "+f(q.rate_err,2):"–"}</td></tr>`;}).join("")+"</table>";
 return `<div class="row2"><div>${s}</div><div>${tb}<div class="small muted">Each point: the pixels of one band of columns, clusters removed; λ from a fit of the Poisson ⊗ Gaussian with the zero-peak position, noise and gain of the whole-CCD fit. Charge made in the serial register while the pixels ahead are read grows with the distance from the output (the slope); charge that belongs to the register pixel itself or to the active area does not. t<sub>pix</sub>: readout time / recorded pixels (${prm&&prm.nsbin>1?"binned "+prm.npbin+"x"+prm.nsbin+": a point holds "+prm.nsbin+" register pixels":"unbinned"}).</div></div></div>`;}
// lightbox: click a thumbnail to see it large; arrows / Esc; the page stays where it was
function lightbox(){let L=[],i=0;const o=document.createElement("div");o.id="lb";o.innerHTML=`<div class="lbin"><div class="lbbar"><button id="lbp">◀</button><span id="lbt"></span><button id="lbn">▶</button><a id="lbo" target="_blank">open</a><button id="lbx">close ✕</button></div><img id="lbi"></div>`;
 document.body.appendChild(o);const show=()=>{const a=L[i];document.getElementById("lbi").src=a.href;document.getElementById("lbt").textContent=`${i+1} / ${L.length} · ${decodeURIComponent(a.href.split("/").pop())}`;document.getElementById("lbo").href=a.href;o.style.display="flex";};
 const close=()=>{o.style.display="none";};document.getElementById("lbx").onclick=close;o.onclick=ev=>{if(ev.target===o)close();};
 document.getElementById("lbp").onclick=()=>{i=(i-1+L.length)%L.length;show();};document.getElementById("lbn").onclick=()=>{i=(i+1)%L.length;show();};
 document.addEventListener("keydown",ev=>{if(o.style.display!=="flex")return;if(ev.key==="Escape")close();if(ev.key==="ArrowLeft"){i=(i-1+L.length)%L.length;show();ev.stopImmediatePropagation();}if(ev.key==="ArrowRight"){i=(i+1)%L.length;show();ev.stopImmediatePropagation();}},true);
 document.addEventListener("click",ev=>{const a=ev.target.closest(".thumbs a");if(!a)return;ev.preventDefault();L=[...a.closest(".thumbs").querySelectorAll("a")];i=L.indexOf(a);show();});}
// reviews: the form of the campaign's review widget for a target (module page, phase page, image page)
function reviewsInit(cfg){if(typeof SWR==="undefined"||!document.getElementById("rv"))return;const ch=[[cfg.whole,{}]].concat(["EXT1","EXT2","EXT3","EXT4"].map(e=>[e,{ext:e}]));
 SWR.init({campaign:cfg.campaign,root:"../",page:cfg.page,same:()=>true,onChange:()=>draw()});
 function draw(){SWR.form(document.getElementById("rv"),r=>{const t=r.target||{};return t.module===cfg.module&&(cfg.tool==="module"||t.tool===cfg.tool)&&(!cfg.page_id||t.page===cfg.page_id);},Object.assign({tool:cfg.tool,module:cfg.module},cfg.page_id?{page:cfg.page_id}:{}),"",ch,{});}draw();}
// the comment panel: open / folded (remembered), and the section in view (the h2 above the top of the window)
function panelInit(){const p=document.getElementById("rvp");if(!p)return;let on=false;try{on=localStorage.getItem("cicero:panel")==="on";}catch(e){}
 const set=v=>{on=v;document.body.classList.toggle("rvon",on);document.getElementById("rvfold").textContent=on?"fold":"✎ comments";try{localStorage.setItem("cicero:panel",on?"on":"off");}catch(e){}};
 document.getElementById("rvfold").onclick=()=>set(!on);set(on);
 const sec=()=>{let cur="";for(const h of document.querySelectorAll("main h2, main details>summary, main .sth>b")){if(h.closest("#rvp")||/^(Normal\?|files \(|Images \()/.test(h.textContent.trim()))continue;const r=h.getBoundingClientRect();if(r.height&&r.top<window.innerHeight*0.35)cur=h.textContent.trim().replace(/\s+/g," ").slice(0,80);}return cur;};
 window.SWR_SECTION=sec;const upd=()=>{document.getElementById("rvsec").textContent=sec()||"the whole page";};window.addEventListener("scroll",upd,{passive:true});document.addEventListener("toggle",upd,true);upd();}
// the top bar: module menu / arrows go to the same kind of page of another module; keyboard arrows too
// text size: A- / A+ (remembered; the exported PDF uses it too)
function textSize(){const S=[0.9,1,1.15,1.3,1.5,1.75];let i=1;try{i=S.indexOf(+localStorage.getItem("cicero:ts"));if(i<0)i=1;}catch(e){}
 const u=+new URLSearchParams(location.search).get("ts");if(S.includes(u))i=S.indexOf(u);   // page.html?ts=1.5
 const set=k=>{i=Math.min(S.length-1,Math.max(0,k));document.documentElement.style.setProperty("--ts",S[i]);const mn=document.querySelector("main"),rp=document.getElementById("rvp");if(mn)mn.style.zoom=S[i];if(rp)rp.style.zoom=Math.min(S[i],1.15);try{localStorage.setItem("cicero:ts",S[i]);}catch(e){}};
 const a=document.getElementById("tsm"),b=document.getElementById("tsp");if(a)a.onclick=()=>set(i-1);if(b)b.onclick=()=>set(i+1);set(i);}
function navInit(){lightbox();panelInit();textSize();const sel=document.getElementById("modsel");if(sel)sel.onchange=()=>{location.href=sel.value;};
 const isel=document.getElementById("imgsel");if(isel)isel.onchange=()=>{location.href=isel.value;};
 document.addEventListener("keydown",ev=>{if(/INPUT|SELECT|TEXTAREA/.test(ev.target.tagName))return;
  const ids=document.getElementById("imgsel")?["iprev","inext"]:["mprev","mnext"];
  const a=ev.key==="ArrowLeft"?document.getElementById(ids[0]):ev.key==="ArrowRight"?document.getElementById(ids[1]):null;if(a&&a.href)location.href=a.href;});}
"""


def page(path, title, body, root, nav_html, tabs_html="", scripts="", reviews=False):
    import campaign as CA
    rv = ""
    if reviews:
        rv = CA.page_scripts('<script src="__REVIEW_SERVER_SRC__"></script><script src="__REVIEWS_SRC__"></script>'
                             '<script>__REVIEW_WIDGET__</script>', root)
    with open(path, "w") as fh:
        fh.write(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, "
                 f"initial-scale=1'><title>{esc(title)}</title><style>{CSS}</style></head><body>{nav_html}{tabs_html}"
                 f"<main>{body}</main>{rv}<script>{LIB}</script><script>{scripts};navInit();</script></body></html>")


def topbar(root, crumbs, mod=None, nav=None, kind=None, phase=None, image_nav=None):
    """crumbs: [(label, href or None)]; kind: 'module' | 'phase' | 'topic' (the module menu keeps the page kind; phase:
    the phase, or the topic key)"""
    h = [f"<nav class='top'><a class='home' href='{root}index.html'>⌂ CICERO</a><span class='crumb'>"
         + " › ".join(f"<a href='{esc(u)}'>{esc(l)}</a>" if u else f"<b>{esc(l)}</b>" for l, u in crumbs) + "</span>"]
    if mod is not None and nav:
        mods = nav["mods"]
        i = mods.index(mod)

        def target(m):
            if kind == "psummary" and phase in nav["phases"].get(m, []):
                return f"{root}modules/{safe(m)}_phase{phase}_summary.html"
            if kind in ("phase", "psummary") and phase in nav["phases"].get(m, []):
                return f"{root}modules/{safe(m)}_phase{phase}.html"
            if kind == "topic":
                return f"{root}modules/{safe(m)}_{phase}.html"
            return f"{root}modules/{safe(m)}.html"
        prev_, next_ = (mods[i - 1] if i > 0 else None), (mods[i + 1] if i + 1 < len(mods) else None)
        h.append("<span class='sw'>module "
                 + (f"<a id='mprev' class='arr' href='{target(prev_)}' title='{esc(prev_)} (←)'>◀</a>" if prev_ else "<span class='arr off'>◀</span>")
                 + "<select id='modsel'>" + "".join(f"<option value='{target(m)}'{' selected' if m == mod else ''}>{esc(m)}</option>" for m in mods)
                 + "</select>"
                 + (f"<a id='mnext' class='arr' href='{target(next_)}' title='{esc(next_)} (→)'>▶</a>" if next_ else "<span class='arr off'>▶</span>")
                 + "</span>")
    if image_nav:
        h.append(image_nav)
    h.append(f"<span class='right'><a href='{root}campaign/index.html'>all CCDs</a><a href='{root}campaign/attention.html'>needs "
             f"attention</a><a href='{root}campaign/phase1_summary.html'>phase summaries</a><a href='{root}summary.txt'>summary.txt</a>"
             f"<span class='tsz' title='text size (also in the exported PDF)'>text <button id='tsm'>A−</button><button id='tsp'>A+</button></span></span></nav>")
    return "".join(h)


def tabs(root, mod, nav, current, counts):
    items = [("summary", "Summary", f"{root}modules/{safe(mod)}.html")] + [
        (p, PHASES[p].split(" · ")[0], f"{root}modules/{safe(mod)}_phase{p}.html") for p in (1, 2, 3, "other")
        if p != "other" or "other" in nav["phases"].get(mod, [])]
    items += [(k, l, f"{root}modules/{safe(mod)}_{k}.html") for k, l in TOPICS]
    topic = {k for k, _ in TOPICS}
    return "<div class='tabs'>" + "".join(
        ("<span class='tsep'></span>" if k == TOPICS[0][0] else "")
        + f"<a class='{'on' if k == current else ('off' if k != 'summary' and k not in topic and k not in nav['phases'].get(mod, []) else '')}' "
        f"href='{u}'>{esc(l)}{f'<span class=n>{counts.get(k)}</span>' if counts.get(k) else ''}</a>" for k, l, u in items) + "</div>"


def thumbs(paths, out, root, caption=None):
    """a grid of plots (click: large, with the others of the grid)"""
    if not paths:
        return ""
    cap = caption or (lambda p: os.path.splitext(os.path.basename(p))[0])
    return "<div class='thumbs'>" + "".join(
        f"<a href='{root}{esc(os.path.relpath(p, out))}'><img src='{root}{esc(os.path.relpath(p, out))}' loading='lazy'>"
        f"<div class='cap'>{esc(cap(p))}</div></a>" for p in paths) + "</div>"


def review_block(title="Reviews and notes"):
    """the comment panel: stays on the right while the page scrolls (folds to a button); a comment records the section
    in view"""
    return (f"<aside id='rvp'><div class='rvh'><b>✎ {esc(title)}</b><button id='rvfold' title='fold / unfold the "
            f"comment panel'>fold</button></div><div class='rvs'>about: <span id='rvsec'>the whole page</span></div>"
            f"<div id='rv'></div></aside>")


def review_script(camp, module, tool, page_label, whole, page_id=None):
    return ("reviewsInit(" + json.dumps(dict(campaign=_campaign_id(camp), module=module, tool=tool, page=page_label,
                                              whole=whole, page_id=page_id)) + ");")


def phase_plots(out, m, p, stems):
    """[(section title, [png paths])] of the tools' plots for one module and phase (stems: its images)"""
    S = []
    rel = PHASE_STUDIES.get(p)
    want = lambda k: rel is None or k in rel

    def g(*pat):
        return sorted(glob.glob(os.path.join(out, *pat)))
    if want("tracks"):
        S.append(("Cluster widths vs energy (track gallery)", [x for s in stems for x in g("tracks", f"widths_{s}_*.png")]))
    if want("hist"):
        S.append(("Histograms (--hist)", [x for s in stems for x in g("hist", f"{s}_*.png")]))
    if want("correlated_noise"):
        S.append(("Correlated noise", g("correlated_noise", "synchro_*.png") + [x for s in stems for x in g("correlated_noise", f"{s}.png")]))
    if want("array_noise"):
        S.append(("Array noise and crosstalk (--array-noise)", g("array_noise", "*.png")))
    if want("illumination"):
        S.append(("Illumination (LED / hot wire)", g("illumination", "array.png") + g("illumination", f"ccd_{m}_*.png")))
    if want("skip_variance"):
        S.append(("Skip variance vs NDCMPRE", g("skip_variance", "*.png")))
    if want("scan"):
        S.append(("Scan / stability", g("scan", "*.png")))
    if p in (2, "other"):
        S.append(("Serial-register images", g("sr", f"{m}_ACM*.png")))
    return [(t, ps) for t, ps in S if ps]


def defect_maps(out, m):
    """[(group label, [png paths], href of its interactive defect map)] of a module: the median composite images of
    every group of images of one size (--defect-map) with the defects found"""
    res = []
    for d in sorted(glob.glob(os.path.join(out, "defects", f"{m}_ACM*")) + glob.glob(os.path.join(out, "defects", f"{m}@*_ACM*"))):
        if not os.path.isdir(d):
            continue
        pngs = sorted(glob.glob(os.path.join(d, "*.png")))
        page_ = os.path.join(d, "defect_map.html")
        res.append((os.path.basename(d), pngs, os.path.relpath(page_, out) if os.path.isfile(page_) else None))
    return res


# ---- home ----------------------------------------------------------------------------------------------------------
def best(ims, e, key, lowest=True):
    v = [(im["exts"][e][key], im) for im in ims if im["exts"].get(e, {}).get(key) is not None]
    if not v:
        return None, None
    return (min if lowest else max)(v, key=lambda t: t[0])


def latest(ims, e, key):
    for im in reversed(ims):
        x = im["exts"].get(e, {}).get(key)
        if x is not None:
            return x
    return None


def write_home(out, mods, by_mod, rows_of, camp):
    cards = []
    nv = {"pass": 0, "warn": 0, "fail": 0, "na": 0}
    for m in mods:
        ims = sorted(by_mod[m], key=lambda x: (x["t"] or datetime.datetime.min, x["stem"]))
        rw = rows_of.get(m, {})
        vs = [r["verdict"] for r in rw.values()]
        mv = "fail" if "fail" in vs else "warn" if "warn" in vs else "pass" if "pass" in vs else "na"
        boxes = []
        for e in EXTS:
            r = rw.get(e) or {}
            v = r.get("verdict", "na")
            if r:
                nv[v] = nv.get(v, 0) + 1
            dcb, _ = best(ims, e, "rate")
            nob, _ = best(ims, e, "noise")
            g = latest(ims, e, "gain")
            if not r and dcb is None and nob is None and g is None:
                continue
            reason = esc((r.get("reasons") or [[None, None, ""]])[0][2]) if r.get("reasons") else ""
            boxes.append(f"<a class='ext v-{v}' href='modules/{safe(m)}.html#{e}' title='{reason}'><div class='eh'><b>{e}</b>"
                         f"<span class='chip c-{v}'>{v}</span></div><div>DC <b>{f(dcb)}</b> <span class='u'>e-/pix/day</span></div>"
                         f"<div>noise <b>{f(nob)}</b> <span class='u'>e-</span></div><div>gain {f(g, 4)} <span class='u'>ADU/e-</span></div></a>")
        t0 = ims[0]["t"].strftime("%d %b") if ims and ims[0]["t"] else ""
        t1 = ims[-1]["t"].strftime("%d %b %Y") if ims and ims[-1]["t"] else ""
        cards.append(f"<div class='mod card v-{mv}'><a class='mh' href='modules/{safe(m)}.html'><b>{esc(m)}</b>"
                     f"<span class='muted small'>{len(ims)} image{'s' if len(ims) != 1 else ''}{' · ' + t0 + ' – ' + t1 if t0 else ''}</span></a>"
                     f"<div class='exts'>{''.join(boxes) or '<span class=muted>no data</span>'}</div></div>")
    body = (f"<h1>{esc(os.path.basename(os.path.abspath(out)))}</h1><div class='muted'>{len(mods)} module(s) · "
            f"{sum(len(v) for v in by_mod.values())} image(s) · updated {datetime.datetime.now():%d %b %Y %H:%M} · "
            f"<span class='chip c-pass'>{nv['pass']} pass</span> <span class='chip c-warn'>{nv['warn']} warn</span> "
            f"<span class='chip c-fail'>{nv['fail']} fail</span> <span class='small'>(limits are placeholders)</span></div>"
            f"<p class='muted small'>Each box: an extension's best (lowest) dark-current rate over its images (clusters removed, per "
            f"unbinned pixel per day: comparable between exposures and binnings), its best noise and latest gain, in its "
            f"verdict's colour. Click a module or an extension.</p>"
            f"<div class='mods'>{''.join(cards)}</div>"
            + "<div class='btns'><a class='btn' href='campaign/index.html'>all CCDs →</a><a class='btn' href='campaign/attention.html'>"
            "needs attention →</a><a class='btn' href='campaign/distributions.html'>distributions →</a><a class='btn' "
            "href='campaign/numbers.html'>every number →</a><a class='btn' href='campaign/studies.html'>studies over several modules →</a></div>")
    extra_css = (".mods{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(520px,1fr))}"
                 ".mod{padding:10px 12px}.mh{display:flex;justify-content:space-between;align-items:baseline;color:var(--fg);font-size:16px;margin-bottom:6px}"
                 ".exts{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}.ext{display:block;background:var(--bg);border:1px solid var(--line);border-radius:8px;"
                 "padding:6px 8px;color:var(--fg);font-size:12px}.ext:hover{border-color:var(--accent);text-decoration:none}.eh{display:flex;justify-content:space-between;margin-bottom:2px}"
                 ".u{color:var(--muted);font-size:10px}@media (max-width:600px){.mods{grid-template-columns:1fr}.exts{grid-template-columns:repeat(2,1fr)}}")
    page(os.path.join(out, "index.html"), "CICERO · " + os.path.basename(os.path.abspath(out)), f"<style>{extra_css}</style>" + body,
         "", topbar("", [("Home", None)]))


# ---- module page ---------------------------------------------------------------------------------------------------
PACKET_COLS = [("traces", "traces", ""), ("psd_traces", "PSD traces", ""), ("psd_sigma_adu", "PSD σ", "ADU"),
               ("psd_sigma_cds_adu", "PSD σ CDS", "ADU"), ("noise_single_adu", "single-skip noise", "ADU"),
               ("read_noise_e", "read noise", "e-"), ("gain", "gain", "ADU/e-")]


def trace_links(prows, phase, root):
    """[(label, href)] of the interactive trace view and noise spectrum of a module's traces in one phase: the Trace
    and the PSD tab of its page (packet/[phase<N>/]<module>_ACM<id>.html)"""
    out = []
    for r in prows or []:
        if (r.get("phase") or 1) != phase:
            continue
        v = r.get("values") or {}
        for _, href in r.get("links") or []:
            for lab, tab, ok in (("Trace", "trace0", v.get("traces")), ("PSD", "psd", v.get("psd_traces"))):
                x = (f"{lab} (interactive)", f"{root}packet/{href}#{tab}")
                if ok and x not in out:
                    out.append(x)
    return sorted(out, key=lambda x: x[0], reverse=True)


def packet_html(root, prows, phase=None, m=None):
    """Traces and noise spectra (level-0 traces, PSD traces) of a module: per phase (None: every phase, with a phase
    column) and extension the numbers, the verdict and its reasons, the interactive trace / spectrum pages. "" if none."""
    rows = sorted([r for r in prows or [] if phase is None or (r.get("phase") or 1) == phase],
                  key=lambda r: (str(r.get("phase") or 1), r["ext"]))
    if not rows:
        return ""
    cols = [c for c in PACKET_COLS if any((r.get("values") or {}).get(c[0]) is not None for r in rows)]
    h = ("<div class='tw'><table><tr>" + ("<th>phase</th>" if phase is None else "") + "<th>extension</th><th>CCD</th><th>verdict</th>"
         + "".join(f"<th>{esc(l)}{f' [{esc(u)}]' if u else ''}</th>" for _, l, u in cols) + "<th>notes</th></tr>")
    links = []
    for r in rows:
        v = r.get("verdict", "na")
        why = "; ".join(x[2] for x in r.get("reasons") or [] if len(x) > 2) or "–"
        e = r["ext"]
        h += ("<tr>" + (f"<td>{r.get('phase') or 1}</td>" if phase is None else "")
              + f"<td><span class='dot' style='background:{COLS.get(e, '#888')}'></span>{esc(e)}</td><td>{esc(r.get('ccd') or '')}</td>"
              f"<td><span class='chip c-{esc(v)}'>{esc(v)}</span></td>"
              + "".join(f"<td>{f((r.get('values') or {}).get(k))}</td>" for k, _, _ in cols) + f"<td class='small'>{esc(why)}</td></tr>")
        for _, href in r.get("links") or []:
            x = (r.get("phase") or 1, "packet/" + href)
            if x not in links:
                links.append(x)
    h += "</table></div>"
    btn = "".join(f"<a class='btn' href='{root}{esc(x)}'>interactive trace view and noise spectrum{f' (phase {p})' if phase is None and len(links) > 1 else ''} →</a>"
                  for p, x in links)
    for p_ in sorted({r.get("phase") or 1 for r in rows}, key=str):
        btn = "".join(f"<a class='btn' style='border-color:var(--accent)' href='{esc(u)}'>📈 {esc(l)}"
                      f"{f' (phase {p_})' if phase is None else ''} →</a>" for l, u in trace_links(rows, p_, root)) + btn
    return (h + (f"<div class='btns'>{btn}</div>" if btn else "")
            + "<div class='muted small'>PSD σ: the noise from the power spectrum of the PSD traces (CDS: after correlated "
              "double sampling); the trace view shows the raw waveform per pixel with the integration windows.</div>")


def analyses_html(out, root, m, camp, phase, mods):
    """the extra analyses (--analysis) of one phase (None: those without a phase): their text, table, plots and files;
    a file named <module>_... only on its module's pages"""
    if camp is None or not hasattr(camp, "data"):
        return ""
    import analyses as AN
    h = ""
    for name, res, d in AN.results(out, camp.data, phase):
        fs = sorted(x for x in os.listdir(d) if x != "result.json"
                    and not any(x.startswith(o + "_") for o in mods if o != m))
        pngs = [os.path.join(d, x) for x in fs if x.endswith(".png")]
        other = [x for x in fs if not x.endswith(".png")]
        tb = res.get("table") or {}
        h += (f"<details><summary>{esc(res.get('title') or name)} <span class='muted small'>({esc(name)}; "
              f"{res.get('n_inputs', 0)} input(s), {esc(str(res.get('made', ''))[:16].replace('T', ' '))})</span></summary>"
              + (f"<div class='small' style='color:var(--fail)'>failed: {esc(res['error'])} (logs/analysis_{esc(name)}.log)</div>"
                 if res.get("error") else "")
              + "".join(f"<div class='small'>{esc(x)}</div>" for x in res.get("text") or [])
              + (("<div class='tw'><table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in tb.get("head") or []) + "</tr>"
                  + "".join("<tr>" + "".join(f"<td>{esc(f(c) if isinstance(c, float) else c)}</td>" for c in r) + "</tr>"
                            for r in tb.get("rows") or []) + "</table></div>") if tb.get("rows") else "")
              + thumbs(pngs, out, root)
              + (("<div class='small'>" + " · ".join(f"<a href='{root}{esc(os.path.relpath(os.path.join(d, x), out))}'>{esc(x)}</a>"
                                                    for x in other) + "</div>") if other else "")
              + "</details>")
    return h


def tool_reports(rows):
    """{tool label: [[name, href]]} of a module's CCD rows (relative to the campaign folder), and the tools' overviews"""
    out = {}
    for e, r in sorted(rows.items()):
        for lab, t in (r.get("tools") or {}).items():
            L = out.setdefault((lab, t.get("tool")), {"overview": t.get("href"), "reports": []})
            for name, href in t.get("reports") or []:
                item = [f"{e}: {name}", href]
                if item not in L["reports"]:
                    L["reports"].append(item)
    return out


def write_module(out, m, ims, per_phase, rows, nav, camp, reviews):
    root = "../"
    counts = {"summary": None, **{p: len(sum((d["images"] for d in dss), [])) for p, dss in per_phase.items()}}
    cards = []
    for e in EXTS:
        r = rows.get(e) or {}
        if not r and not any(e in im["exts"] for im in ims):
            continue
        v = r.get("verdict", "na")
        dcb, imb = best(ims, e, "rate")
        nob, imn = best(ims, e, "noise")
        lines = [("best dark-current rate (clusters removed)", f"{f(dcb)} e-/pix/day" + (f"<div class='muted small'>{esc(imb['label'])}</div>" if imb else "")),
                 ("dark current, latest (clusters removed)", f"{f(latest(ims, e, 'dc_m'))} e-/pix"),
                 ("best noise", f"{f(nob)} e-" + (f"<div class='muted small'>{esc(imn['label'])}</div>" if imn else "")),
                 ("gain (latest)", f"{f(latest(ims, e, 'gain'), 4)} ADU/e-"),
                 ("hot columns (latest)", f(latest(ims, e, "hot_columns"))),
                 ("CTI x / y (latest, first look)", f"{f(latest(ims, e, 'cti_x'))} / {f(latest(ims, e, 'cti_y'))}"),
                 ("events vs other CCDs (latest)", f(latest(ims, e, "event_ratio"))),
                 ("serial-register dark charge (latest)", f"{f(latest(ims, e, 'sr_dc'))} e-/pix")]
        pv = r.get("values") or {}
        if pv.get("packet.psd_sigma_adu") is not None or pv.get("packet.traces"):       # traces / PSD traces
            lines.append(("PSD σ / CDS (traces)", f"{f(pv.get('packet.psd_sigma_adu'))} / {f(pv.get('packet.psd_sigma_cds_adu'))} ADU"
                          + f"<div class='muted small'>{f(pv.get('packet.traces'))} trace(s), {f(pv.get('packet.psd_traces'))} PSD trace(s)</div>"))
        reasons = r.get("reasons") or []
        rs = "".join(f"<li><span class='chip c-{x[0]}'>{x[0]}</span> {esc(x[2])}</li>" for x in reasons[:3])
        more = "".join(f"<li><span class='chip c-{x[0]}'>{x[0]}</span> {esc(x[2])}</li>" for x in reasons[3:])
        cards.append(f"<div class='card v-{v}' id='{e}'><h3><span class='dot' style='background:{COLS[e]}'></span>{e} "
                     f"{esc(r.get('ccd') or '')} <span class='chip c-{v}'>{v}</span></h3><table>"
                     + "".join(f"<tr><td>{a}</td><td style='text-align:left'>{b}</td></tr>" for a, b in lines) + "</table>"
                     + (f"<ul class='small'>{rs}</ul>" if rs else "<div class='muted small'>no findings</div>")
                     + (f"<details><summary>{len(reasons) - 3} more finding(s)</summary><ul class='small'>{more}</ul></details>" if more else "")
                     + "</div>")
    pc = []
    prows = nav.get("packet", {}).get(m, [])
    for p in (1, 2, 3, "other"):
        dss = per_phase.get(p)
        ntr = [sum(int((r.get("values") or {}).get(k) or 0) for r in prows if (r.get("phase") or 1) == p)
               for k in ("traces", "psd_traces")]
        if not dss and any(ntr):                            # traces / PSD traces only
            pc.append(f"<a class='card' style='display:block;color:var(--fg)' href='{safe(m)}_phase{p}.html'><h3>{esc(PHASES[p])} →</h3>"
                      f"<div class='small'>{ntr[0]} trace(s) · {ntr[1]} PSD trace(s) · no image yet</div></a>")
            continue
        if not dss:
            if p != "other":
                pc.append(f"<div class='card v-na'><h3>{esc(PHASES[p])}</h3><div class='muted small'>no data yet (run with "
                          f"<code>--phase {p}</code>)</div></div>")
            continue
        ims_p = [im for d in dss for im in d["images"]]
        a, b = ims_p[0]["t"], ims_p[-1]["t"]
        pc.append(f"<a class='card' style='display:block;color:var(--fg)' href='{safe(m)}_phase{p}.html'><h3>{esc(PHASES[p])} →</h3>"
                  f"<div class='small'>{len(dss)} dataset(s) · {len(ims_p)} image(s)"
                  + (f" · {ntr[0]} trace(s) · {ntr[1]} PSD trace(s)" if any(ntr) else "")
                  + (f" · {a:%d %b %H:%M} – {b:%d %b %H:%M}" if a and b else "") + "</div><ul class='small muted'>"
                  + "".join(f"<li>{esc(d['label'])}</li>" for d in dss[:4]) + (f"<li>… {len(dss) - 4} more</li>" if len(dss) > 4 else "")
                  + "</ul></a>")
    rep = tool_reports(rows)
    rep_html = "".join(f"<details><summary>{esc(lab)}</summary><div class='small'>"
                       + " · ".join(f"<a href='{root}{esc(h)}'>{esc(n)}</a>" for n, h in L["reports"]) + "</div></details>"
                       for (lab, _), L in sorted(rep.items()))
    acm = next((im["acm"] for im in ims), "")
    body = (f"<style>.pc{{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(420px,1fr))}}.pc table{{width:100%}}"
            f".pc td{{white-space:normal}}.pc td:first-child{{width:48%}}</style>"
            f"<h1>{esc(m)}</h1><div class='muted'>ACM {esc(acm)} · {len(ims)} image(s)</div>"
            f"<h2>Performance by extension</h2><div class='pc'>{''.join(cards)}</div>"
            f"<h2>Commissioning phases</h2><div class='grid'>{''.join(pc)}</div>"
            f"<h2>Over time</h2><div class='row2' id='tr'></div>"
            + (f"<h2>Additional analyses (every phase)</h2>{an}" if (an := analyses_html(out, root, m, camp, None, nav["mods"])) else "")
            + review_block()
            + (f"<h2>Reports</h2>{rep_html}" if rep_html else ""))
    td = [dict(t=im["t"].timestamp() * 1000 if im["t"] else None, lab=im["label"], phase=str(im["phase"]),
               exts={e: {k: x.get(k) for k in ("dc_m", "rate", "noise", "gain")} for e, x in im["exts"].items() if "gain" in x})
          for im in ims if im["t"]]
    script = ("const TD=" + json.dumps(td, default=str) + ";const EXS=['EXT1','EXT2','EXT3','EXT4'];"
              "const ser=k=>EXS.map(e=>({name:e,c:col(e),pts:TD.filter(d=>d.exts[e]).map(d=>({t:d.t,y:d.exts[e][k],lab:d.lab+' · phase '+d.phase}))}));"
              "document.getElementById('tr').innerHTML=trend(ser('rate'),'Dark-current rate, clusters removed','e-/pix/day')+trend(ser('dc_m'),'Dark current, clusters removed','e-/binned pix')"
              "+trend(ser('noise'),'Noise','e-')+trend(ser('gain'),'Gain','ADU/e-');"
              + review_script(camp, m, "module", f"module {m}", "whole module"))
    page(os.path.join(out, "modules", f"{safe(m)}.html"), f"{m} · CICERO", body, root,
         topbar(root, [("Home", f"{root}index.html"), (m, None)], m, nav, "module"), tabs(root, m, nav, "summary", counts),
         script, reviews=True)


def _campaign_id(camp):
    try:
        return camp.data.get("id", "")
    except Exception:
        return ""


COLS = {"EXT1": "#0072B2", "EXT2": "#E69F00", "EXT3": "#009E73", "EXT4": "#CC79A7"}


# ---- phase page ----------------------------------------------------------------------------------------------------
def composites(out, m):
    """[(image type label, [png paths], energy rows)] of the Fe-55 composites of a module (the plots with all four
    extensions; each extension's own plots stay in the folder)"""
    res = []
    for d in sorted(glob.glob(os.path.join(out, "composite*", "Fe_55_Analysis_Plots", m, "*"))):
        pngs = sorted(glob.glob(os.path.join(d, "compare", "*.png")))
        rows = []
        es = os.path.join(d, "energy_summary.csv")
        if os.path.isfile(es):
            rows = [l.strip().split(",") for l in open(es) if l.strip()]
        if pngs or rows:
            res.append((os.path.relpath(d, out), pngs, rows))
    return res


def composite_html(out, m, root, comp):
    h = ""
    for lab, pngs, erows in comp:
        t = ("<div class='tw'><table>" + "".join("<tr>" + "".join((f"<th>{esc(c)}</th>" if i == 0 else f"<td>{esc(c)}</td>") for c in r) + "</tr>"
                                                 for i, r in enumerate(erows)) + "</table></div>") if erows else ""
        name = lab.split(os.sep)[-1].replace(f"_{m}_list", "").replace("_", " ")
        h += (f"<details><summary>{esc(name)}: K-alpha / K-beta fits front and back, CTI, composite images "
              f"({len(pngs)} plots)</summary>{t}"
              + thumbs(pngs, out, root, lambda x: x.split(os.sep)[-2].replace("compare", "all") + " · "
                       + os.path.splitext(os.path.basename(x))[0].replace("_", " ")) + "</details>")
    return h


def defects_html(out, root, groups):
    h = ""
    for lab, pngs, href in groups:
        size = lab.split("_", 2)[-1] if lab.count("_") >= 2 else lab
        h += (f"<details><summary>{esc(size.replace('_', ' · '))} ({len(pngs)} plots)</summary>"
              + (f"<div class='btns'><a class='btn' href='{root}{esc(href)}'>interactive defect map (zoom, defects list) →</a></div>" if href else "")
              + thumbs(pngs, out, root) + "</details>")
    return h


CARD_JS = r"""const DS=__DATA__,EX=["EXT1","EXT2","EXT3","EXT4"];let tag="masked";
function unit(d,v){const u=document.getElementById("unit")?.value||"bin";if(v==null)return null;if(u==="bin")return v;const px=v/((d.params.npbin||1)*(d.params.nsbin||1));if(u==="pix")return px;
 const t=(d.params.exposure||0)+(d.params.readout||0)/2;return t>0?px*86400/t:null;}
function ul(){const u=document.getElementById("unit")?.value||"bin";return u==="bin"?"dark current [e-/binned pix]":u==="pix"?"dark current [e-/unbinned pix]":"dark current [e-/pix/day]";}
function card(d){const mm=d.means,anyR=EX.some(e=>mm[e]&&mm[e].resolved);if(!anyR){
 const im=d.images.map(i=>`<a href="../image/${encodeURIComponent(i.stem)}.html">${esc(i.label)}</a>`).join(" · ");
 return `<div class="card" id="${d.id}"><h3>${esc(d.label)}</h3><div class="muted">The electron peaks are not resolved (e.g. 1-skip images): no dark current is measured. Noise and gain: ${EX.filter(e=>mm[e]).map(e=>`${e} ${f(mm[e].noise)} e- / ${f(mm[e].gain,4)}`).join(" · ")}. Open the image for the picture and every number.</div><details><summary>Images (${d.images.length})</summary><div class="small">${im}</div></details></div>`;}
 const pts=EX.filter(e=>mm[e]).map(e=>({y:mm[e].resolved?mm[e].dc_m:null,e:mm[e].dc_m_sd,y2:mm[e].resolved?mm[e].dc:null,c:col(e),lab:e,short:e}));
 const tb=`<div class="tw"><table><tr><th>extension</th><th>DC, clusters removed [e-/pix]</th><th>DC, all pixels</th><th>rate [e-/pix/day]</th><th>noise [e-]</th><th>gain [ADU/e-]</th><th>CTI x / y</th><th>events / Mpix</th><th>images</th></tr>${EX.filter(e=>mm[e]).map(e=>{const x=mm[e];
  return `<tr><td><span class="dot" style="background:${col(e)}"></span>${e}</td><td>${x.resolved?f(x.dc_m,4)+(x.dc_m_sd!=null?" ± "+f(x.dc_m_sd,2):""):"<span class=muted>not resolved</span>"}</td><td>${x.resolved?f(x.dc,4):"–"}</td><td>${f(x.rate)}</td><td>${f(x.noise)}</td><td>${f(x.gain,4)}</td><td>${f(x.cti_x)} / ${f(x.cti_y)}</td><td>${f(x.events)}</td><td>${x.n}</td></tr>`;}).join("")}</table></div><div class="muted small">means over the dataset's images (± their spread)</div>`;
 const im=d.images.map(i=>`<a href="../image/${encodeURIComponent(i.stem)}.html">${esc(i.label)}</a>`).join(" · ");
 const hs=Object.keys(d.hist).length?hists(EX.filter(e=>d.hist[e]).map(e=>({name:e,c:col(e),h:d.hist[e]})),tag,"Pixel charge, all extensions (latest image, "+(tag==="masked"?"clusters removed":"all pixels")+")"):"";
 return `<div class="card" id="${d.id}"><h3>${esc(d.label)}</h3><div class="row2"><div>${dots([{name:"",pts}],"Dark current by extension","dark current [e-/pix]",null)}</div><div>${hs}</div></div>${tb}
  ${d.series.length>1?`<div class="row2">${trend(EX.map(e=>({name:e,c:col(e),pts:d.series.filter(q=>q.exts[e]&&q.t).map(q=>({t:q.t,y:q.exts[e].dc_m,lab:q.lab}))})),"Dark current (clusters removed) over the dataset","e-/pix")}${trend(EX.map(e=>({name:e,c:col(e),pts:d.series.filter(q=>q.exts[e]&&q.t).map(q=>({t:q.t,y:q.exts[e].noise,lab:q.lab}))})),"Noise over the dataset","e-")}</div>`:""}
  ${d.fits.length?`<h3>Dark-current fits of the latest image (all pixels | clusters removed)</h3><div class="thumbs">${d.fits.map(x=>`<a href="../${x}"><img src="../${x}" loading="lazy"><div class="cap">${esc(x.split("_").pop().replace(".png",""))}</div></a>`).join("")}</div>`:""}
  ${Object.keys(d.sr||{}).length?`<details><summary>Dark charge along the serial register (latest image)</summary>${srplot(d.sr,d.params)}</details>`:""}
  <details><summary>Images (${d.images.length})</summary><div class="small">${im}</div></details></div>`;}
"""


def _dec(e):
    """an array written by packet_report.enc"""
    import base64 as b64
    import gzip as gz
    raw = gz.decompress(b64.b64decode(e["b64"]))
    if e["dtype"] == "i4d":
        return np.cumsum(np.frombuffer(raw, "<i4").astype(np.int64))
    return np.frombuffer(raw, {"u1": np.uint8, "f4": "<f4", "f8": "<f8"}[e["dtype"]])


def _runs(mask):
    """[(start, end)] of the True runs of a boolean array"""
    m = np.asarray(mask, bool)
    if not m.size:
        return []
    d = np.diff(m.astype(np.int8))
    st, en = list(np.where(d == 1)[0] + 1), list(np.where(d == -1)[0] + 1)
    if m[0]:
        st.insert(0, 0)
    if m[-1]:
        en.append(m.size)
    return list(zip(st, en))


def skip_zoom(rd, ru, n=6):
    """the first n skips of the trace (the first pixel read): (i0, i1, rd runs, ru runs, skips shown), the runs as
    (start, end) sample indices relative to i0; a margin of half a skip cycle on both sides. None without RD / RU
    windows. The readout starts well after the trace does (~8 ms in the 2026 demo traces), so the first milliseconds
    of a trace hold no skip."""
    rdr, rur = _runs(rd), _runs(ru)
    if not rdr or not rur:
        return None
    r0 = rdr[0][0]
    after = [r for r in rur if r[0] > r0]
    if not after:
        return None
    k = min(n, len(after))
    period = (rdr[1][0] - rdr[0][0]) if len(rdr) > 1 else (after[0][1] - r0)
    i0 = max(0, r0 - period // 2)
    i1 = min(len(rd), after[k - 1][1] + period // 2)
    rel = lambda rr: [[int(a - i0), int(b - i0)] for a, b in rr if b > i0 and a < i1]
    return i0, i1, rel(rdr), rel(rur), k


def trace_stills(camp, prows, nbin=700, t_us=2500.0):
    """small arrays of each extension's trace and PSD trace for the PDF: {ext: dict(trace=dict(t, mn, mx, rd, ru, file),
    psd=dict(f, a, sigma, sigma_cds, file))} - the trace: min / max of the first 2.5 ms per bin and the mean of its
    pedestal (RD) and signal (RU) samples; the PSD: the averaged spectrum, log-binned"""
    import packet_report as PR
    out = {}
    if camp is None:
        return out
    for r in prows or []:
        for f_ in sorted({x[0] for x in ((r.get("history") or {}).get("rows") or [])}):
            n = os.path.basename(f_)
            if not n.startswith(("trace_", "psd_")):
                continue
            for it in camp.load_record("packet", n) or []:
                res = it.get("res") or {}
                if "values" not in res or not it.get("ext"):
                    continue
                e = f"EXT{it['ext']}"
                try:
                    v = _dec(res["values"]).astype(float)
                    if n.startswith("psd_"):
                        fq, am = PR.logbin(_dec(res["wf"]).astype(float), _dec(res["wa"]).astype(float), 300)
                        out.setdefault(e, {})["psd"] = dict(f=[round(float(x), 1) for x in fq], a=[float(f"{x:.4g}") for x in am],
                                                            sigma=res.get("sigma_adu"), sigma_cds=res.get("sigma_cds"), file=n)
                    else:
                        k = min(len(v), int(t_us / res["dt_us"]))
                        rd, ru = _dec(res["rd"])[:k].astype(bool), _dec(res["ru"])[:k].astype(bool)
                        idx = np.minimum((np.arange(k) * nbin) // max(k, 1), nbin - 1)
                        mn = np.full(nbin, np.inf)
                        mx = np.full(nbin, -np.inf)
                        np.minimum.at(mn, idx, v[:k])
                        np.maximum.at(mx, idx, v[:k])

                        def mean_of(mask):
                            c = np.bincount(idx[mask], minlength=nbin)
                            sm = np.bincount(idx[mask], v[:k][mask], minlength=nbin)
                            return [round(float(a / b), 1) if b else None for a, b in zip(sm, c)]
                        out.setdefault(e, {})["trace"] = dict(t=round(k * res["dt_us"], 1), mn=[float(x) for x in mn],
                                                              mx=[float(x) for x in mx], rd=mean_of(rd), ru=mean_of(ru), file=n)
                        z = skip_zoom(_dec(res["rd"]).astype(bool), _dec(res["ru"]).astype(bool))
                        if z:                        # the first skips at full resolution (every sample)
                            i0, i1, zrd, zru, nk = z
                            out[e]["zoom"] = dict(t0=round(i0 * res["dt_us"], 2), dt=res["dt_us"], v=[int(x) for x in v[i0:i1]],
                                                  rd=zrd, ru=zru, n=nk, file=n)
                except Exception:                    # an old or damaged record: that plot is left out of the PDF
                    continue
    return out


def write_phase(out, m, p, dss, rows, nav, camp=None, info=None):
    root = "../"
    counts = {}
    for q in nav["phases"].get(m, []):
        counts[q] = None
    data = []
    for d in dss:
        latest_im = d["images"][-1]
        fits = [os.path.relpath(x, out) for x in (os.path.join(out, "dc_fits", f"{latest_im['stem']}_{e}.png") for e in EXTS)
                if os.path.isfile(x)]
        data.append(dict(id=d["id"], label=d["label"], means=mean_exts(d["images"]), fits=fits,
                         series=[dict(t=im["t"].timestamp() * 1000 if im["t"] else None, lab=im["label"].split(" · ")[0],
                                      exts={e: {k: x.get(k) for k in ("dc_m", "noise")} for e, x in im["exts"].items() if "gain" in x})
                                 for im in d["images"]],
                         images=[dict(stem=im["stem"], label=im["label"].split(" · ")[0]) for im in d["images"]],
                         hist={e: (latest_im["exts"].get(e) or {}).get("hist") for e in EXTS if (latest_im["exts"].get(e) or {}).get("hist")},
                         sr={e: (latest_im["exts"].get(e) or {}).get("sr") for e in EXTS if (latest_im["exts"].get(e) or {}).get("sr")},
                         params=d["images"][0]["params"], latest=latest_im["stem"]))
    rel_tools = PHASE_TOOLS.get(p)
    rep = {k: v for k, v in tool_reports(rows).items() if rel_tools is None or k[1] in rel_tools}
    rep_html = "".join(f"<details><summary>{esc(lab)}</summary><div class='small'>"
                       + " · ".join(f"<a href='{root}{esc(h)}'>{esc(n)}</a>" for n, h in L["reports"]) + "</div></details>"
                       for (lab, _), L in sorted(rep.items()))
    st_html = "".join(f"<a class='btn' href='{safe(m)}_{k}.html'>{esc(l)}: every image of {esc(m)} →</a>" for k, l in TOPICS)
    stems = [im["stem"] for d in dss for im in d["images"]]
    sizes = {f"{im['params']['nrow']}x{im['params']['ncol']}_{im['params']['npbin']}x{im['params']['nsbin']}"
             for d in dss for im in d["images"]}
    types = {mm.group(1) for s_ in stems for mm in [re.search(r"(Image_\d+)", s_)] if mm}
    comp = [c for c in composites(out, m)
            if p == "other" or any(os.path.basename(c[0]).startswith(t + "_") for t in types)]
    comp_html = composite_html(out, m, root, comp)
    if not comp_html:
        comp_html = ("<div class='muted small'>Not made for this module yet. The group's Fe-55 / Am-241 composite (K-alpha / K-beta "
                     "fits front and back per CCD, CTI, composite cluster images) runs on the images of a run whose names "
                     "contain Image_&lt;N&gt;:</div><div class='cmd'><code id='cc'>run_CICERO images.txt --composite --module-list modules.csv"
                     + (f" --phase {p}" if p != "other" else "") + " --campaign .</code><button onclick=\"navigator.clipboard&&"
                     "navigator.clipboard.writeText(document.getElementById('cc').textContent)\">copy</button></div>")
    dm_html = defects_html(out, root, [g for g in defect_maps(out, m)            # the groups of this phase's images
                                       if p == "other" or any(g[0].endswith("_" + z) for z in sizes)])
    if not dm_html:
        dm_html = ("<div class='muted small'>None for this module yet: the median composite of every group of images of one "
                   "size, with hot / cold columns and pixels (the group's Image_4 method; best with >= 6 full-array images). "
                   "Made by <code>--defect-map</code> (on in every <code>--phase</code>).</div>")
    pk_html = packet_html(root, nav.get("packet", {}).get(m), p, m)
    an_html = analyses_html(out, root, m, camp, p if p != "other" else None, nav["mods"]) if p != "other" else ""
    plots_html = "".join(f"<details><summary>{esc(t)} ({len(ps)})</summary>{thumbs(ps, out, root)}</details>"
                         for t, ps in phase_plots(out, m, p, stems))
    ph = PHASES[p].split(" · ")[0]
    prows = [r for r in nav.get("packet", {}).get(m) or [] if (r.get("phase") or 1) == p]
    sec_plots = phase_plots(out, m, p, stems)
    used, ds_used = set(), set()
    ds_of_stem = {im["stem"]: d["id"] for d in dss for im in d["images"]}

    def ds_box(files):
        ids = sorted({ds_of_stem[x] for x in files if x in ds_of_stem}, key=[d["id"] for d in dss].index)
        ds_used.update(ids)
        return f"<div class='dsin' data-ds='{','.join(ids)}'></div>" if ids else ""

    def plots_of(*starts):
        h = ""
        for t, ps in sec_plots:
            if any(t.startswith(w) for w in starts):
                used.add(t)
                h += f"<details><summary>{esc(t)} ({len(ps)})</summary>{thumbs(ps, out, root)}</details>"
        return h

    def tab_link(k):
        return f"<a class='btn' href='{safe(m)}_{k}.html'>{esc(dict(TOPICS)[k])} tab: every image of {esc(m)} →</a>"

    def evidence(key, files):
        """what a step shows when it is unfolded"""
        if key in ("trace", "psd"):
            return pk_html or "<div class='muted small'>No traces in this phase yet.</div>"
        if key == "ser":
            return basic_html(dss, p) + "<div class='btns'>" + tab_link("noise") + "</div>"
        if key == "noise":
            return plots_of("Correlated noise", "Array noise") + "<div class='btns'>" + tab_link("noise") + "</div>"
        if key == "tracks":
            return plots_of("Cluster widths") + "<div class='btns'>" + tab_link("clusters") + "</div>"
        if key == "anomalies":
            return (f"<h3>Fe-55 / Am-241 composite (K-alpha / K-beta, CTI)</h3>{comp_html}"
                    "<div class='btns'>" + tab_link("defects") + "</div>")
        if key == "hot":
            return f"<h3>Composite images and defect maps</h3>{dm_html}" + "<div class='btns'>" + tab_link("defects") + "</div>"
        if key == "skipvar":
            return plots_of("Skip variance") + ds_box(files)
        if key == "led":
            return plots_of("Illumination") or "<div class='muted small'>LED / hot-wire images are analysed with <code>--illumination</code>.</div>"
        if key in ("drift", "scans", "cycles"):
            return plots_of("Scan") + "<div class='btns'>" + tab_link("dc") + tab_link("noise") + "</div>"
        return ds_box(files)

    steps = (info or {}).get("step_rows") or []
    rows_html = ""
    for i, (key, label, look, files, res) in enumerate(steps):
        ev = evidence(key, files)
        first = esc(res[0]) if res else ""
        rows_html += (f"<details class='step' id='st_{key}'><summary><span class='sn'>{i + 1}</span><span class='sl'>{esc(label)}</span>"
                      f"<span class='chip c-{'pass' if files else 'na'}'>{'data' if files else 'no data yet'}</span>"
                      f"<span class='ckst' id='cs_{key}'></span><span class='sr1 small muted'>{first}</span></summary>"
                      f"<div class='sb'>" + (f"<div class='small'>{'<br>'.join(esc(r) for r in res)}</div>" if res else "")
                      + f"<div class='small muted'>look at: {esc(look)}</div>{ev}"
                      f"<div class='ckbox'><b>Normal?</b> <span class='small muted'>✔ approved = YES · ▲ concern or ✖ rejected = NO; "
                      f"say what you saw</span><div class='ck' data-key='{key}'></div></div></div></details>")
    other_ds = [d["id"] for d in dss if d["id"] not in ds_used]
    more = ""
    if other_ds:
        more += (f"<details{' open' if not steps else ''}><summary>{'Datasets' if not steps else 'Other data in this phase'} "
                 f"({len(other_ds)})</summary><div class='dsin' data-ds='{','.join(other_ds)}'></div></details>")
    if len(dss) > 1:
        more += "<details><summary>All datasets of this phase compared</summary><div id='cmp'></div></details>"
    if not steps:
        more += (f"<details><summary>Traces and noise spectra</summary>{pk_html}</details>" if pk_html else "")
        more += f"<details><summary>Composite images and defect maps</summary>{dm_html}</details>"
        more += f"<details><summary>Fe-55 / Am-241 composite</summary>{comp_html}</details>"
    more += "".join(f"<details><summary>{esc(t)} ({len(ps)})</summary>{thumbs(ps, out, root)}</details>"
                    for t, ps in sec_plots if t not in used)
    if an_html:
        more += f"<details><summary>Additional analyses</summary>{an_html}</details>"
    if rep_html:
        more += f"<details><summary>Full reports</summary>{rep_html}</details>"
    n_data = sum(1 for x in steps if x[3])
    head = (f"{n_data} of {len(steps)} steps of the plan have data · <span id='nck'></span>" if steps else
            (f"{len(dss)} dataset(s) · {sum(len(d['images']) for d in dss)} image(s)" if dss else "No data in this phase yet."))
    body = (f"<h1>{esc(m)} · {esc(PHASES[p])}</h1><div class='muted'>{head}</div>"
            f"<div class='btns'><a class='btn' href='{safe(m)}.html'>← {esc(m)} summary</a>"
            + ("<button class='btn' id='pdfb' style='border-color:var(--accent)'>⬇ Export PDF</button>"
               "<button class='btn' id='exp'>⬇ Export summary (.txt)</button>" if info else "")
            + (f"<a class='btn' href='{root}summaries/phase{p}/{esc(info['file'][:-4])}.pdf'>PDF of the last --export-summary</a>"
               if info and os.path.isfile(os.path.join(out, "summaries", f"phase{p}", info["file"][:-4] + ".pdf")) else "")
            + "<span class='small muted' style='align-self:center'>histograms: <select class='tg'><option value='masked'>clusters "
              "removed</option><option value='unmasked'>all pixels</option></select></span></div>"
            + (f"<div class='small muted noprint'>The steps of the commissioning plan. Click a step to see its data and plots and to "
               f"check it.</div><div class='steps'>{rows_html}</div>" if steps else "")
            + (f"<h2>More in this phase</h2>{more}" if more else "")
            + "<div id='printdoc'></div>"
            + review_block(f"Comments: {ph}"))
    css = (".steps{margin-top:8px}.step{border:1px solid var(--line);border-radius:8px;margin:6px 0;background:var(--panel)}"
           ".step>summary{display:flex;gap:10px;align-items:center;padding:8px 12px;color:var(--fg);font-weight:600;list-style:none}"
           ".step>summary::-webkit-details-marker{display:none}.step>summary:before{content:'▸';color:var(--accent)}.step[open]>summary:before{content:'▾'}"
           ".step .sn{color:var(--muted);min-width:18px}.step .sl{flex:0 1 auto}.step .sr1{margin-left:auto;font-weight:400;text-align:right;max-width:40%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}"
           ".step .sb{padding:4px 14px 12px;border-top:1px solid var(--line)}.ckst{font-size:12px;font-weight:700}.ck-yes{color:var(--pass)}"
           ".ck-no{color:var(--fail)}.ck-none{color:var(--muted);font-weight:400}.ckbox{margin-top:10px;padding:8px 10px;border:1px dashed var(--line);border-radius:8px}"
           "@media print{.top,.tabs,#rvp,main>*:not(#printdoc){display:none!important}#printdoc{display:block!important}"
           "body{background:#fff;color:#000}main{margin:0!important;max-width:none;zoom:1!important;padding:0}"
           "#printdoc{font-size:calc(10.5pt*var(--ts,1));color:#000}#printdoc h1{font-size:1.6em;margin:0 0 .3em}#printdoc h2{font-size:1.25em;margin:.2em 0 .4em}"
           "#printdoc h3{font-size:1.05em;margin:.6em 0 .2em}.pp{break-before:page}.pp.first{break-before:auto}"
           ".quad{display:grid;grid-template-columns:1fr 1fr;gap:6pt}.quad svg{width:100%;height:auto;border:1px solid #bbb;border-radius:4px;background:#fff}"
           ".nz{margin:.4em 0}.hdr{font-family:monospace;font-size:.66em;column-count:4;column-gap:1em;line-height:1.25;overflow-wrap:anywhere}.hdr div{break-inside:avoid}"
           ".imgq figure{margin:0}.imgq img.wide{height:1.5in;object-fit:fill}.imgq .w{color:#666;font-size:.85em}.imgq img{width:100%;max-height:3.2in;object-fit:contain;border:1px solid #bbb;background:#000;image-rendering:pixelated}"
           ".imgq .noimg{height:1.2in;border:1px solid #bbb;display:flex;align-items:center;justify-content:center;color:#666}"
           ".hdr .w{color:#666}.hdr.big{column-count:3}.hdr.bigger{column-count:2}.cm{margin:.25em 0;break-inside:avoid}.cm .w{color:#555;font-size:.85em}.ckl td{border:none;padding:1px 10px 1px 0;font-size:1em;white-space:normal}}")
    def hdr(meta):
        return [[k, str(v)] for k, v in (meta or {}).items() if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 70
                and k not in ("COMMENT", "HISTORY", "")]
    rep = []
    for d in dss:                                     # the report: the latest image of each dataset
        im = d["images"][-1]
        rep.append(dict(stem=im["stem"], label=d["label"], header=hdr(im.get("meta")),
                        wide=(im["params"].get("ncol") or 1) / max(im["params"].get("nrow") or 1, 1) > 6,
                        imgs={e: f"../image/data/{im['stem']}_{e}.png" for e in EXTS
                              if os.path.isfile(os.path.join(out, "image", "data", f"{im['stem']}_{e}.png"))},
                        exts={e: {k: x.get(k) for k in ("dc_m", "dc_m_err", "noise", "gain", "resolved", "hist")}
                              for e, x in im["exts"].items() if "gain" in x}))
    noise = []
    for r in sorted(prows, key=lambda r: r["ext"]):
        v = r.get("values") or {}
        if v.get("psd_traces"):
            noise.append(f"{r['ext']}: PSD σ {f(v.get('psd_sigma_adu'))} ADU, σ CDS {f(v.get('psd_sigma_cds_adu'))} ADU")
    for d in dss:
        xs = [f"{e} {f(x.get('noise'))} e-" + (f" ({f(x['noise'] * x['gain'])} ADU)" if x.get("noise") is not None and x.get("gain") else "")
              for e, x in mean_exts(d["images"]).items() if x]
        if xs:
            noise.append(f"{d['label']}: noise " + " · ".join(xs))
    sd = dict(m=m, p=p, stems=(info or {}).get("stems") or stems, text=(info or {}).get("text") or "",
              file=(info or {}).get("file") or "", keys=[x[0] for x in steps], labels=[x[1] for x in steps],
              title=f"{m} · {PHASES[p]}", rep=rep, noise=noise, stills=trace_stills(camp, prows), cid=_campaign_id(camp) if camp is not None else "")
    script = r"""__CARDJS__
function draw(){if(!DS.length)return;
 document.querySelectorAll(".dsin").forEach(el=>{const ids=el.dataset.ds.split(",");el.innerHTML=DS.filter(d=>ids.includes(d.id)).map(card).join("");});
 document.querySelectorAll(".tg").forEach(tg=>{tg.value=tag;tg.onchange=()=>{tag=tg.value;draw();};});
 const c=document.getElementById("cmp");if(c&&DS.length>1){const u=document.getElementById("unit")?.value||"bin";
  const groups=DS.map((d,i)=>({name:`#${i+1}`,sub:`${d.params.npbin}x${d.params.nsbin} · ${d.params.ndcm} sk`,pts:EX.filter(e=>d.means[e]).map(e=>({y:d.means[e].resolved?unit(d,d.means[e].dc_m):null,e:null,c:col(e),lab:`#${i+1} ${e}`,short:e.replace("EXT","")}))}));
  c.innerHTML=`<div class="small muted">units: <select id="unit"><option value="bin">per recorded pixel</option><option value="pix">per unbinned pixel (/ NPBIN × NSBIN)</option><option value="rate">rate per unbinned pixel per day</option></select></div>`
   +dots(groups,"Dark current (clusters removed) by dataset and extension",ul(),null)+`<div class="small muted">${DS.map((d,i)=>`#${i+1}: ${esc(d.label)}`).join("<br>")}</div>`
   +`<div class="small muted">Units: plain divisions, no model; charge that does not grow with binning or time (serial register, readout) stays in the number.</div>`;
  const us=document.getElementById("unit");us.value=u;us.onchange=draw;}}
draw();
const SD=__SD__;
function belongs(r){const t=r.target||{};if(t.module!==SD.m&&!(t.tool==="image"&&SD.stems.includes(t.page)))return false;
 return t.tool==="phase"+SD.p||(t.tool==="image"&&SD.stems.includes(t.page))||(SD.p===1&&t.tool==="packet");}
function rline(r){const t=r.target||{};const w=[t.page==="summary"?t.tab:"",t.ext,t.section,t.tool==="image"?"image "+t.page:"",t.tool==="packet"?"trace / PSD page":""].filter(Boolean).join(" · ");
 return `  [${String(r.updated||r.created||"").slice(0,16).replace("T"," ")}] ${r.reviewer||"?"} (${r.status}${w?", "+w:""}): `+String(r.comment||"").replace(/\n/g,"\n    ");}
function mine(){return (typeof SWR==="undefined"?[]:SWR.all()).filter(belongs).sort((a,b)=>String(a.created||"").localeCompare(String(b.created||"")));}
function filled(){const rs=mine();return SD.text.replace(/@@CHECK:(\w+)@@/g,(_,k)=>{const q=rs.filter(r=>(r.target||{}).page==="summary"&&(r.target||{}).tab===k);
 const st=q.filter(r=>["approved","concern","rejected"].includes(r.status));const y=st.length?(st[st.length-1].status==="approved"?"YES":"NO"):"not checked yet (YES/NO)";
 return ["Normal?  "+y,"COMMENTS: "].concat(q.map(rline)).join("\n");}).replace("@@COMMENTS@@",rs.map(rline).join("\n")||"  (none yet)");}
const CH=[["whole module",{}]].concat(EX.map(e=>[e,{ext:e}]));
function drawChecks(){if(typeof SWR==="undefined")return;const rs=mine();let n=0;
 for(const k of SD.keys){const q=rs.filter(r=>(r.target||{}).page==="summary"&&(r.target||{}).tab===k&&["approved","concern","rejected"].includes(r.status));
  const el=document.getElementById("cs_"+k);if(!el)continue;if(q.length){n++;const y=q[q.length-1].status==="approved";el.className="ckst "+(y?"ck-yes":"ck-no");el.textContent=y?"✔ YES":"✖ NO";}else{el.className="ckst ck-none";el.textContent="not checked";}}
 const nk=document.getElementById("nck");if(nk)nk.textContent=`${n} of ${SD.keys.length} checked`;
 document.querySelectorAll(".ck").forEach(el=>{const k=el.dataset.key;SWR.form(el,r=>{const t=r.target||{};return t.module===SD.m&&t.tool==="phase"+SD.p&&t.page==="summary"&&t.tab===k;},
  {tool:"phase"+SD.p,module:SD.m,page:"summary",tab:k},"",CH,{});});
 const rv=document.getElementById("rv");if(rv)SWR.form(rv,r=>{const t=r.target||{};return t.module===SD.m&&t.tool==="phase"+SD.p&&!t.tab;},{tool:"phase"+SD.p,module:SD.m},"",CH,{});}
if(typeof SWR!=="undefined")SWR.init({campaign:SD.cid,root:"../",page:SD.m+" Phase "+SD.p,same:()=>true,onChange:drawChecks});
drawChecks();
// the PDF: per dataset (latest image) the four extensions' pixel-charge fits on separate axes, the noise, the header;
// then the phase's noise; then the checks and every comment. Text size: the A- / A+ setting.
function quad(e,x,k){k=k||1;const W=400,H=Math.round(240*Math.min(k,1.35)),L=Math.round(52*k),R=10,T=Math.round(26*k),B=Math.round(38*k);const h=x&&x.hist,tag="masked";
 let s=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif"><text x="${L}" y="${17*k}" font-size="${14*k}" font-weight="700">${e}</text>`;
 const sh=t=>s.replace(`viewBox="0 0 ${W} ${H}"`,`viewBox="0 0 ${W} ${Math.round(110*k)}"`)+t;   // no histogram: a short panel
 if(!x)return sh(`<text x="${W/2}" y="${60*k}" font-size="${13*k}" text-anchor="middle" fill="#666">not processed</text></svg>`);
 if(!h||!h["counts_"+tag]){return sh(`<text x="${W/2}" y="${50*k}" font-size="${13*k}" text-anchor="middle" fill="#444">electron peaks not resolved</text><text x="${W/2}" y="${74*k}" font-size="${13*k}" text-anchor="middle">noise σ = ${f(x.noise)} e-${x.gain?` (${f(x.noise*x.gain)} ADU)`:""}</text></svg>`);}
 const y=h["counts_"+tag],mo=h["model_"+tag]||[],n=y.length,x0=h.x0,bw=h.bin,xmax=x0+bw*n;let ymax=1;y.forEach(v=>{if(v>ymax)ymax=v;});
 const X=u=>L+(u-x0)/(xmax-x0)*(W-L-R),lo=0.5,Y=v=>H-B-(Math.log10(Math.max(v,lo))-Math.log10(lo))/(Math.log10(ymax*3)-Math.log10(lo))*(H-T-B);
 const stp=nice((xmax-x0)/2).ticks[1]||1;for(let j=Math.ceil(x0/stp)*stp;j<=xmax;j+=stp){const jj=+j.toPrecision(6);s+=`<line x1="${X(jj)}" x2="${X(jj)}" y1="${T}" y2="${H-B}" stroke="#e3e3e3"/><text x="${X(jj)}" y="${H-B+14*k}" font-size="${11*k}" text-anchor="middle">${jj}</text>`;}
 for(let j=0;10**j<=ymax*3;j++)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(10**j)}" y2="${Y(10**j)}" stroke="#eee"/><text x="${L-4}" y="${Y(10**j)+4*k}" font-size="${10*k}" text-anchor="end">${10**j>=1000?"1e"+j:10**j}</text>`;
 let pth="";y.forEach((v,i)=>{pth+=(i?"L":"M")+X(x0+i*bw)+" "+Y(v)+"L"+X(x0+(i+1)*bw)+" "+Y(v);});
 s+=`<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="none" stroke="#000"/><path d="${pth}" fill="none" stroke="#000" stroke-width="1"/>`;
 if(mo.length){let pm="";mo.forEach((v,i)=>{pm+=(i?"L":"M")+X(x0+(i+.5)*bw)+" "+Y(v);});s+=`<path d="${pm}" fill="none" stroke="#0b1f8f" stroke-width="2"/>`;}
 s+=`<text x="${(L+W-R)/2}" y="${H-6}" font-size="${11*k}" text-anchor="middle">pixel charge [e-]</text><text transform="translate(13 ${(T+H-B)/2}) rotate(-90)" font-size="${11*k}" text-anchor="middle">pixels per bin</text>`;
 const lam=x.resolved&&x.dc_m!=null?`λ = ${f(x.dc_m,3)}${x.dc_m_err!=null?" ± "+f(x.dc_m_err,2):""} e-/pix`:"one peak resolved: no dark current";
 return s+`<text x="${W-R-6}" y="${T+16*k}" font-size="${12*k}" text-anchor="end">${lam}</text><text x="${W-R-6}" y="${T+32*k}" font-size="${12*k}" text-anchor="end">σ = ${f(x.noise)} e-${!x.resolved&&x.gain?` (${f(x.noise*x.gain)} ADU)`:""}</text><text x="${W-R-6}" y="${T+48*k}" font-size="${11*k}" text-anchor="end" fill="#555">gain ${f(x.gain,4)} ADU/e-</text></svg>`;}
function frame(e,k,H){const W=400,L=Math.round(58*k),R=10,T=Math.round(26*k),B=Math.round(38*k);return {W,H,L,R,T,B,s:`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif"><text x="${L}" y="${17*k}" font-size="${14*k}" font-weight="700">${e}</text>`};}
function quadTrace(e,d,k){k=k||1;const F=frame(e,k,Math.round(240*Math.min(k,1.35))),{W,H,L,R,T,B}=F;let s=F.s;
 if(!d)return s+`<text x="${W/2}" y="${H/2}" font-size="${13*k}" text-anchor="middle" fill="#666">no trace</text></svg>`;
 const n=d.mn.length,lo=Math.min(...d.mn.filter(isFinite)),hi=Math.max(...d.mx.filter(isFinite)),X=i=>L+i/n*(W-L-R),Y=v=>H-B-(v-lo)/((hi-lo)||1)*(H-T-B);
 let up="",dn="";d.mx.forEach((v,i)=>{if(isFinite(v))up+=(up?"L":"M")+X(i)+" "+Y(v);});for(let i=n-1;i>=0;i--)if(isFinite(d.mn[i]))up+="L"+X(i)+" "+Y(d.mn[i]);
 s+=`<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="none" stroke="#000"/><path d="${up}Z" fill="#9a9a9a" stroke="#777" stroke-width=".5"/>`;
 for(const [arr,c] of [[d.rd,"#cd853f"],[d.ru,"#228b22"]])arr.forEach((v,i)=>{if(v!=null)s+=`<circle cx="${X(i)}" cy="${Y(v)}" r="${1.4*k}" fill="${c}"/>`;});
 const nk=nice(d.t/1.0);for(const t of nk.ticks)if(t<=d.t)s+=`<text x="${L+t/d.t*(W-L-R)}" y="${H-B+14*k}" font-size="${11*k}" text-anchor="middle">${t}</text>`;
 for(const v of [lo,(lo+hi)/2,hi])s+=`<text x="${L-4}" y="${Y(v)+4*k}" font-size="${10*k}" text-anchor="end">${Math.round(v)}</text>`;
 return s+`<text x="${(L+W-R)/2}" y="${H-6}" font-size="${11*k}" text-anchor="middle">time [µs] (first ${Math.round(d.t)} µs)</text><text transform="translate(13 ${(T+H-B)/2}) rotate(-90)" font-size="${11*k}" text-anchor="middle">ADC value [ADU]</text>`
  +`<text x="${W-R-6}" y="${T+14*k}" font-size="${10*k}" text-anchor="end"><tspan fill="#cd853f">● pedestal (RD)</tspan> <tspan fill="#228b22">● signal (RU)</tspan></text></svg>`;}
function quadZoom(e,d,k){k=k||1;const F=frame(e,k,Math.round(240*Math.min(k,1.35))),{W,H,L,R,T,B}=F;let s=F.s;
 if(!d)return s+`<text x="${W/2}" y="${H/2}" font-size="${13*k}" text-anchor="middle" fill="#666">no trace</text></svg>`;
 const n=d.v.length,lo=Math.min(...d.v),hi=Math.max(...d.v),X=i=>L+i/n*(W-L-R),Y=v=>H-B-(v-lo)/((hi-lo)||1)*(H-T-B);
 for(const [arr,c] of [[d.rd,"#cd853f"],[d.ru,"#228b22"]])for(const [a,b] of arr)s+=`<rect x="${X(a)}" y="${T}" width="${Math.max(X(b)-X(a),.5)}" height="${H-T-B}" fill="${c}" opacity=".22"/>`;
 let pth="";const st=Math.max(1,Math.floor(n/1500));for(let i=0;i<n;i+=st)pth+=(i?"L":"M")+X(i).toFixed(1)+" "+Y(d.v[i]).toFixed(1);
 s+=`<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="none" stroke="#000"/><path d="${pth}" fill="none" stroke="#333" stroke-width=".8"/>`;
 const span=n*d.dt,nk=nice(span);for(const t of nk.ticks)if(t<=span)s+=`<text x="${L+t/span*(W-L-R)}" y="${H-B+14*k}" font-size="${11*k}" text-anchor="middle">${+(d.t0+t).toPrecision(6)}</text>`;
 for(const v of [lo,(lo+hi)/2,hi])s+=`<text x="${L-4}" y="${Y(v)+4*k}" font-size="${10*k}" text-anchor="end">${Math.round(v)}</text>`;
 return s+`<text x="${(L+W-R)/2}" y="${H-6}" font-size="${11*k}" text-anchor="middle">time [µs] (the first ${d.n} skips, every sample)</text><text transform="translate(13 ${(T+H-B)/2}) rotate(-90)" font-size="${11*k}" text-anchor="middle">ADC value [ADU]</text>`
  +`<text x="${W-R-6}" y="${T+14*k}" font-size="${10*k}" text-anchor="end"><tspan fill="#cd853f">■ pedestal (RD)</tspan> <tspan fill="#228b22">■ signal (RU)</tspan></text></svg>`;}
function quadPsd(e,d,k){k=k||1;const F=frame(e,k,Math.round(240*Math.min(k,1.35))),{W,H,L,R,T,B}=F;let s=F.s;
 if(!d)return s+`<text x="${W/2}" y="${H/2}" font-size="${13*k}" text-anchor="middle" fill="#666">no PSD trace</text></svg>`;
 const fa=d.f.map((f_,i)=>[f_,d.a[i]]).filter(q=>q[0]>0&&q[1]>0),lf0=Math.log10(fa[0][0]),lf1=Math.log10(fa[fa.length-1][0]),la=fa.map(q=>Math.log10(q[1])),a0=Math.floor(Math.min(...la)),a1=Math.ceil(Math.max(...la));
 const X=f_=>L+(Math.log10(f_)-lf0)/(lf1-lf0)*(W-L-R),Y=a=>H-B-(Math.log10(a)-a0)/((a1-a0)||1)*(H-T-B);
 for(let j=Math.ceil(lf0);j<=lf1;j++)s+=`<line x1="${X(10**j)}" x2="${X(10**j)}" y1="${T}" y2="${H-B}" stroke="#e3e3e3"/><text x="${X(10**j)}" y="${H-B+14*k}" font-size="${11*k}" text-anchor="middle">1e${j}</text>`;
 for(let j=a0;j<=a1;j++)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(10**j)}" y2="${Y(10**j)}" stroke="#eee"/><text x="${L-4}" y="${Y(10**j)+4*k}" font-size="${10*k}" text-anchor="end">1e${j}</text>`;
 s+=`<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="none" stroke="#000"/><path d="${fa.map((q,i)=>(i?"L":"M")+X(q[0])+" "+Y(q[1])).join("")}" fill="none" stroke="#1f5fbf" stroke-width="1.3"/>`;
 return s+`<text x="${(L+W-R)/2}" y="${H-6}" font-size="${11*k}" text-anchor="middle">frequency [Hz]</text><text transform="translate(13 ${(T+H-B)/2}) rotate(-90)" font-size="${11*k}" text-anchor="middle">ADU / √Hz</text>`
  +`<text x="${W-R-6}" y="${T+16*k}" font-size="${12*k}" text-anchor="end">σ = ${f(d.sigma)} ADU</text><text x="${W-R-6}" y="${T+32*k}" font-size="${12*k}" text-anchor="end">σ CDS = ${f(d.sigma_cds)} ADU</text></svg>`;}
function buildPdf(){const ts=+getComputedStyle(document.documentElement).getPropertyValue("--ts")||1;const rs=mine();
 const SKIP=new Set(["CHECKSUM","DATASUM","BINNAME"]),ref=SD.rep.length?SD.rep[0]:null,refh=new Map((ref?ref.header:[]).map(([k,v])=>[k,v]));
 const hcls=`hdr${ts>1.4?" bigger":ts>1.05?" big":""}`;
 let s=`<h1>${esc(SD.title)}</h1><div>made ${new Date().toISOString().slice(0,16).replace("T"," ")} · clusters removed; λ: dark current, σ: noise</div>`
  +(ref?`<h3>Main header (from ${esc(ref.stem)}; each image below lists only what differs)</h3><div class="${hcls}">${ref.header.filter(([k])=>!SKIP.has(k)).map(([k,v])=>`<div><b>${esc(k)}</b> = ${esc(v)}</div>`).join("")}</div>`:""),first=false;
 const diff=r=>{const h=new Map(r.header.map(([k,v])=>[k,v]));const d=r.header.filter(([k,v])=>!SKIP.has(k)&&refh.get(k)!==v).map(([k,v])=>[k,v,refh.has(k)?refh.get(k):null]);
  for(const [k] of refh)if(!SKIP.has(k)&&!h.has(k))d.push([k,null,refh.get(k)]);return d;};
 for(const r of SD.rep){s+=`<section class="pp${first?" first":""}"><h2>${esc(r.label)}</h2><div class="quad">${EX.map(e=>quad(e,r.exts[e],ts)).join("")}</div>`
  +`<div class="nz"><b>Noise:</b> ${EX.filter(e=>r.exts[e]).map(e=>`${e} ${f(r.exts[e].noise)} e-`).join(" · ")}</div>`
  +(Object.keys(r.imgs||{}).length?`</section><section class="pp"><h2>${esc(r.label)}: the image</h2><div class="quad imgq">${EX.map(e=>r.imgs[e]?`<figure><figcaption><b>${e}</b>${r.wide?' <span class="w">(rows stretched to be seen)</span>':""}</figcaption><img src="${esc(r.imgs[e])}"${r.wide?' class="wide"':""}></figure>`:`<figure><figcaption><b>${e}</b></figcaption><div class="noimg">not processed</div></figure>`).join("")}</div>`:"")
  +(()=>{const d=diff(r);return `<h3>${esc(r.stem)}: header values that differ from the main header</h3>`+(r===ref?`<div>this image is the main header</div>`:d.length?`<div class="${hcls}">${d.map(([k,v,o])=>`<div><b>${esc(k)}</b> = ${v==null?"(missing)":esc(v)} <span class="w">(main: ${o==null?"–":esc(o)})</span></div>`).join("")}</div>`:`<div>none: the same as the main header</div>`);})()+`</section>`;first=false;}
 const SX=SD.stills||{};
 if(EX.some(e=>SX[e]&&SX[e].trace)){s+=`<section class="pp${first?" first":""}"><h2>Traces</h2><div class="quad">${EX.map(e=>quadTrace(e,(SX[e]||{}).trace,ts)).join("")}</div><div class="nz">${EX.filter(e=>SX[e]&&SX[e].trace).map(e=>`${e}: ${esc(SX[e].trace.file)}`).join(" · ")}</div></section>`;first=false;}
 if(EX.some(e=>SX[e]&&SX[e].zoom)){s+=`<section class="pp${first?" first":""}"><h2>Traces: the first skips</h2><div class="quad">${EX.map(e=>quadZoom(e,(SX[e]||{}).zoom,ts)).join("")}</div><div class="nz">the first skips of the first pixel read, every sample; shaded: the pedestal (RD) and signal (RU) windows</div></section>`;first=false;}
 if(EX.some(e=>SX[e]&&SX[e].psd)){s+=`<section class="pp${first?" first":""}"><h2>PSD</h2><div class="quad">${EX.map(e=>quadPsd(e,(SX[e]||{}).psd,ts)).join("")}</div><div class="nz">${EX.filter(e=>SX[e]&&SX[e].psd).map(e=>`${e}: ${esc(SX[e].psd.file)}`).join(" · ")}</div></section>`;first=false;}
 if(SD.noise.length)s+=`<section class="pp${first?" first":""}"><h2>Noise</h2>${SD.noise.map(l=>`<div class="cm">${esc(l)}</div>`).join("")}</section>`;
 const st=k=>{const q=rs.filter(r=>(r.target||{}).page==="summary"&&(r.target||{}).tab===k&&["approved","concern","rejected"].includes(r.status));return q.length?(q[q.length-1].status==="approved"?"YES":"NO"):"not checked";};
 s+=`<section class="pp"><h2>Checks and comments</h2><table class="ckl">${SD.keys.map((k,i)=>`<tr><td>${i+1}. ${esc(SD.labels[i])}</td><td><b>${st(k)}</b></td></tr>`).join("")}</table><h3>Comments</h3>`
  +(rs.length?rs.map(r=>{const t=r.target||{};const w=[t.page==="summary"&&t.tab?SD.labels[SD.keys.indexOf(t.tab)]:"",t.ext,t.section,t.tool==="image"?"image "+t.page:""].filter(Boolean).join(" · ");
   return `<div class="cm"><b>${esc(r.reviewer||"?")}</b> <span class="w">${esc(String(r.updated||r.created||"").slice(0,16).replace("T"," "))} · ${esc(r.status)}${w?" · "+esc(w):""}</span><br>${esc(r.comment||"").replace(/\n/g,"<br>")}</div>`;}).join(""):"<div>No comment yet.</div>")+`</section>`;
 document.getElementById("printdoc").innerHTML=s;}
const pb=document.getElementById("pdfb");if(pb)pb.onclick=()=>{buildPdf();const t=document.title;document.title=SD.file.replace(/\.txt$/,"");setTimeout(()=>{window.print();document.title=t;},200);};
if(location.search.includes("print"))setTimeout(buildPdf,0);   // page.html?print: the report ready to print (headless browsers)
const xb=document.getElementById("exp");if(xb)xb.onclick=()=>{const b=new Blob([filled()],{type:"text/plain"});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=SD.file;a.click();};
if(location.hash.startsWith("#st_")){const d=document.getElementById(location.hash.slice(1));if(d)d.open=true;}""".replace(
        "__CARDJS__", CARD_JS).replace("__DATA__", json.dumps(data, default=str)).replace("__SD__", json.dumps(sd, default=str))
    page(os.path.join(out, "modules", f"{safe(m)}_phase{p}.html"), f"{m} · {PHASES[p]} · CICERO", f"<style>{css}</style>" + body, root,
         topbar(root, [("Home", f"{root}index.html"), (m, f"{safe(m)}.html"), (ph, None)], m, nav, "phase", p),
         tabs(root, m, nav, p, counts), script, reviews=camp is not None)


# top bar of the trace / noise-spectrum pages (definition lost in 88ea842; restored)
SITEBAR_CSS = """#sitebar nav.top{position:static;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;padding:8px 16px;
background:var(--panel);border-bottom:1px solid var(--line)}#sitebar a{color:var(--accent);text-decoration:none}#sitebar .home{font-weight:700}
#sitebar .crumb{color:var(--muted)}#sitebar .crumb a,#sitebar .crumb b{color:var(--fg)}#sitebar .sw{display:inline-flex;align-items:center;gap:4px}
#sitebar .arr{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:0 8px;color:var(--fg);background:var(--bg)}
#sitebar .arr.off{opacity:.35;pointer-events:none}#sitebar .right{margin-left:auto;display:flex;gap:12px;font-size:13px}
#sitebar .tabs{display:flex;gap:4px;flex-wrap:wrap;padding:8px 16px 0}#sitebar .tabs a{border:1px solid var(--line);border-bottom:none;
border-radius:8px 8px 0 0;padding:5px 12px;color:var(--fg);background:var(--bg)}#sitebar .tabs a.on{background:var(--accent);color:#fff;
border-color:var(--accent)}#sitebar .tabs .tsep{width:14px}#sitebar .tabs a.off{opacity:.4;pointer-events:none}@media print{#sitebar{display:none}}"""


def decorate_packet_pages(out, nav):
    """the trace and noise-spectrum pages (packet/, packet/phase<N>/): the site's top bar and tabs above them, so
    they look like the other pages and lead back to their phase"""
    done = set()
    for m, rows in (nav.get("packet") or {}).items():
        for r in rows:
            for _, href in r.get("links") or []:
                n = r.get("phase") or 1
                path = os.path.join(out, "packet", href)
                if path in done or not os.path.isfile(path):
                    continue
                done.add(path)
                root = "../" * (href.count("/") + 1)
                bar = (topbar(root, [("Home", f"{root}index.html"), (m, f"{root}modules/{safe(m)}.html"),
                                     (PHASES[n].split(" · ")[0], f"{root}modules/{safe(m)}_phase{n}.html"),
                                     ("traces and noise spectra", None)], m, nav, "phase", n)
                       + tabs(root, m, nav, n, {}))
                block = (f"<!--site--><style>{SITEBAR_CSS}</style><div id='sitebar'>{bar}</div><script>(()=>{{const s="
                         f"document.getElementById('modsel');if(s)s.onchange=()=>{{location.href=s.value;}};}})();</script><!--/site-->")
                html_ = open(path).read()
                html_ = re.sub(r"<!--site-->.*?<!--/site-->", "", html_, flags=re.S)
                html_ = html_.replace("<body>", "<body>" + block, 1)
                with open(path, "w") as fh:
                    fh.write(html_)


def basic_html(dss, p):
    """Phase 1: the numbers of the basic-test script (commissioning_basictest.py) from this phase's images, per ACM"""
    if p != 1:
        return ""
    import phase_summary as PS
    sets = PS.basic_sets([im for d in dss for im in d["images"]])
    if not sets:
        return ""
    return ("<h2 id='bt'>Basic test results</h2>" + PS.basic_table(sets, esc, f, COLS)
            + "<div class='small muted'>As commissioning_basictest.py: the single-skip noise of the 1-skip image in ADU, "
              "converted to e- with the gain measured on the image with resolved peaks closest to 500 skips, per ACM.</div>")


# ---- image page ----------------------------------------------------------------------------------------------------
def write_image(out, m, im, ims, i, ds, nav, camp=None):
    root = "../"
    p, d = ds if ds else (im["phase"], None)
    prev_, next_ = (ims[i - 1] if i > 0 else None), (ims[i + 1] if i + 1 < len(ims) else None)
    inav = ("<span class='sw'>image "
            + (f"<a id='iprev' class='arr' href='{esc(prev_['stem'])}.html' title='{esc(prev_['label'])} (←)'>◀</a>" if prev_ else "<span class='arr off'>◀</span>")
            + "<select id='imgsel'>" + "".join(f"<option value='{esc(x['stem'])}.html'{' selected' if x is im else ''}>{esc(x['label'])}</option>" for x in ims)
            + "</select>"
            + (f"<a id='inext' class='arr' href='{esc(next_['stem'])}.html' title='{esc(next_['label'])} (→)'>▶</a>" if next_ else "<span class='arr off'>▶</span>")
            + "</span>")
    crumbs = [("Home", f"{root}index.html"), (m, f"{root}modules/{safe(m)}.html"),
              (PHASES[p].split(" · ")[0], f"{root}modules/{safe(m)}_phase{p}.html" + (f"#{d['id']}" if d else "")),
              (im["label"].split(" · ")[0], None)]
    hist_pngs = sorted(glob.glob(os.path.join(out, "hist", f"{im['stem']}_*.png")))
    fits_pngs = [x for x in (os.path.join(out, "dc_fits", f"{im['stem']}_{e}.png") for e in EXTS) if os.path.isfile(x)]
    pdfs = " · ".join(f"<a href='{root}plots/{esc(im['stem'])}_FitDarkCurrentProcess_DCfit{t}_{e}.pdf'>{e}{' (clusters removed)' if t else ''}</a>"
                      for e in EXTS if e in im["exts"] for t in ("", "_masked"))
    extras = ""
    if hist_pngs:
        extras += f"<h2>Histograms (--hist)</h2>{thumbs(hist_pngs, out, root)}"
    widths = sorted(glob.glob(os.path.join(out, "tracks", f"widths_{im['stem']}_*.png")))
    if im["has_tracks"] or widths:
        extras += (f"<h2>Clusters</h2>" + (TRK_HTML if im["has_tracks"] else "")
                   + (f"<h3>Width against energy</h3>{thumbs(widths, out, root)}" if widths else ""))
    import base64
    viewer = {}
    for e, v in (im["viewer"] or {}).items():               # the picture inside the page: browsers do not let a
        fp = os.path.join(out, v["file"])                    # page opened from disk read the pixels of a file
        if os.path.isfile(fp):
            viewer[e] = dict(v, src="data:image/png;base64," + base64.b64encode(open(fp, "rb").read()).decode())
    data = dict(viewer=viewer, exts=im["exts"], stem=im["stem"], params=im["params"])
    phase_url = f"{root}modules/{safe(m)}_phase{p}.html" + (f"#{d['id']}" if d else "")
    body = (f"<h1>{esc(im['label'])}</h1><div class='muted small'>{esc(m)} · {esc(PHASES[p])}"
            + (f" · dataset {esc(d['label'])}" if d else "") + f" · file {esc(im['stem'])}</div>"
            f"<div class='btns'><a class='btn' href='{phase_url}'>← back to its dataset ({esc(PHASES[p].split(' · ')[0])})</a>"
            f"<a class='btn' href='{root}modules/{safe(m)}.html'>{esc(m)} summary</a><a class='btn' href='{root}index.html'>home</a></div>"
            f"<h2>Image</h2>{VIEWER_HTML}"
            f"<h2>Numbers by extension</h2><div class='tw' id='nums'></div>"
            f"<h2>Dark-current fits</h2><div class='row2'><div id='hm'></div><div id='hu'></div></div>"
            f"<h3>Each extension's fits (all pixels | clusters removed)</h3>{thumbs(fits_pngs, out, root, lambda x: x.rsplit('_', 1)[-1][:-4])}"
            f"<div class='small'>PDFs: {pdfs}</div><div id='srp'></div>{extras}" + review_block("Reviews and notes: this image"))
    script = (r"const IM=__DATA__;" + VIEWER_JS + r"""
const EX=["EXT1","EXT2","EXT3","EXT4"].filter(e=>IM.exts[e]);
const R=[["dark current, clusters removed [e-/pix]",x=>x.resolved?f(x.dc_m,4)+" ± "+f(x.dc_m_err,2):"not resolved"],["dark current, all pixels [e-/pix]",x=>x.resolved?f(x.dc,4)+" ± "+f(x.dc_err,2):"–"],
 ["chi2/ndf clusters removed / all pixels",x=>f(x.chi2_m)+" / "+f(x.chi2)],["pixels removed with the clusters [%]",x=>f(x.masked_pct)],["dark-current rate [e-/pix/day]",x=>f(x.rate)],["noise [e-]",x=>f(x.noise)],["gain [ADU/e-]",x=>f(x.gain,5)],
 ["CTI x / y (first look, per transfer)",x=>f(x.cti_x)+" / "+f(x.cti_y)],["deferred charge x / y",x=>f(x.deferred_x)+" / "+f(x.deferred_y)],["bright pixels used for the CTI",x=>f(x.n_cti)],
 ["hot columns",x=>f(x.hot_columns)],["glow index",x=>f(x.glow)],["events per Mpix",x=>f(x.events)],["events vs the other CCDs",x=>f(x.event_ratio)],
 ["serial-register dark charge (overscan cols) [e-/pix]",x=>f(x.sr_dc)],["dark charge in the rows after the CCD [e-/pix]",x=>f(x.extra_rows_dc)],
 ["pedestal level [ADU]",x=>f(x.pedestal,6)],["baseline row-to-row rms [ADU]",x=>f(x.baseline_rms)],["saturated pixels",x=>f(x.saturated)],["clusters",x=>f(x.clusters,6)],["clustering chain",x=>esc(x.chain||"–")]];
document.getElementById("nums").innerHTML=`<table><tr><th></th>${EX.map(e=>`<th><span class="dot" style="background:${col(e)}"></span>${e}</th>`).join("")}</tr>${R.map(([l,g])=>`<tr><td>${l}</td>${EX.map(e=>`<td>${IM.exts[e].skipped?`<span class=muted>${esc(IM.exts[e].skipped)}</span>`:g(IM.exts[e])}</td>`).join("")}</tr>`).join("")}</table>`;
const HS=EX.filter(e=>IM.exts[e].hist).map(e=>({name:e,c:col(e),h:IM.exts[e].hist}));
document.getElementById("hm").innerHTML=hists(HS,"masked","Clusters removed");document.getElementById("hu").innerHTML=hists(HS,"unmasked","All pixels");
const SR={};EX.forEach(e=>{if(IM.exts[e].sr)SR[e]=IM.exts[e].sr;});
if(Object.keys(SR).length)document.getElementById("srp").innerHTML=`<h2>Dark charge along the serial register</h2>`+srplot(SR,IM.params);
viewerInit();""").replace("__DATA__", json.dumps(data, default=str)) + TRK_JS + (
        "trkInit(" + json.dumps([[im["stem"], im["label"]]]) + ",'data/');" if im["has_tracks"] else "") + (
        review_script(camp, m, "image", f"image {im['stem']}", "whole image", im["stem"]) if camp is not None else "")
    page(os.path.join(out, "image", f"{im['stem']}.html"), f"{im['label']} · {m} · CICERO", body, root,
         topbar(root, crumbs, m, nav, "module", image_nav=inav), tabs(root, m, nav, p, {}), script, reviews=camp is not None)


VIEWER_HTML = r"""<div class="card" id="vw"><div class="vbar"><span id="frames"></span><label><input type="checkbox" id="blink"> blink</label>
<span>scale <select id="scale"><option value="-0.5,3">single electrons (-0.5 – 3 e-)</option><option value="-1,20" selected>-1 – 20 e-</option><option value="-1,200">-1 – 200 e-</option><option value="full">full range</option><option value="custom">custom</option></select>
<input id="smin" size="5" placeholder="min"><input id="smax" size="5" placeholder="max"></span>
<span>colours <select id="cmap"><option>grey</option><option>heat</option><option>viridis</option></select></span>
<span><button id="zin">+</button><button id="zout">−</button><button id="zfit">fit</button></span><label><input type="checkbox" id="act" checked> active area</label></div>
<canvas id="cv" height="520"></canvas><div class="small" id="hover">&nbsp;</div><div class="row2"><div id="prow"></div><div id="pcol"></div></div>
<div class="muted small">Wheel or +/− zoom, drag to move, double-click fits, click a pixel for its row and column cut. Values come from an 8-bit picture of the calibrated image (asinh scale): approximate. Row 0 at the bottom, as ds9.</div></div>
<style>.vbar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin-bottom:8px}.vbar button{border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;padding:1px 9px}
.fr{border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;padding:1px 9px;margin-right:3px}.fr.on{color:#fff}#cv{width:100%;background:#000;border-radius:6px;cursor:crosshair;display:block}</style>"""

VIEWER_JS = r"""
function viewerInit(){const V=IM.viewer,ex=Object.keys(V);if(!ex.length){document.getElementById("vw").innerHTML="<span class='muted'>no picture for this image (made from 2026-11-30 on)</span>";return;}
 const cv=document.getElementById("cv"),ctx=cv.getContext("2d"),st={e:ex[0],z:1,x:0,y:0,lo:-1,hi:20,cmap:"grey"},pix={},off={};let blinkT=null,drag=null;
 const CM={grey:t=>[t*255,t*255,t*255],heat:t=>[Math.min(255,t*3*255),Math.min(255,Math.max(0,(t*3-1)*255)),Math.min(255,Math.max(0,(t*3-2)*255))],
  viridis:t=>{const s=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],k=Math.min(3.999,t*4),i=Math.floor(k),u=k-i;return s[i].map((a,j)=>a+(s[i+1][j]-a)*u);}};
 document.getElementById("frames").innerHTML=ex.map(e=>`<button class="fr" data-e="${e}" style="border-color:${col(e)}">${e}</button>`).join("");
 document.querySelectorAll(".fr").forEach(b=>b.onclick=()=>{st.e=b.dataset.e;render();});
 function load(e,cb){if(pix[e])return cb();const v=V[e],img=new Image();img.onload=()=>{const c=document.createElement("canvas");c.width=v.w;c.height=v.h;const g=c.getContext("2d");g.drawImage(img,0,0);
  const d=g.getImageData(0,0,v.w,v.h).data,a=new Uint8Array(v.w*v.h);for(let i=0;i<a.length;i++)a[i]=d[4*i];pix[e]=a;cb();};img.onerror=()=>{document.getElementById("hover").textContent="picture not found: "+v.file;};img.src=v.src||("../"+v.file);}
 function paint(e){const v=V[e],a=pix[e],c=document.createElement("canvas");c.width=v.w;c.height=v.h;const g=c.getContext("2d"),id=g.createImageData(v.w,v.h),pal=new Uint8ClampedArray(256*3),f_=CM[st.cmap];
  for(let k=0;k<256;k++){const t=Math.max(0,Math.min(1,(v.lut[k]-st.lo)/(st.hi-st.lo||1)));const [r,gg,b]=f_(t);pal[3*k]=r;pal[3*k+1]=gg;pal[3*k+2]=b;}
  for(let r=0;r<v.h;r++){const src=r*v.w,dst=(v.h-1-r)*v.w;for(let j=0;j<v.w;j++){const k=a[src+j],o=4*(dst+j);id.data[o]=pal[3*k];id.data[o+1]=pal[3*k+1];id.data[o+2]=pal[3*k+2];id.data[o+3]=255;}}
  g.putImageData(id,0,0);off[e]=c;}
 function fit(){const v=V[st.e];const W=cv.clientWidth;cv.width=W;st.z=Math.min(W/v.w,cv.height/v.h);st.x=(W-v.w*st.z)/2;st.y=(cv.height-v.h*st.z)/2;}
 function draw(){const v=V[st.e];ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle="#000";ctx.fillRect(0,0,cv.width,cv.height);ctx.imageSmoothingEnabled=false;
  ctx.setTransform(st.z,0,0,st.z,st.x,st.y);ctx.drawImage(off[st.e],0,0);
  if(document.getElementById("act").checked&&v.active){const [r0,r1,c0,c1]=v.active.map(q=>q/v.bin);ctx.strokeStyle=col(st.e);ctx.lineWidth=1.5/st.z;ctx.strokeRect(c0,v.h-r1,c1-c0,r1-r0);}
  document.querySelectorAll(".fr").forEach(b=>{const on=b.dataset.e===st.e;b.classList.toggle("on",on);b.style.background=on?col(b.dataset.e):"";});}
 function render(){load(st.e,()=>{if(!off[st.e]||off[st.e]._k!==st.lo+"|"+st.hi+"|"+st.cmap){paint(st.e);off[st.e]._k=st.lo+"|"+st.hi+"|"+st.cmap;}if(!render.done){fit();render.done=1;}draw();});}
 function at(ev){const r=cv.getBoundingClientRect(),v=V[st.e],px=(ev.clientX-r.left)*cv.width/r.width,py=(ev.clientY-r.top)*cv.height/r.height,x=Math.floor((px-st.x)/st.z),yy=Math.floor((py-st.y)/st.z);
  return x>=0&&yy>=0&&x<v.w&&yy<v.h?{x,row:v.h-1-yy}:null;}
 function val(e,row,x){const v=V[e];return v.lut[pix[e][row*v.w+x]];}
 cv.onmousemove=ev=>{if(drag){st.x+=ev.clientX-drag[0];st.y+=ev.clientY-drag[1];drag=[ev.clientX,ev.clientY];draw();return;}const p=at(ev);const v=V[st.e];
  document.getElementById("hover").textContent=p?`${st.e} · column ${p.x*v.bin}${v.bin>1?"–"+(p.x*v.bin+v.bin-1):""}, row ${p.row*v.bin}${v.bin>1?"–"+(p.row*v.bin+v.bin-1):""}: ≈ ${f(val(st.e,p.row,p.x),3)} e-${v.bin>1?" (mean of "+v.bin+"×"+v.bin+")":""}`:" ";};
 cv.onmousedown=ev=>{drag=[ev.clientX,ev.clientY];drag.moved=false;};window.addEventListener("mouseup",()=>{drag=null;});
 cv.onclick=ev=>{const p=at(ev);if(!p)return;const v=V[st.e];const rowv=[],colv=[];for(let j=0;j<v.w;j++)rowv.push(val(st.e,p.row,j));for(let r=0;r<v.h;r++)colv.push(val(st.e,r,p.x));
  document.getElementById("prow").innerHTML=prof(rowv,`row ${p.row*v.bin} (${st.e})`,"column",v.bin,p.x);document.getElementById("pcol").innerHTML=prof(colv,`column ${p.x*v.bin} (${st.e})`,"row",v.bin,p.row);};
 cv.onwheel=ev=>{ev.preventDefault();const r=cv.getBoundingClientRect(),px=(ev.clientX-r.left)*cv.width/r.width,py=(ev.clientY-r.top)*cv.height/r.height,k=ev.deltaY<0?1.25:0.8;
  st.x=px-(px-st.x)*k;st.y=py-(py-st.y)*k;st.z*=k;draw();};
 cv.ondblclick=()=>{fit();draw();};
 document.getElementById("zin").onclick=()=>{zoomC(1.5);};document.getElementById("zout").onclick=()=>{zoomC(1/1.5);};document.getElementById("zfit").onclick=()=>{fit();draw();};
 function zoomC(k){const cx=cv.width/2,cy=cv.height/2;st.x=cx-(cx-st.x)*k;st.y=cy-(cy-st.y)*k;st.z*=k;draw();}
 function setScale(){const s=document.getElementById("scale").value,v=V[st.e];if(s==="full"){st.lo=v.lo;st.hi=v.hi;}else if(s==="custom"){const a=parseFloat(document.getElementById("smin").value),b=parseFloat(document.getElementById("smax").value);if(isFinite(a)&&isFinite(b)&&b>a){st.lo=a;st.hi=b;}}
  else{const [a,b]=s.split(",").map(Number);st.lo=a;st.hi=b;}document.getElementById("smin").value=st.lo;document.getElementById("smax").value=st.hi;render();}
 document.getElementById("scale").onchange=setScale;["smin","smax"].forEach(id=>document.getElementById(id).onchange=()=>{document.getElementById("scale").value="custom";setScale();});
 document.getElementById("cmap").onchange=ev=>{st.cmap=ev.target.value;render();};document.getElementById("act").onchange=draw;
 document.getElementById("blink").onchange=ev=>{clearInterval(blinkT);if(ev.target.checked)blinkT=setInterval(()=>{st.e=ex[(ex.indexOf(st.e)+1)%ex.length];render();},1000);};
 window.addEventListener("resize",()=>{fit();draw();});
 function prof(a,title,xl,bin,mark){const W=620,H=170,L=50,R=8,T=20,B=28,mx=Math.max(...a,1),mn=Math.min(...a,0),X=i=>L+i/(a.length-1||1)*(W-L-R),Y=v=>H-B-(v-mn)/(mx-mn||1)*(H-T-B);
  let s=`<svg class="ch" viewBox="0 0 ${W} ${H}"><text x="${L}" y="14" font-size="12" fill="var(--fg)">${esc(title)}</text><path d="${a.map((v,i)=>(i?"L":"M")+X(i)+" "+Y(v)).join("")}" fill="none" stroke="var(--accent)" stroke-width="1"/>`;
  s+=`<line x1="${X(mark)}" x2="${X(mark)}" y1="${T}" y2="${H-B}" stroke="var(--muted)" stroke-dasharray="3 3"/><text x="${L-4}" y="${Y(mx)+4}" font-size="10" text-anchor="end" fill="var(--muted)">${f(mx)}</text><text x="${L-4}" y="${Y(mn)+4}" font-size="10" text-anchor="end" fill="var(--muted)">${f(mn)}</text>`;
  return s+`<text x="${(L+W)/2}" y="${H-6}" font-size="10" text-anchor="middle" fill="var(--muted)">${xl}${bin>1?" (bins of "+bin+")":""} · e-</text></svg>`;}
 render();}
"""


# ---- the cluster zoom-ins (from --tracks), shown on the image pages and the Clusters tab ----------------------------
def write_tracks_data(out, im):
    """image/data/<stem>_tracks.js: the zoom-ins of one image (a script, so pages opened from disk can load it)"""
    if not im["tracks"]:
        return
    d = [dict(ext=e, chain=p.get("chain"), energy=p.get("energy", "linear gain"), stamps=p.get("stamps") or [])
         for e, p in sorted(im["tracks"].items()) if isinstance(p, dict)]
    os.makedirs(os.path.join(out, "image", "data"), exist_ok=True)
    with open(os.path.join(out, "image", "data", f"{im['stem']}_tracks.js"), "w") as fh:
        fh.write("(window.TRK=window.TRK||{})[" + json.dumps(im["stem"]) + "]=" + json.dumps(d, default=str) + ";")


TRK_HTML = r"""<div class="card" id="tk"><div class="btns"><select id="tkimg" style="max-width:520px"></select><select id="tkext"></select>
<select id="tkkind"><option>all kinds</option><option>brightest</option><option>tracks</option><option>x-rays</option><option>random</option></select>
<label class="small"><input type="checkbox" id="tklin"> linear scale</label></div><div id="tkthumbs"></div>
<div class="muted small">Zoom-ins on clusters (charge in electrons, asinh colours; with --gain-correction the energies are g(n)-corrected).
Click one for a large view: hover for pixel values, the wheel zooms.</div></div>
<div id="tkbig"><div id="tkin"><div class="lbbar"><span id="tkt"></span><button id="tkx">close ✕</button></div><canvas id="tkc"></canvas><div id="tkpv" class="small muted">&nbsp;</div><table id="tkp"></table></div></div>
<style>#tkthumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;margin:6px 0}.tkth{border:1px solid var(--line);border-radius:6px;padding:4px;cursor:pointer;font-size:11px;background:var(--bg)}
.tkth:hover{border-color:var(--accent)}.tkth canvas{width:100%;height:130px;object-fit:contain;image-rendering:pixelated;background:#000;display:block}#tkbig{display:none;position:fixed;inset:0;z-index:20;background:rgba(0,0,0,.7)}
#tkin{background:var(--panel);margin:3vh auto;max-width:900px;max-height:94vh;overflow:auto;padding:12px;border-radius:10px}#tkc{width:100%;image-rendering:pixelated;background:#000;cursor:crosshair}
#tkp td{text-align:left}</style>"""

TRK_JS = r"""
function trkInit(stems,prefix){const $=id=>document.getElementById(id);window.TRK=window.TRK||{};let D=[],cur=null,zoom=2;
 if(!stems.length){$("tk").innerHTML="<span class=muted>No zoom-ins: run with --tracks (on in --phase 1 and 3).</span>";return;}
 const is=$("tkimg");is.innerHTML=stems.map(([s,l])=>`<option value="${esc(s)}">${esc(l)}</option>`).join("");if(stems.length<2)is.style.display="none";
 function f16(b64){const s=atob(b64),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);const v=new Uint16Array(u.buffer),o=new Float32Array(v.length);
  for(let i=0;i<v.length;i++){const h=v[i],sg=h&0x8000?-1:1,e=(h>>10)&31,m=h&1023;o[i]=e===0?sg*m*Math.pow(2,-24):e===31?(m?NaN:sg*Infinity):sg*(1+m/1024)*Math.pow(2,e-15);}return o;}
 function cm(t){t=Math.max(0,Math.min(1,t));return [255*Math.min(1,Math.max(0,1.5*t-0.2)),255*Math.min(1,Math.max(0,1.6*t-0.55)),255*Math.min(1,Math.max(0,0.5+1.2*t-1.6*t*t))];}
 function paint(cv,st,sc){const v=st._v||(st._v=f16(st.data));let mx=0;for(const x of v)if(x>mx)mx=x;const lin=$("tklin").checked,T=x=>lin?x/(mx||1):Math.asinh(Math.max(x,0))/Math.asinh(mx||1);
  cv.width=st.w*sc;cv.height=st.h*sc;const c=cv.getContext("2d"),im=c.createImageData(st.w,st.h);for(let i=0;i<v.length;i++){const [r,g,b]=cm(T(v[i]));im.data.set([r,g,b,255],4*i);}
  const t=document.createElement("canvas");t.width=st.w;t.height=st.h;t.getContext("2d").putImageData(im,0,0);c.imageSmoothingEnabled=false;c.drawImage(t,0,0,cv.width,cv.height);return v;}
 function load(stem){const go=()=>{D=TRK[stem]||[];const e=$("tkext"),v=e.value;e.innerHTML=D.map(d=>`<option>${d.ext}</option>`).join("");if(D.some(d=>d.ext===v))e.value=v;show();};
  if(TRK[stem])return go();const sc=document.createElement("script");sc.src=prefix+encodeURIComponent(stem)+"_tracks.js";sc.onload=go;sc.onerror=()=>{$("tkthumbs").innerHTML="<span class=muted>zoom-ins not found</span>";};document.head.appendChild(sc);}
 function show(){cur=D.find(d=>d.ext===$("tkext").value);const T=$("tkthumbs");T.innerHTML="";if(!cur)return;const k=$("tkkind").value;
  for(const st of cur.stamps.filter(s=>k==="all kinds"||s.kind===k)){const div=document.createElement("div");div.className="tkth";const cv=document.createElement("canvas");div.appendChild(cv);
   div.insertAdjacentHTML("beforeend",`<div>${esc(st.kind)}: ${f(st.E)} keV, ${st.npix} px${st.scale>1?`, ×1/${st.scale}`:""}</div>`);paint(cv,st,1);div.onclick=()=>big(st);T.appendChild(div);}
  if(!T.children.length)T.innerHTML="<span class=muted small>none of this kind</span>";}
 function big(st){$("tkbig").style.display="block";$("tkt").textContent=`${is.value} ${cur.ext}: ${st.kind}, cluster ${st.i}`;zoom=Math.max(2,Math.floor(560/Math.max(st.w,st.h)));
  const r=()=>{const v=paint($("tkc"),st,zoom);$("tkc").onmousemove=ev=>{const b=$("tkc").getBoundingClientRect(),x=Math.floor((ev.clientX-b.left)/b.width*st.w),y=Math.floor((ev.clientY-b.top)/b.height*st.h);
   if(x>=0&&y>=0&&x<st.w&&y<st.h)$("tkpv").textContent=`column ${st.box[0]+x*st.scale}, row ${st.box[1]+y*st.scale}: ${v[y*st.w+x].toFixed(2)} e-${st.scale>1?" (mean of "+st.scale+"×"+st.scale+")":""}`;};};
  r();$("tkc").onwheel=ev=>{ev.preventDefault();zoom=Math.max(1,Math.min(40,zoom+(ev.deltaY<0?1:-1)));r();};
  const p=[[`energy [keV] (${cur.energy})`,f(st.E,4)],["energy with the linear gain [keV]",f(st.E_lin,4)],["pixels",st.npix],["width STD_XY [px]",f(st.sxy)],["STD_X / STD_Y [px]",`${f(st.sx)} / ${f(st.sy)}`],["PCA elongation",f(st.elong)],["PCA length (95 %) [px]",f(st.length)],["position (x, y)",`${st.x}, ${st.y}`],["finder (0 threshold, 1 A_GMX, 2 Bayes)",st.finder],["clustering chain",cur.chain]];
  $("tkp").innerHTML=p.map(([a,b])=>`<tr><td>${a}</td><td>${esc(b??"–")}</td></tr>`).join("");}
 $("tkx").onclick=()=>$("tkbig").style.display="none";$("tkbig").onclick=ev=>{if(ev.target.id==="tkbig")$("tkbig").style.display="none";};
 document.addEventListener("keydown",ev=>{if(ev.key==="Escape")$("tkbig").style.display="none";});
 is.onchange=()=>load(is.value);$("tkext").onchange=show;$("tkkind").onchange=show;$("tklin").onchange=show;
 const h0=decodeURIComponent(location.hash.slice(1));if(stems.some(s=>s[0]===h0))is.value=h0;load(is.value);}
"""


# ---- topic pages: one subject of a module over all its images ------------------------------------------------------
TKEYS = ("dc_m", "dc_m_err", "dc", "dc_err", "rate", "noise", "gain", "chi2_m", "masked_pct", "hot_columns", "cti_x", "cti_y",
         "deferred_x", "deferred_y", "glow", "saturated", "events", "event_ratio", "clusters", "sr_dc", "extra_rows_dc",
         "pedestal", "baseline_rms", "resolved")


def write_topics(out, m, ims, ds_of, rows, nav, camp):
    root = "../"
    counts = {}
    for im in ims:
        p = (ds_of.get(im["stem"]) or (im["phase"], None))[0]
        counts[p] = counts.get(p, 0) + 1
    IMS = []
    for i, im in enumerate(ims):
        p = (ds_of.get(im["stem"]) or (im["phase"], None))[0]
        pr = im["params"]
        IMS.append(dict(n=i + 1, stem=im["stem"], label=im["label"], short=im["label"].split(" · ")[0], phase=str(p),
                        set=settings_text(pr), sub=f"{pr['npbin']}x{pr['nsbin']} · {pr['ndcm']} sk",
                        pb=pr["npbin"] * pr["nsbin"], t_on=(pr["exposure"] or 0) + (pr["readout"] or 0) / 2,
                        t=im["t"].timestamp() * 1000 if im["t"] else None,
                        exts={e: {k: x.get(k) for k in TKEYS} for e, x in im["exts"].items() if "gain" in x}))
    common = "const IMS=" + json.dumps(IMS, default=str) + ";" + TOPIC_JS
    acm = next((im["acm"] for im in ims), "")
    rep = tool_reports(rows)

    def reports(tools):
        h = "".join(f"<details><summary>{esc(lab)}: full reports</summary><div class='small'>"
                    + " · ".join(f"<a href='{root}{esc(hh)}'>{esc(n)}</a>" for n, hh in L["reports"]) + "</div></details>"
                    for (lab, t), L in sorted(rep.items()) if t in tools and L["reports"])
        return f"<h2>Reports</h2>{h}" if h else ""

    def g(*pat):
        return sorted(glob.glob(os.path.join(out, *pat)))
    stems = [im["stem"] for im in ims]
    for key, label in TOPICS:
        intro, body, script = TOPIC_INTRO[key], "", ""
        if key == "dc":
            fits = "".join(
                f"<details><summary>#{j + 1} · {esc(im['label'])}</summary>"
                + thumbs([x for x in (os.path.join(out, "dc_fits", f"{im['stem']}_{e}.png") for e in EXTS) if os.path.isfile(x)],
                         out, root, lambda x: x.rsplit("_", 1)[-1][:-4])
                + "<div class='small'>PDFs: " + " · ".join(
                    f"<a href='{root}plots/{esc(im['stem'])}_FitDarkCurrentProcess_DCfit{t}_{e}.pdf'>{e}{' (clusters removed)' if t else ''}</a>"
                    for e in EXTS if e in im["exts"] for t in ("", "_masked")) + "</div></details>"
                for j, im in enumerate(ims) if any(x.get("resolved") for x in im["exts"].values()))
            series = [os.path.relpath(x, out) for x in g("dc_series", f"{m}_ACM*_dc.html") + g("dc_series", f"{m}@*_dc.html")]
            body = ("<div class='btns'><span class='small muted'>units: <select id='u'><option value='bin'>per recorded pixel</option>"
                    "<option value='pix'>per unbinned pixel (/ NPBIN × NSBIN)</option><option value='rate'>rate per unbinned pixel per day</option>"
                    "</select></span></div><div id='c1'></div><div class='tw' id='t1'></div>"
                    "<h2>Over time</h2><div class='row2' id='tr'></div>"
                    f"<h2>The fits of every image (all pixels | clusters removed)</h2>{fits or '<div class=muted>no image with resolved peaks</div>'}"
                    + (f"<h2>Dark-current series (--dc-series)</h2><div class='btns'>" + "".join(
                        f"<a class='btn' href='{root}{esc(s)}'>series report: plots, settling, every frame →</a>" for s in series)
                       + "</div>" if series else "")
                    + reports(("images", "dc_series")))
            script = DC_JS
        elif key == "clusters":
            gn = g("gain_vs_charge", f"module_{acm}_*.png")
            widths = [x for s in stems for x in g("tracks", f"widths_{s}_*.png")]
            hist = [x for s in stems for x in g("hist", f"{s}_*.png")]
            comp = composite_html(out, m, root, composites(out, m))
            trk = [[im["stem"], f"#{i + 1} · {im['label']}"] for i, im in enumerate(ims) if im["has_tracks"]]
            body = ("<div id='c1'></div><div class='row2' id='tr'></div>"
                    + "<h2>Numbers by image</h2><div id='mt'></div>"
                    + "<h2>Cluster zoom-ins</h2>" + TRK_HTML
                    + (f"<h2>Gain against the charge in a pixel (g(n))</h2>{thumbs(gn, out, root)}" if gn else "")
                    + f"<h2>Fe-55 / Am-241 composites</h2>{comp or '<div class=muted small>none yet (--composite; on in every --phase)</div>'}"
                    + (f"<details><summary>Cluster width against energy ({len(widths)})</summary>{thumbs(widths, out, root)}</details>" if widths else "")
                    + (f"<details><summary>Histograms (--hist) ({len(hist)})</summary>{thumbs(hist, out, root)}</details>" if hist else ""))
            script = (CL_JS + TRK_JS + "trkInit(" + json.dumps(trk) + ",'../image/data/');")
        elif key == "noise":
            corr = g("correlated_noise", "synchro_*.png") + [x for s in stems for x in g("correlated_noise", f"{s}.png")]
            illum = g("illumination", f"ccd_{m}_*.png")
            sv = g("skip_variance", "*.png")
            arr = g("array_noise", "*.png")
            XT = [dict(n=i + 1, label=im["label"], m=im["crosstalk"]) for i, im in enumerate(ims) if im.get("crosstalk")]
            pk = packet_html(root, nav.get("packet", {}).get(m), None, m)
            body = ("<div id='c1'></div><div class='row2' id='tr'></div><h2>Numbers by image</h2><div id='mt'></div>"
                    + (f"<h2>Traces and noise spectra (level-0 traces, PSD traces)</h2>{pk}" if pk else "")
                    + "<h2>Crosstalk between the CCDs</h2><div id='xt'></div>"
                    + (f"<h2>Correlated noise (--correlated-noise)</h2>{thumbs(corr, out, root)}" if corr else "")
                    + (f"<h2>Array noise and crosstalk (--array-noise)</h2>{thumbs(arr, out, root)}" if arr else "")
                    + (f"<h2>Skip variance against NDCMPRE (--skip-variance)</h2>{thumbs(sv, out, root)}" if sv else "")
                    + (f"<h2>Illumination (--illumination)</h2>{thumbs(illum, out, root)}" if illum else ""))
            script = "const XT=" + json.dumps(XT, default=str) + ";" + NOISE_JS
        elif key == "defects":
            dm = defects_html(out, root, defect_maps(out, m))
            sr = g("sr", f"{m}_ACM*.png") + g("sr", f"{m}@*.png")
            body = (f"<h2>Composite images and defect maps</h2>{dm or '<div class=muted small>none yet (--defect-map; on in every --phase)</div>'}"
                    "<h2>Numbers by image</h2><div id='mt'></div>"
                    + (f"<h2>Serial-register images (--sr)</h2>{thumbs(sr, out, root)}" if sr else "")
                    + reports(("defects", "sr", "packet")))
            script = DEF_JS
        else:
            body = ("<div class='btns'><select id='fp'><option value=''>every phase</option></select><select id='fs'><option value=''>"
                    "every setting</option></select><input id='fq' placeholder='filter' size='24'></div><div class='tw' id='il'></div>")
            script = IMG_JS
        crumbs = [("Home", f"{root}index.html"), (m, f"{safe(m)}.html"), (label, None)]
        page(os.path.join(out, "modules", f"{safe(m)}_{key}.html"), f"{m} · {label} · CICERO",
             f"<h1>{esc(m)} · {esc(label)}</h1><div class='muted small'>{intro}</div>" + body + review_block(f"Reviews and notes: {label}"),
             root, topbar(root, crumbs, m, nav, "topic", key), tabs(root, m, nav, key, counts),
             common + script + (review_script(camp, m, key, f"{m} {label}", f"whole {label}") if camp is not None else ""),
             reviews=camp is not None)


TOPIC_INTRO = {
    "dc": "Every image of the module: each extension's dark current with the clusters removed (filled) and with all pixels (open). "
          "#n: the image's number in time order (the table and the Images tab use the same numbers).",
    "clusters": "Gain, clusters and events of every image, the zoom-ins on clusters, g(n) and the Fe-55 composites.",
    "noise": "Read noise and baseline of every image, the crosstalk between the CCDs, correlated noise (also over the "
             "whole array), skip variance.",
    "defects": "The median composite images with their defects (hot and cold columns and pixels), and per image the hot "
               "columns, CTI, glow and serial-register charge.",
    "images": "Every image of the module, newest last. Click one for its page (picture, fits, numbers)."}

TOPIC_JS = r"""
const EXS=["EXT1","EXT2","EXT3","EXT4"],$$=id=>document.getElementById(id),plain=s=>s.replace(/<text[^>]*>filled:[^<]*<\/text>/,"");
const phl=p=>p==="other"?"other":"phase "+p,iml=im=>`<a href="../image/${encodeURIComponent(im.stem)}.html">#${im.n} · ${esc(im.short)}</a>`;
function conv(im,v,u){if(v==null)return null;if(!u||u==="bin")return v;const px=v/(im.pb||1);if(u==="pix")return px;return im.t_on>0?px*86400/im.t_on:null;}
function byImage(key,title,ylab,o={}){const L=IMS.filter(im=>EXS.some(e=>im.exts[e]&&im.exts[e][key]!=null));if(!L.length)return `<div class="muted small">${esc(title)}: no values</div>`;
 const s=dots(L.map(im=>({name:"#"+im.n,sub:im.sub,pts:EXS.filter(e=>im.exts[e]).map(e=>{const x=im.exts[e];return {y:conv(im,x[key],o.u),e:o.err&&(!o.u||o.u==="bin")?x[o.err]:null,y2:o.key2?conv(im,x[o.key2],o.u):null,c:col(e),lab:`#${im.n} ${e}`,short:e.replace("EXT","")};})})),title,ylab,null);
 return o.key2?s:plain(s);}
function trends(defs){return defs.map(([k,t,y])=>trend(EXS.map(e=>({name:e,c:col(e),pts:IMS.filter(im=>im.exts[e]&&im.t).map(im=>({t:im.t,y:im.exts[e][k],lab:`#${im.n} ${im.short}`}))})),t,y)).join("");}
function metricTable(el,opts){const id=el+"s";$$(el).innerHTML=`<div class="btns"><select id="${id}">${opts.map(([k,l],i)=>`<option value="${i}">${esc(l)}</option>`).join("")}</select></div><div class="tw" id="${el}t"></div>`;
 const draw=()=>{const [k,l,n]=opts[+$$(id).value];$$(el+"t").innerHTML=`<table><tr><th>image</th><th>phase</th><th>setting</th>${EXS.map(e=>`<th><span class="dot" style="background:${col(e)}"></span>${e}</th>`).join("")}</tr>`
  +IMS.map(im=>`<tr><td>${iml(im)}</td><td>${phl(im.phase)}</td><td>${esc(im.set)}</td>${EXS.map(e=>`<td>${im.exts[e]?f(im.exts[e][k],n||3):"–"}</td>`).join("")}</tr>`).join("")+"</table>";};
 $$(id).onchange=draw;draw();}
"""

DC_JS = r"""
function draw(){const u=$$("u").value,ul={bin:"e-/binned pix",pix:"e-/unbinned pix",rate:"e-/pix/day"}[u];
 $$("c1").innerHTML=byImage("dc_m","Dark current by image and extension",ul,{u,err:"dc_m_err",key2:"dc"});
 const R=IMS.filter(im=>EXS.some(e=>im.exts[e]));
 $$("t1").innerHTML=`<table><tr><th>image</th><th>phase</th><th>setting</th>${EXS.map(e=>`<th><span class="dot" style="background:${col(e)}"></span>${e}</th>`).join("")}<th>max / min</th></tr>`
  +R.map(im=>{const v=EXS.map(e=>im.exts[e]&&im.exts[e].resolved?conv(im,im.exts[e].dc_m,u):null),ok=v.filter(x=>x>0);
   return `<tr><td>${iml(im)}</td><td>${phl(im.phase)}</td><td>${esc(im.set)}</td>${v.map((x,i)=>`<td>${x==null?(im.exts[EXS[i]]?"<span class=muted>n/r</span>":"–"):f(x,4)}</td>`).join("")}<td>${ok.length>1?f(Math.max(...ok)/Math.min(...ok)):"–"}</td></tr>`;}).join("")+`</table><div class="small muted">Dark current with the clusters removed [${ul}]; n/r: peaks not resolved (no dark current); max / min: the spread between the extensions.</div>`;}
$$("u").onchange=draw;draw();
$$("tr").innerHTML=trends([["rate","Dark-current rate, clusters removed","e-/pix/day"],["dc_m","Dark current, clusters removed","e-/binned pix"]]);
"""

CL_JS = r"""
$$("c1").innerHTML=byImage("gain","Gain by image and extension","ADU/e-");
$$("tr").innerHTML=trends([["gain","Gain","ADU/e-"],["events","Events per Mpix","per Mpix"]]);
metricTable("mt",[["clusters","clusters",6],["events","events per Mpix"],["event_ratio","events vs the other CCDs"],["gain","gain [ADU/e-]",5],["masked_pct","pixels removed with the clusters [%]"]]);
"""

NOISE_JS = r"""
$$("c1").innerHTML=byImage("noise","Read noise by image and extension","e-");
$$("tr").innerHTML=trends([["noise","Read noise","e-"],["baseline_rms","Baseline row-to-row rms","ADU"]]);
metricTable("mt",[["noise","read noise [e-]"],["baseline_rms","baseline row-to-row rms [ADU]"],["pedestal","pedestal level [ADU]",6],["saturated","saturated pixels"]]);
if(!XT.length)$$("xt").innerHTML="<div class='muted small'>no crosstalk measured</div>";else{
 $$("xt").innerHTML=`<div class="btns"><select id="xs">${XT.map((x,i)=>`<option value="${i}">#${x.n} · ${esc(x.label)}</option>`).join("")}</select></div><div class="tw" id="xm"></div><div class="small muted">Charge seen in the receiving CCD per electron in the source CCD (× 1e-4); bold: at least 5 sigma.</div>`;
 const dr=()=>{const M=XT[+$$("xs").value].m,ex=[...new Set(Object.keys(M).flatMap(k=>k.split("->")))].sort();
  $$("xm").innerHTML=`<table><tr><th>source ↓ / receiver →</th>${ex.map(e=>`<th>${e}</th>`).join("")}</tr>${ex.map(a=>`<tr><td><span class="dot" style="background:${col(a)}"></span>${a}</td>${ex.map(b=>{const v=M[a+"->"+b];if(!v)return "<td class=muted>–</td>";const sg=Math.abs(v[0])>=5*v[1];
   return `<td title="${f(v[0],3)} ± ${f(v[1],2)}">${sg?"<b>":""}${(v[0]*1e4).toFixed(2)} ± ${(v[1]*1e4).toFixed(2)}${sg?"</b>":""}</td>`;}).join("")}</tr>`).join("")}</table>`;};
 $$("xs").value=XT.length-1;$$("xs").onchange=dr;dr();}
"""

DEF_JS = r"""
metricTable("mt",[["hot_columns","hot columns"],["cti_x","CTI x (first look, per transfer)"],["cti_y","CTI y (first look, per transfer)"],["deferred_x","deferred charge x"],["deferred_y","deferred charge y"],["glow","glow index"],["sr_dc","serial-register dark charge (overscan columns) [e-/pix]"],["extra_rows_dc","dark charge in the rows after the CCD [e-/pix]"]]);
"""

IMG_JS = r"""
const P=[...new Set(IMS.map(i=>i.phase))],S=[...new Set(IMS.map(i=>i.set))];
$$("fp").innerHTML+=P.map(p=>`<option value="${esc(p)}">${phl(p)}</option>`).join("");$$("fs").innerHTML+=S.map(s=>`<option>${esc(s)}</option>`).join("");
function draw(){const p=$$("fp").value,s=$$("fs").value,q=$$("fq").value.toLowerCase();const L=IMS.filter(i=>(!p||i.phase===p)&&(!s||i.set===s)&&(!q||(i.label+" "+i.stem).toLowerCase().includes(q)));
 $$("il").innerHTML=`<table><tr><th>image</th><th>phase</th><th>setting</th>${EXS.map(e=>`<th><span class="dot" style="background:${col(e)}"></span>${e} DC, clusters removed [e-/pix]</th>`).join("")}<th>noise (mean) [e-]</th><th>file</th></tr>`
  +L.map(im=>{const nz=EXS.map(e=>im.exts[e]&&im.exts[e].noise).filter(x=>x!=null);return `<tr><td>${iml(im)}</td><td>${phl(im.phase)}</td><td>${esc(im.set)}</td>${EXS.map(e=>`<td>${!im.exts[e]?"–":im.exts[e].resolved?f(im.exts[e].dc_m,4):"<span class=muted>n/r</span>"}</td>`).join("")}<td>${nz.length?f(nz.reduce((a,b)=>a+b,0)/nz.length):"–"}</td><td class="small muted" style="text-align:left">${esc(im.stem)}</td></tr>`;}).join("")+`</table><div class="small muted">${L.length} of ${IMS.length} image(s) · n/r: peaks not resolved</div>`;}
["fp","fs"].forEach(i=>$$(i).onchange=draw);$$("fq").oninput=draw;draw();
"""
