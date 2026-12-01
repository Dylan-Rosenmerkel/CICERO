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
Every page: a bar with home, where you are, the module (menu and arrows: the same page of the next module) and, on
image pages, the images of the module (menu and arrows); the keyboard arrows do the same. The older overview with
every number is overview.html.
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
PHASE_STUDIES = {1: ("tracks", "hist", "correlated_noise", "skip_variance", "illumination"), 2: ("scan", "hist"),
                 3: ("scan", "tracks", "hist"), "other": None}
STUDY_LABELS = {"tracks": "Track gallery", "hist": "Histograms", "correlated_noise": "Correlated noise",
                "skip_variance": "Skip variance (NDCMPRE)", "illumination": "Illumination (LED / hot wire)",
                "scan": "Scan / stability", "dc_fits": "Dark current by extension (all images)"}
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
             ndcm=m.get("NDCM", m.get("NSKIPS")), exposure=_num(m.get("EXPOSURE")) or 0.0, readout=ro)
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
                       hist=c.get("dc_hist") if "error" not in (c.get("dc_hist") or {"error": 1}) else None)
    label_t = t0.strftime("%d %b %Y %H:%M") if t0 else "time unknown"
    return dict(stem=rec["stem"], acm=acm, module=mods_of(acm), time=str(m.get("DATEINI") or ""), t=t0, t_end=t1,
                label=f"{label_t} · {settings_text(p)}", params=p, phase=rec.get("phase") or "other", dataset_name=ds,
                exts=exts, viewer=rec.get("viewer") or {}, has_tracks=bool(rec.get("tracks")))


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
def build(out, cores, ccd_rows, mods_of, camp, reviews):
    """write index.html, modules/, image/ from the campaign records; returns one summary line"""
    imgs = [x for x in (image_entry(c, mods_of, camp) for c in cores) if x]
    by_mod = {}
    for im in imgs:
        by_mod.setdefault(im["module"], []).append(im)
    for r in ccd_rows:
        by_mod.setdefault(r["module"], [])
    mods = sorted(by_mod, key=natural)
    os.makedirs(os.path.join(out, "modules"), exist_ok=True)
    os.makedirs(os.path.join(out, "image"), exist_ok=True)
    rows_of = {}
    for r in ccd_rows:
        rows_of.setdefault(r["module"], {})[r["ext"]] = r
    studies = {k: os.path.isfile(os.path.join(out, k, "index.html")) for k in STUDY_LABELS}
    phases_of = {m: sorted({im["phase"] for im in by_mod[m]}, key=lambda p: (p == "other", str(p))) for m in mods}
    nav = dict(mods=mods, phases=phases_of)
    n_img = 0
    for m in mods:
        ims = sorted(by_mod[m], key=lambda x: (x["t"] or datetime.datetime.min, x["stem"]))
        per_phase = {p: datasets([im for im in ims if im["phase"] == p]) for p in phases_of[m]}
        write_module(out, m, ims, per_phase, rows_of.get(m, {}), nav, studies, camp, reviews)
        for p, dss in per_phase.items():
            write_phase(out, m, p, dss, rows_of.get(m, {}), nav, studies, camp)
        ds_of = {im["stem"]: (p, d) for p, dss in per_phase.items() for d in dss for im in d["images"]}
        for i, im in enumerate(ims):
            write_image(out, m, im, ims, i, ds_of.get(im["stem"]), nav, camp)
            n_img += 1
    write_home(out, mods, by_mod, rows_of, studies, camp)
    return (f"Home      index.html             {len(mods)} module page(s), {sum(len(v) for v in phases_of.values())} phase "
            f"page(s), {n_img} image page(s)  (detailed grid: overview.html)")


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
.tabs a.on{background:var(--accent);color:#fff;border-color:var(--accent)}.tabs a.off{opacity:.4;pointer-events:none}.tabs .n{font-size:11px;opacity:.8;margin-left:4px}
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
 let s=`<svg class="ch" viewBox="0 0 ${W} ${H}" style="max-width:${W}px" role="img" aria-label="${esc(title)}"><text x="${L}" y="18" font-size="13" font-weight="600" fill="var(--fg)">${esc(title)}</text>`;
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
 return s+`<text x="${L}" y="${H-5}" font-size="10" fill="var(--muted)">filled: clusters masked · open: unmasked · n/r: peaks not resolved (no dark current)</text></svg>`;}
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
// the top bar: module menu / arrows go to the same kind of page of another module; keyboard arrows too
function navInit(){lightbox();const sel=document.getElementById("modsel");if(sel)sel.onchange=()=>{location.href=sel.value;};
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
    """crumbs: [(label, href or None)]; kind: 'module' | 'phase' (the module menu keeps the page kind)"""
    h = [f"<nav class='top'><a class='home' href='{root}index.html'>⌂ CICERO</a><span class='crumb'>"
         + " › ".join(f"<a href='{esc(u)}'>{esc(l)}</a>" if u else f"<b>{esc(l)}</b>" for l, u in crumbs) + "</span>"]
    if mod is not None and nav:
        mods = nav["mods"]
        i = mods.index(mod)

        def target(m):
            if kind == "phase" and phase in nav["phases"].get(m, []):
                return f"{root}modules/{safe(m)}_phase{phase}.html"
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
    h.append(f"<span class='right'><a href='{root}overview.html'>all CCDs</a><a href='{root}dc_fits/index.html'>dark current</a>"
             f"<a href='{root}summary.txt'>summary.txt</a></span></nav>")
    return "".join(h)


def tabs(root, mod, nav, current, counts):
    items = [("summary", "Summary", f"{root}modules/{safe(mod)}.html")] + [
        (p, PHASES[p].split(" · ")[0], f"{root}modules/{safe(mod)}_phase{p}.html") for p in (1, 2, 3, "other")
        if p != "other" or "other" in nav["phases"].get(mod, [])]
    return "<div class='tabs'>" + "".join(
        f"<a class='{'on' if k == current else ('off' if k != 'summary' and k not in nav['phases'].get(mod, []) else '')}' "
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
    return f"<h2>{esc(title)}</h2><div class='card' id='rv'></div>"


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


def write_home(out, mods, by_mod, rows_of, studies, camp):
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
    other = " · ".join(f"<a href='{k}/index.html'>{esc(STUDY_LABELS[k])}</a>" for k, ok in studies.items() if ok)
    body = (f"<h1>{esc(os.path.basename(os.path.abspath(out)))}</h1><div class='muted'>{len(mods)} module(s) · "
            f"{sum(len(v) for v in by_mod.values())} image(s) · updated {datetime.datetime.now():%d %b %Y %H:%M} · "
            f"<span class='chip c-pass'>{nv['pass']} pass</span> <span class='chip c-warn'>{nv['warn']} warn</span> "
            f"<span class='chip c-fail'>{nv['fail']} fail</span> <span class='small'>(limits are placeholders)</span></div>"
            f"<p class='muted small'>Each box: an extension's best (lowest) dark-current rate over its images (clusters masked, per "
            f"unbinned pixel per day: comparable between exposures and binnings), its best noise and latest gain, in its "
            f"verdict's colour. Click a module or an extension.</p>"
            f"<div class='mods'>{''.join(cards)}</div>"
            + f"<p class='small muted'>Also: {other + ' · ' if other else ''}<a href='overview.html'>every CCD with every number</a></p>")
    extra_css = (".mods{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(520px,1fr))}"
                 ".mod{padding:10px 12px}.mh{display:flex;justify-content:space-between;align-items:baseline;color:var(--fg);font-size:16px;margin-bottom:6px}"
                 ".exts{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}.ext{display:block;background:var(--bg);border:1px solid var(--line);border-radius:8px;"
                 "padding:6px 8px;color:var(--fg);font-size:12px}.ext:hover{border-color:var(--accent);text-decoration:none}.eh{display:flex;justify-content:space-between;margin-bottom:2px}"
                 ".u{color:var(--muted);font-size:10px}@media (max-width:600px){.mods{grid-template-columns:1fr}.exts{grid-template-columns:repeat(2,1fr)}}")
    page(os.path.join(out, "index.html"), "CICERO · " + os.path.basename(os.path.abspath(out)), f"<style>{extra_css}</style>" + body,
         "", topbar("", [("Home", None)]))


# ---- module page ---------------------------------------------------------------------------------------------------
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


def write_module(out, m, ims, per_phase, rows, nav, studies, camp, reviews):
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
        lines = [("best dark-current rate (masked)", f"{f(dcb)} e-/pix/day" + (f"<div class='muted small'>{esc(imb['label'])}</div>" if imb else "")),
                 ("dark current, latest (masked)", f"{f(latest(ims, e, 'dc_m'))} e-/pix"),
                 ("best noise", f"{f(nob)} e-" + (f"<div class='muted small'>{esc(imn['label'])}</div>" if imn else "")),
                 ("gain (latest)", f"{f(latest(ims, e, 'gain'), 4)} ADU/e-"),
                 ("hot columns (latest)", f(latest(ims, e, "hot_columns"))),
                 ("CTI x / y (latest, first look)", f"{f(latest(ims, e, 'cti_x'))} / {f(latest(ims, e, 'cti_y'))}"),
                 ("events vs other CCDs (latest)", f(latest(ims, e, "event_ratio"))),
                 ("serial-register dark charge (latest)", f"{f(latest(ims, e, 'sr_dc'))} e-/pix")]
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
    for p in (1, 2, 3, "other"):
        dss = per_phase.get(p)
        if not dss:
            if p != "other":
                pc.append(f"<div class='card v-na'><h3>{esc(PHASES[p])}</h3><div class='muted small'>no data yet (run with "
                          f"<code>--phase {p}</code>)</div></div>")
            continue
        ims_p = [im for d in dss for im in d["images"]]
        a, b = ims_p[0]["t"], ims_p[-1]["t"]
        pc.append(f"<a class='card' style='display:block;color:var(--fg)' href='{safe(m)}_phase{p}.html'><h3>{esc(PHASES[p])} →</h3>"
                  f"<div class='small'>{len(dss)} dataset(s) · {len(ims_p)} image(s)"
                  + (f" · {a:%d %b %H:%M} – {b:%d %b %H:%M}" if a and b else "") + "</div><ul class='small muted'>"
                  + "".join(f"<li>{esc(d['label'])}</li>" for d in dss[:4]) + (f"<li>… {len(dss) - 4} more</li>" if len(dss) > 4 else "")
                  + "</ul></a>")
    rep = tool_reports(rows)
    rep_html = "".join(f"<details><summary>{esc(lab)}</summary><div class='small'><a href='{root}{esc(L['overview'])}'>overview of every module</a>"
                       + "".join(f" · <a href='{root}{esc(h)}'>{esc(n)}</a>" for n, h in L["reports"]) + "</div></details>"
                       for (lab, _), L in sorted(rep.items()))
    acm = next((im["acm"] for im in ims), "")
    body = (f"<style>.pc{{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(420px,1fr))}}.pc table{{width:100%}}"
            f".pc td{{white-space:normal}}.pc td:first-child{{width:48%}}</style>"
            f"<h1>{esc(m)}</h1><div class='muted'>ACM {esc(acm)} · {len(ims)} image(s)</div>"
            f"<h2>Performance by extension</h2><div class='pc'>{''.join(cards)}</div>"
            f"<h2>Commissioning phases</h2><div class='grid'>{''.join(pc)}</div>"
            f"<h2>Over time</h2><div class='row2' id='tr'></div>"
            + review_block()
            + (f"<h2>Reports</h2>{rep_html}" if rep_html else ""))
    td = [dict(t=im["t"].timestamp() * 1000 if im["t"] else None, lab=im["label"], phase=str(im["phase"]),
               exts={e: {k: x.get(k) for k in ("dc_m", "rate", "noise", "gain")} for e, x in im["exts"].items() if "gain" in x})
          for im in ims if im["t"]]
    script = ("const TD=" + json.dumps(td, default=str) + ";const EXS=['EXT1','EXT2','EXT3','EXT4'];"
              "const ser=k=>EXS.map(e=>({name:e,c:col(e),pts:TD.filter(d=>d.exts[e]).map(d=>({t:d.t,y:d.exts[e][k],lab:d.lab+' · phase '+d.phase}))}));"
              "document.getElementById('tr').innerHTML=trend(ser('rate'),'Dark-current rate (masked)','e-/pix/day')+trend(ser('dc_m'),'Dark current (masked, as fitted)','e-/binned pix')"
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
    """[(image type label, [png paths], energy rows)] of the Fe-55 composites of a module (every plot: the comparison
    of the extensions first, then each extension's)"""
    res = []
    for d in sorted(glob.glob(os.path.join(out, "composite*", "Fe_55_Analysis_Plots", m, "*"))):
        pngs = sorted(glob.glob(os.path.join(d, "compare", "*.png"))) + sorted(glob.glob(os.path.join(d, "ext*", "*.png")))
        rows = []
        es = os.path.join(d, "energy_summary.csv")
        if os.path.isfile(es):
            rows = [l.strip().split(",") for l in open(es) if l.strip()]
        if pngs or rows:
            res.append((os.path.relpath(d, out), pngs, rows))
    return res


def write_phase(out, m, p, dss, rows, nav, studies, camp=None):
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
                         params=d["images"][0]["params"], latest=latest_im["stem"]))
    rel_tools = PHASE_TOOLS.get(p)
    rep = {k: v for k, v in tool_reports(rows).items() if rel_tools is None or k[1] in rel_tools}
    rep_html = "".join(f"<details><summary>{esc(lab)}</summary><div class='small'><a href='{root}{esc(L['overview'])}'>overview of every module</a>"
                       + "".join(f" · <a href='{root}{esc(h)}'>{esc(n)}</a>" for n, h in L["reports"]) + "</div></details>"
                       for (lab, _), L in sorted(rep.items()))
    rel_st = PHASE_STUDIES.get(p)
    st_html = " · ".join(f"<a href='{root}{k}/index.html'>{esc(STUDY_LABELS[k])}</a>" for k, ok in studies.items()
                         if ok and k != "dc_fits" and (rel_st is None or k in rel_st))
    stems = [im["stem"] for d in dss for im in d["images"]]
    sizes = {f"{im['params']['nrow']}x{im['params']['ncol']}_{im['params']['npbin']}x{im['params']['nsbin']}"
             for d in dss for im in d["images"]}
    types = {mm.group(1) for s_ in stems for mm in [re.search(r"(Image_\d+)", s_)] if mm}
    comp = [c for c in composites(out, m)
            if p == "other" or any(os.path.basename(c[0]).startswith(t + "_") for t in types)]
    comp_html = ""
    for lab, pngs, erows in comp:
        t = ("<div class='tw'><table>" + "".join("<tr>" + "".join((f"<th>{esc(c)}</th>" if i == 0 else f"<td>{esc(c)}</td>") for c in r) + "</tr>"
                                                 for i, r in enumerate(erows)) + "</table></div>") if erows else ""
        name = lab.split(os.sep)[-1].replace(f"_{m}_list", "").replace("_", " ")
        comp_html += (f"<details open><summary>{esc(name)}: K-alpha / K-beta fits front and back, CTI, composite images "
                      f"({len(pngs)} plots)</summary>{t}"
                      + thumbs(pngs, out, root, lambda x: x.split(os.sep)[-2].replace("compare", "all") + " · "
                               + os.path.splitext(os.path.basename(x))[0].replace("_", " ")) + "</details>")
    if not comp_html:
        comp_html = ("<div class='muted small'>Not made for this module yet. The group's Fe-55 / Am-241 composite (K-alpha / K-beta "
                     "fits front and back per CCD, CTI, composite cluster images) runs on the images of a run whose names "
                     "contain Image_&lt;N&gt;:</div><div class='cmd'><code id='cc'>run_CICERO images.txt --composite --module-list modules.csv"
                     + (f" --phase {p}" if p != "other" else "") + " --campaign .</code><button onclick=\"navigator.clipboard&&"
                     "navigator.clipboard.writeText(document.getElementById('cc').textContent)\">copy</button></div>")
    dm_html = ""
    for lab, pngs, href in defect_maps(out, m):
        if p != "other" and not any(lab.endswith("_" + z) for z in sizes):      # the groups of this phase's images
            continue
        size = lab.split("_", 2)[-1] if lab.count("_") >= 2 else lab
        dm_html += (f"<details open><summary>{esc(size.replace('_', ' · '))} ({len(pngs)} plots)</summary>"
                    + (f"<div class='btns'><a class='btn' href='{root}{esc(href)}'>interactive defect map (zoom, defects list) →</a></div>" if href else "")
                    + thumbs(pngs, out, root) + "</details>")
    if not dm_html:
        dm_html = ("<div class='muted small'>None for this module yet: the median composite of every group of images of one "
                   "size, with hot / cold columns and pixels (the group's Image_4 method; best with >= 6 full-array images). "
                   "Made by <code>--defect-map</code> (on in every <code>--phase</code>).</div>")
    plots_html = "".join(f"<details open><summary>{esc(t)} ({len(ps)})</summary>{thumbs(ps, out, root)}</details>"
                         for t, ps in phase_plots(out, m, p, stems))
    body = (f"<h1>{esc(m)} · {esc(PHASES[p])}</h1><div class='muted'>{len(dss)} dataset(s) · "
            f"{sum(len(d['images']) for d in dss)} image(s). A dataset: images of one setting taken in one go.</div>"
            f"<div class='btns'><a class='btn' href='{safe(m)}.html'>← {esc(m)} summary</a>"
            + "".join(f"<a class='btn' href='#{d['id']}'>{esc(d['label'].split(' · ')[0])}</a>" for d in dss) + "</div>"
            f"<div id='dss'></div><div id='cmp'></div>"
            f"<h2>Composite images and defect maps</h2>{dm_html}"
            f"<h2>Fe-55 / Am-241 composite (MakeComposite, on the g(n)-corrected clusters when there are)</h2>{comp_html}"
            + (f"<h2>Plots of this phase</h2>{plots_html}" if plots_html else "")
            + (f"<h2>Reports for this phase</h2>{rep_html}" if rep_html else "")
            + (f"<h2>Studies</h2><div class='small'>{st_html}</div>" if st_html else "")
            + review_block(f"Reviews and notes: {PHASES[p].split(' · ')[0]}"))
    script = r"""const DS=__DATA__,EX=["EXT1","EXT2","EXT3","EXT4"];let tag="masked";
function unit(d,v){const u=document.getElementById("unit")?.value||"bin";if(v==null)return null;if(u==="bin")return v;const px=v/((d.params.npbin||1)*(d.params.nsbin||1));if(u==="pix")return px;
 const t=(d.params.exposure||0)+(d.params.readout||0)/2;return t>0?px*86400/t:null;}
function ul(){const u=document.getElementById("unit")?.value||"bin";return u==="bin"?"dark current [e-/binned pix]":u==="pix"?"dark current [e-/unbinned pix]":"dark current [e-/pix/day]";}
function card(d){const mm=d.means,anyR=EX.some(e=>mm[e]&&mm[e].resolved);if(!anyR){
 const im=d.images.map(i=>`<a href="../image/${encodeURIComponent(i.stem)}.html">${esc(i.label)}</a>`).join(" · ");
 return `<div class="card" id="${d.id}"><h3>${esc(d.label)}</h3><div class="muted">The electron peaks are not resolved (e.g. 1-skip images): no dark current is measured. Noise and gain: ${EX.filter(e=>mm[e]).map(e=>`${e} ${f(mm[e].noise)} e- / ${f(mm[e].gain,4)}`).join(" · ")}. Open the image for the picture and every number.</div><details open><summary>Images (${d.images.length})</summary><div class="small">${im}</div></details></div>`;}
 const pts=EX.filter(e=>mm[e]).map(e=>({y:mm[e].resolved?mm[e].dc_m:null,e:mm[e].dc_m_sd,y2:mm[e].resolved?mm[e].dc:null,c:col(e),lab:e,short:e}));
 const tb=`<div class="tw"><table><tr><th>extension</th><th>DC masked [e-/pix]</th><th>DC unmasked</th><th>rate [e-/pix/day]</th><th>noise [e-]</th><th>gain [ADU/e-]</th><th>CTI x / y</th><th>events / Mpix</th><th>images</th></tr>${EX.filter(e=>mm[e]).map(e=>{const x=mm[e];
  return `<tr><td><span class="dot" style="background:${col(e)}"></span>${e}</td><td>${x.resolved?f(x.dc_m,4)+(x.dc_m_sd!=null?" ± "+f(x.dc_m_sd,2):""):"<span class=muted>not resolved</span>"}</td><td>${x.resolved?f(x.dc,4):"–"}</td><td>${f(x.rate)}</td><td>${f(x.noise)}</td><td>${f(x.gain,4)}</td><td>${f(x.cti_x)} / ${f(x.cti_y)}</td><td>${f(x.events)}</td><td>${x.n}</td></tr>`;}).join("")}</table></div><div class="muted small">means over the dataset's images (± their spread)</div>`;
 const im=d.images.map(i=>`<a href="../image/${encodeURIComponent(i.stem)}.html">${esc(i.label)}</a>`).join(" · ");
 const hs=Object.keys(d.hist).length?hists(EX.filter(e=>d.hist[e]).map(e=>({name:e,c:col(e),h:d.hist[e]})),tag,"Pixel charge, all extensions (latest image, "+tag+")"):"";
 return `<div class="card" id="${d.id}"><h3>${esc(d.label)}</h3><div class="row2"><div>${dots([{name:"",pts}],"Dark current by extension","dark current [e-/pix]",null)}</div><div>${hs}</div></div>${tb}
  ${d.series.length>1?`<div class="row2">${trend(EX.map(e=>({name:e,c:col(e),pts:d.series.filter(q=>q.exts[e]&&q.t).map(q=>({t:q.t,y:q.exts[e].dc_m,lab:q.lab}))})),"Dark current (masked) over the dataset","e-/pix")}${trend(EX.map(e=>({name:e,c:col(e),pts:d.series.filter(q=>q.exts[e]&&q.t).map(q=>({t:q.t,y:q.exts[e].noise,lab:q.lab}))})),"Noise over the dataset","e-")}</div>`:""}
  ${d.fits.length?`<h3>Dark-current fits of the latest image (unmasked | masked)</h3><div class="thumbs">${d.fits.map(x=>`<a href="../${x}"><img src="../${x}" loading="lazy"><div class="cap">${esc(x.split("_").pop().replace(".png",""))}</div></a>`).join("")}</div>`:""}
  <details open><summary>Images (${d.images.length})</summary><div class="small">${im}</div></details></div>`;}
function draw(){document.getElementById("dss").innerHTML=`<h2>Datasets <span class="small muted">histograms: <select id="tg"><option value="masked">masked</option><option value="unmasked">unmasked</option></select></span></h2>`+DS.map(card).join("");
 const tg=document.getElementById("tg");tg.value=tag;tg.onchange=()=>{tag=tg.value;draw();};
 if(DS.length>1){const c=document.getElementById("cmp");const u=document.getElementById("unit")?.value||"bin";
  const groups=DS.map((d,i)=>({name:`#${i+1}`,sub:`${d.params.npbin}x${d.params.nsbin} · ${d.params.ndcm} sk`,pts:EX.filter(e=>d.means[e]).map(e=>({y:d.means[e].resolved?unit(d,d.means[e].dc_m):null,e:null,c:col(e),lab:`#${i+1} ${e}`,short:e.replace("EXT","")}))}));
  c.innerHTML=`<h2>Datasets compared <span class="small muted">units: <select id="unit"><option value="bin">per binned pixel (as fitted)</option><option value="pix">per unbinned pixel (/ NPBIN × NSBIN)</option><option value="rate">rate per unbinned pixel per day</option></select></span></h2>`
   +dots(groups,"Dark current (masked) by dataset and extension",ul(),null)+`<div class="small muted">${DS.map((d,i)=>`#${i+1}: <a href="#${d.id}">${esc(d.label)}</a>`).join("<br>")}</div>`
   +`<div class="small muted">Units: plain divisions, no model; charge that does not grow with binning or time (serial register, readout) stays in the number.</div>`;
  const us=document.getElementById("unit");us.value=u;us.onchange=draw;}}
draw();""".replace("__DATA__", json.dumps(data, default=str)) + (
        review_script(camp, m, f"phase{p}", f"{m} {PHASES[p]}", f"whole {PHASES[p].split(' · ')[0]}") if camp is not None else "")
    page(os.path.join(out, "modules", f"{safe(m)}_phase{p}.html"), f"{m} · {PHASES[p]} · CICERO", body, root,
         topbar(root, [("Home", f"{root}index.html"), (m, f"{safe(m)}.html"), (PHASES[p].split(" · ")[0], None)], m, nav, "phase", p),
         tabs(root, m, nav, p, counts), script, reviews=camp is not None)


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
    pdfs = " · ".join(f"<a href='{root}plots/{esc(im['stem'])}_FitDarkCurrentProcess_DCfit{t}_{e}.pdf'>{e}{' masked' if t else ''}</a>"
                      for e in EXTS if e in im["exts"] for t in ("", "_masked"))
    extras = ""
    if hist_pngs:
        extras += f"<h2>Histograms (--hist)</h2>{thumbs(hist_pngs, out, root)}"
    widths = sorted(glob.glob(os.path.join(out, "tracks", f"widths_{im['stem']}_*.png")))
    if im["has_tracks"] or widths:
        extras += (f"<h2>Clusters</h2><div class='btns'><a class='btn' href='{root}tracks/index.html#{esc(im['stem'])}'>"
                   f"Track zoom-ins of this image →</a></div>{thumbs(widths, out, root)}")
    import base64
    viewer = {}
    for e, v in (im["viewer"] or {}).items():               # the picture inside the page: browsers do not let a
        fp = os.path.join(out, v["file"])                    # page opened from disk read the pixels of a file
        if os.path.isfile(fp):
            viewer[e] = dict(v, src="data:image/png;base64," + base64.b64encode(open(fp, "rb").read()).decode())
    data = dict(viewer=viewer, exts=im["exts"], stem=im["stem"])
    phase_url = f"{root}modules/{safe(m)}_phase{p}.html" + (f"#{d['id']}" if d else "")
    body = (f"<h1>{esc(im['label'])}</h1><div class='muted small'>{esc(m)} · {esc(PHASES[p])}"
            + (f" · dataset {esc(d['label'])}" if d else "") + f" · file {esc(im['stem'])}</div>"
            f"<div class='btns'><a class='btn' href='{phase_url}'>← back to its dataset ({esc(PHASES[p].split(' · ')[0])})</a>"
            f"<a class='btn' href='{root}modules/{safe(m)}.html'>{esc(m)} summary</a><a class='btn' href='{root}index.html'>home</a></div>"
            f"<h2>Image</h2>{VIEWER_HTML}"
            f"<h2>Numbers by extension</h2><div class='tw' id='nums'></div>"
            f"<h2>Dark-current fits</h2><div class='row2'><div id='hm'></div><div id='hu'></div></div>"
            f"<h3>Each extension's fits (unmasked | masked)</h3>{thumbs(fits_pngs, out, root, lambda x: x.rsplit('_', 1)[-1][:-4])}"
            f"<div class='small'>PDFs: {pdfs}</div>{extras}" + review_block("Reviews and notes: this image"))
    script = (r"const IM=__DATA__;" + VIEWER_JS + r"""
const EX=["EXT1","EXT2","EXT3","EXT4"].filter(e=>IM.exts[e]);
const R=[["dark current, clusters masked [e-/pix]",x=>x.resolved?f(x.dc_m,4)+" ± "+f(x.dc_m_err,2):"not resolved"],["dark current, unmasked [e-/pix]",x=>x.resolved?f(x.dc,4)+" ± "+f(x.dc_err,2):"–"],
 ["chi2/ndf masked / unmasked",x=>f(x.chi2_m)+" / "+f(x.chi2)],["pixels masked [%]",x=>f(x.masked_pct)],["dark-current rate [e-/pix/day]",x=>f(x.rate)],["noise [e-]",x=>f(x.noise)],["gain [ADU/e-]",x=>f(x.gain,5)],
 ["CTI x / y (first look, per transfer)",x=>f(x.cti_x)+" / "+f(x.cti_y)],["deferred charge x / y",x=>f(x.deferred_x)+" / "+f(x.deferred_y)],["bright pixels used for the CTI",x=>f(x.n_cti)],
 ["hot columns",x=>f(x.hot_columns)],["glow index",x=>f(x.glow)],["events per Mpix",x=>f(x.events)],["events vs the other CCDs",x=>f(x.event_ratio)],
 ["serial-register dark charge (overscan cols) [e-/pix]",x=>f(x.sr_dc)],["dark charge in the rows after the CCD [e-/pix]",x=>f(x.extra_rows_dc)],
 ["pedestal level [ADU]",x=>f(x.pedestal,6)],["baseline row-to-row rms [ADU]",x=>f(x.baseline_rms)],["saturated pixels",x=>f(x.saturated)],["clusters",x=>f(x.clusters,6)],["clustering chain",x=>esc(x.chain||"–")]];
document.getElementById("nums").innerHTML=`<table><tr><th></th>${EX.map(e=>`<th><span class="dot" style="background:${col(e)}"></span>${e}</th>`).join("")}</tr>${R.map(([l,g])=>`<tr><td>${l}</td>${EX.map(e=>`<td>${IM.exts[e].skipped?`<span class=muted>${esc(IM.exts[e].skipped)}</span>`:g(IM.exts[e])}</td>`).join("")}</tr>`).join("")}</table>`;
const HS=EX.filter(e=>IM.exts[e].hist).map(e=>({name:e,c:col(e),h:IM.exts[e].hist}));
document.getElementById("hm").innerHTML=hists(HS,"masked","Clusters masked");document.getElementById("hu").innerHTML=hists(HS,"unmasked","Unmasked (every active pixel)");
viewerInit();""").replace("__DATA__", json.dumps(data, default=str)) + (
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
