"""The campaign pages (campaign/*.html, in the layout of the home / module pages): every CCD of the campaign.

  campaign/index.html          every module × extension: verdict, the tools' letters, noise, gain, dark current;
                               click -> the module page; reviews of the whole campaign
  campaign/attention.html      every fail and warning, per module and extension, with the module and phase pages
  campaign/distributions.html  any number over all CCDs (by module, one point per extension; median; the limits)
  campaign/numbers.html        every number of every CCD: sections, filter, sort, CSV
  campaign/studies.html        the studies that cover several modules (their tables, plots and CSV files): scan /
                               stability, correlated noise, skip variance, illumination, the dark-current series report
  campaign/criteria.html       the limits of the verdicts, the definitions, the runs

remove_old: the pages of earlier CICERO versions in a campaign folder (overview.html, the tools' / studies' index.html,
legacy/) are deleted when the pages are made again.
"""
import glob
import json
import os
import re
import shutil

import site_pages as SP
from site_pages import esc, f, safe, natural, EXTS

CTABS = [("index", "Overview"), ("attention", "Needs attention"), ("distributions", "Distributions"),
         ("numbers", "All numbers"), ("studies", "Studies"), ("criteria", "Criteria")]
OLD = ["dc_fits", "images", "packet", "dc_series", "defects", "sr", "tracks", "scan", "skip_variance",
       "correlated_noise", "illumination", "hist"]          # folders that had an index.html page in earlier versions
MAIN = [("main.noise", "read noise", "e-"), ("main.gain", "gain", "ADU/e-"), ("main.dc", "dark current (latest image)", "e-/pix/day")]


def tabs(current, counts=None):
    counts = counts or {}
    return "<div class='tabs'>" + "".join(
        f"<a class='{'on' if k == current else ''}' href='{k}.html'>{esc(l)}"
        + (f"<span class=n>{counts[k]}</span>" if counts.get(k) else "") + "</a>" for k, l in CTABS) + "</div>"


def bar(label):
    return SP.topbar("../", [("Home", "../index.html"), ("Campaign", "index.html" if label != "Overview" else None)]
                     + ([(label, None)] if label != "Overview" else []))


def write(out, ccd_rows, data, mods, camp):
    """write campaign/*.html; data: campaign_index's page data (fields, criteria, definitions)"""
    d = os.path.join(out, "campaign")
    os.makedirs(d, exist_ok=True)
    rows = sorted(ccd_rows, key=lambda r: (natural(r["module"]), r["ext"]))
    fields = data.get("fields") or {}
    sections = data.get("sections") or []
    metrics = (data.get("criteria") or {}).get("metrics") or {}
    num_keys = [k for k in fields if any(isinstance(r["values"].get(k), (int, float)) and not isinstance(r["values"].get(k), bool)
                                         for r in rows)]
    R = [dict(module=r["module"], ext=r["ext"], ccd=r.get("ccd") or "", acm=r.get("acm"), verdict=r.get("verdict", "na"),
              reasons=[[x[0], x[2]] for x in r.get("reasons") or []],
              tools=[[t.get("short"), t.get("verdict")] for _, t in sorted((r.get("tools") or {}).items())],
              values={k: v for k, v in (r.get("values") or {}).items() if k in fields and not isinstance(v, (list, dict))})
         for r in rows]
    n_att = sum(1 for r in R for x in r["reasons"] if x[0] in ("fail", "warn"))
    counts = {"attention": n_att or None}
    common = "const R=" + json.dumps(R, default=str).replace("</", "<\\/") + ";const MODS=" + json.dumps(mods) + ";"

    def put(key, label, body, script="", reviews=False):
        SP.page(os.path.join(d, f"{key}.html"), f"{label} · campaign · CICERO", body, "../", bar(label), tabs(key, counts),
                script, reviews=reviews)

    # overview: the grid
    put("index", "Overview",
        f"<h1>All CCDs</h1><div class='muted'>{len(mods)} module(s) · {len(R)} CCD(s) · {esc(data.get('sub') or '')}</div>"
        "<p class='muted small'>Each cell: the CCD's worst verdict over the tools (the letters: IM images, PK packets, DC dark-current "
        "series, DF defect maps, SR serial register, in their verdict's colour), its read noise, gain and dark current. Click a "
        "cell for the module page.</p><div id='grid'></div>" + SP.review_block("Reviews and notes: whole campaign"),
        common + GRID_JS + SP.review_script(camp, "campaign", "campaign", "campaign", "whole campaign"), reviews=True)
    # needs attention
    put("attention", "Needs attention",
        "<h1>Needs attention</h1><div class='muted small'>Every fail and warning of every CCD (the limits are on the Criteria tab). "
        "show <select id='lv'><option value='fail,warn'>fails and warnings</option><option value='fail'>fails only</option></select> "
        "module <select id='md'><option value=''>all</option>" + "".join(f"<option>{esc(m)}</option>" for m in mods)
        + "</select></div><div id='att'></div>", common + ATT_JS)
    # distributions
    flab = {k: dict(label=fields[k].get("label", k), unit=fields[k].get("unit", "")) for k in num_keys}
    lim = {}
    for k in num_keys:
        m = metrics.get(k)
        if m:
            lim[k] = dict(warn=m.get("warn"), fail=m.get("fail"), abs=m.get("abs", False))
    put("distributions", "Distributions",
        "<h1>Distributions over all CCDs</h1><div class='muted small'>One point per extension, grouped by module; the dashed line "
        "is the median.</div><div id='dmain' class='row2'></div><h2>Any number</h2><div class='btns'><select id='fsel'>"
        + "".join(f"<option value='{esc(k)}'>{esc(flab[k]['label'])}</option>" for k in num_keys) + "</select></div>"
        "<div id='dsel'></div>",
        common + "const FL=" + json.dumps(flab) + ",LIM=" + json.dumps(lim) + ",MAIN=" + json.dumps([k for k, *_ in MAIN if k in flab]) + ";" + DIST_JS)
    # all numbers
    secs = [[n, [k for k in ks if k in fields]] for n, ks in sections]
    put("numbers", "All numbers",
        "<h1>All numbers</h1><div class='btns'><select id='sec'>" + "".join(f"<option value='{i}'>{esc(n)}</option>" for i, (n, _) in enumerate(secs))
        + "<option value='all'>every section</option></select><input id='q' placeholder='filter (module, CCD, verdict, value)' size='34'>"
        "<button class='btn' id='csv'>download CSV</button></div><div class='tw' id='tbl'></div>",
        common + "const F=" + json.dumps({k: dict(label=v.get("label", k), unit=v.get("unit", "")) for k, v in fields.items()})
        + ",SECS=" + json.dumps(secs) + ";" + NUM_JS)
    # studies
    an = SP.analyses_html(out, "../", None, camp, "any", [])
    put("studies", "Studies", "<h1>Studies over several modules</h1>" + studies_html(out)
        + (f"<h2>Additional analyses (--analysis)</h2>{an}" if an else ""), "")
    # criteria
    put("criteria", "Criteria", criteria_html(data, metrics, fields), "")
    return len(CTABS)


STUDIES = [("scan", "Scan / stability (--scan): numbers against header values or time", "scan.csv"),
           ("correlated_noise", "Correlated noise between channels and modules (--correlated-noise)", "pairs.csv"),
           ("array_noise", "Correlated noise and crosstalk over the array (--array-noise)", "avg_pairs.csv"),
           ("skip_variance", "Skip variance against NDCMPRE (--skip-variance)", "skip_variance.csv"),
           ("illumination", "Illumination (--illumination)", None)]


def studies_html(out):
    h = ""
    for k, t, csv in STUDIES:
        sj = os.path.join(out, k, "study.json")
        pngs = sorted(glob.glob(os.path.join(out, k, "*.png")))
        if not os.path.isfile(sj):              # made by an earlier version: its plots
            if pngs:
                h += (f"<h2>{esc(t)}</h2>" + (f"<div class='small'><a href='../{k}/{csv}'>{esc(csv)}</a></div>"
                                              if csv and os.path.isfile(os.path.join(out, k, csv)) else "")
                      + f"<details><summary>Plots ({len(pngs)})</summary>{SP.thumbs(pngs, out, '../')}</details>")
            continue
        st = json.load(open(sj))
        fix = lambda x: re.sub(r"""((?:src|href)=['"])(?![a-z]+:|/|#|\.\./)""", rf"\g<1>../{k}/", x)   # paths: from campaign/
        body = "".join(f"<div class='small muted'>{esc(x)}</div>" for x in st.get("intro") or [])
        if csv and os.path.isfile(os.path.join(out, k, csv)):
            body += f"<div class='small'><a href='../{k}/{csv}'>{esc(csv)}</a></div>"
        body += "".join(f"<details><summary>{esc(a)}</summary><div class='tw study'>{fix(b)}</div></details>"
                        for a, b in st.get("sections") or [])
        h += f"<h2>{esc(t)}</h2>{body}"
    pdf = os.path.join(out, "dc_series", "dc_report.pdf")
    if os.path.isfile(pdf):
        h += "<h2>Dark-current series (--dc-series)</h2><div class='small'><a href='../dc_series/dc_report.pdf'>report (PDF)</a>" \
             + (" · <a href='../dc_series/dc_series.csv'>dc_series.csv</a>" if os.path.isfile(os.path.join(out, "dc_series", "dc_series.csv")) else "") \
             + " · each module's series is on its Dark current tab</div>"
    return (h + "<style>.study img{max-width:100%;border:1px solid var(--line);border-radius:6px;margin:6px 0}"
            ".study .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px}"
            ".study .warn{color:var(--warn,#b26b00);font-weight:600}.study .fail{color:var(--fail,#b3261e);font-weight:600}</style>"
            if h else "<div class='muted'>No study over several modules yet (--scan, --correlated-noise, --array-noise, --skip-variance, --illumination).</div>")


def criteria_html(data, metrics, fields):
    c = data.get("criteria") or {}
    h = (f"<h1>Criteria and definitions</h1><div class='muted'>{esc(c.get('name') or '')} · version {esc(c.get('version') or '–')}</div>"
         + (f"<p class='small'>{esc(c.get('note'))}</p>" if c.get("note") else ""))
    if metrics:
        h += ("<h2>Limits of the verdicts</h2><div class='tw'><table><tr><th>number</th><th>warn above</th><th>fail above</th><th>unit</th></tr>"
              + "".join(f"<tr><td>{esc(m.get('label', k))}{' (|value|)' if m.get('abs') else ''}</td><td>{f(m.get('warn'))}</td>"
                        f"<td>{f(m.get('fail'))}</td><td>{esc(m.get('unit') or (fields.get(k) or {}).get('unit', ''))}</td></tr>"
                        for k, m in sorted(metrics.items(), key=lambda t: str(t[1].get('label', t[0])))) + "</table></div>")
    defs = data.get("definitions") or []
    terms = [d for d in defs if not str(d[0]).startswith("run ")]
    runs = [d for d in defs if str(d[0]).startswith("run ")]
    if terms:
        h += "<h2>Definitions</h2>" + "".join(f"<p class='small'><b>{esc(a)}</b>: {esc(b)}</p>" for a, b in terms)
    if runs:
        h += (f"<details><summary>Runs of this campaign ({len(runs)})</summary><div class='small'>"
              + "".join(f"<p><b>{esc(a)}</b>: <code>{esc(b)}</code></p>" for a, b in runs) + "</div></details>")
    return h


# ---- pages of earlier versions --------------------------------------------------------------------------------------
def remove_old(out):
    """delete the pages earlier CICERO versions made (overview.html, the tools' / studies' index.html, legacy/);
    returns how many were removed"""
    n = 0
    for p in [os.path.join(out, "overview.html")] + [os.path.join(out, k, "index.html") for k in OLD]:
        if os.path.isfile(p):
            os.remove(p)
            n += 1
    if os.path.isdir(os.path.join(out, "legacy")):
        shutil.rmtree(os.path.join(out, "legacy"))
        n += 1
    return n


GRID_JS = r"""
const by={};R.forEach(r=>by[r.module+" "+r.ext]=r);const exs=["EXT1","EXT2","EXT3","EXT4"];
let h=`<div class="tw"><table class="cg"><tr><th>module</th>${exs.map(e=>`<th>${e}</th>`).join("")}</tr>`;
for(const m of MODS){h+=`<tr><td><a href="../modules/${encodeURIComponent(m)}.html"><b>${esc(m)}</b></a></td>`;
 for(const e of exs){const r=by[m+" "+e];if(!r){h+="<td class='muted'>–</td>";continue;}const v=r.values;
  h+=`<td><a class="cc v-${r.verdict}" href="../modules/${encodeURIComponent(m)}.html#${e}" title="${esc((r.reasons[0]||["",""])[1])}">
  <div class="eh"><span class="chip c-${r.verdict}">${r.verdict}</span><span class="small muted">${esc(r.ccd)}</span></div>
  <div>${r.tools.map(([s,t])=>`<span class="chip c-${t}" style="font-size:10px">${esc(s)}</span>`).join(" ")}</div>
  <div class="small">noise <b>${f(v["main.noise"])}</b> e- · gain ${f(v["main.gain"],4)}</div><div class="small">DC <b>${f(v["main.dc"])}</b> e-/pix/day</div></a></td>`;}
 h+="</tr>";}
document.getElementById("grid").innerHTML=h+`</table></div><style>.cg{width:100%;table-layout:fixed}.cg td{text-align:left;vertical-align:top;padding:4px}.cc{display:block;padding:6px 8px;border-radius:6px;background:var(--bg);color:var(--fg)}.cc:hover{text-decoration:none;outline:1px solid var(--accent)}.eh{display:flex;justify-content:space-between}</style>`;
"""

ATT_JS = r"""
const TOP=[[/crosstalk|baseline|noise/i,"noise","Noise"],[/dark current|dark-current|readout charge|glow/i,"dc","Dark current"],[/gain|cluster|event/i,"clusters","Clusters & gain"],[/column|pixel|defect|cti|serial/i,"defects","Defects"]];
const tab=(m,t)=>{const x=TOP.find(([re])=>re.test(t));return x?` <a class="small" href="../modules/${encodeURIComponent(m)}_${x[1]}.html">${x[2]} →</a>`:"";};
function draw(){const lv=document.getElementById("lv").value.split(","),md=document.getElementById("md").value;let h="",n=0;
 for(const m of MODS){if(md&&m!==md)continue;const rs=R.filter(r=>r.module===m);let hm="";
  for(const r of rs){const xs=r.reasons.filter(x=>lv.includes(x[0]));if(!xs.length)continue;n+=xs.length;
   hm+=`<div class="card v-${r.verdict}"><h3><span class="dot" style="background:${col(r.ext)}"></span>${r.ext} ${esc(r.ccd)} <span class="chip c-${r.verdict}">${r.verdict}</span> <a class="small" href="../modules/${encodeURIComponent(m)}.html#${r.ext}">module page →</a></h3>
    <ul class="small">${xs.map(x=>`<li><span class="chip c-${x[0]}">${x[0]}</span> ${esc(x[1])}${tab(m,x[1])}</li>`).join("")}</ul></div>`;}
  if(hm)h+=`<h2><a href="../modules/${encodeURIComponent(m)}.html">${esc(m)}</a></h2><div class="grid">${hm}</div>`;}
 document.getElementById("att").innerHTML=h||"<p class='muted'>Nothing to show.</p>";}
document.getElementById("lv").onchange=draw;document.getElementById("md").onchange=draw;draw();
"""

DIST_JS = r"""
function chart(k){const L=LIM[k],vals=[];const groups=MODS.map(m=>({name:m,pts:R.filter(r=>r.module===m).map(r=>{let y=r.values[k];if(typeof y!=="number")y=null;else if(L&&L.abs)y=Math.abs(y);if(y!=null)vals.push(y);return {y,c:col(r.ext),lab:`${m} ${r.ext}`,short:r.ext.replace("EXT","")};})}));
 const s=[...vals].sort((a,b)=>a-b),med=s.length?s[Math.floor(s.length/2)]:null;
 return `<div>${dots(groups,FL[k].label+(L&&L.abs?" (|value|)":""),FL[k].unit,med).replace(/<text x="[^"]*" y="[^"]*" font-size="10" fill="var\(--muted\)">filled:[^<]*<\/text>/,"")}<div class="small muted">${L?`limits: warn above ${f(L.warn)}, fail above ${f(L.fail)} ${esc(FL[k].unit)}`:"no limit"}</div></div>`;}
document.getElementById("dmain").innerHTML=MAIN.map(chart).join("");
const fs=document.getElementById("fsel");fs.onchange=()=>{document.getElementById("dsel").innerHTML=chart(fs.value);};fs.onchange();
"""

NUM_JS = r"""
let sk=null,sd=1;
function cols(){const v=document.getElementById("sec").value;return v==="all"?[...new Set(SECS.flatMap(s=>s[1]))]:SECS[+v][1];}
function rows(){const q=document.getElementById("q").value.toLowerCase();let rs=R.filter(r=>!q||[r.module,r.ext,r.ccd,r.verdict,JSON.stringify(r.values)].join(" ").toLowerCase().includes(q));
 if(sk)rs=[...rs].sort((a,b)=>{const x=sk==="_"?a.module+a.ext:a.values[sk],y=sk==="_"?b.module+b.ext:b.values[sk];return (x==null)-(y==null)||(x<y?-sd:x>y?sd:0);});return rs;}
function draw(){const C=cols(),rs=rows();
 document.getElementById("tbl").innerHTML=`<table class="nt"><tr><th data-k="_">CCD</th><th>verdict</th>${C.map(k=>`<th data-k="${k}" title="${esc(F[k].label)}">${esc(F[k].label)}${F[k].unit?` [${esc(F[k].unit)}]`:""}${sk===k?(sd>0?" ▲":" ▼"):""}</th>`).join("")}</tr>`
  +rs.map(r=>`<tr><td><a href="../modules/${encodeURIComponent(r.module)}.html#${r.ext}">${esc(r.module)} ${r.ext}</a> <span class="muted small">${esc(r.ccd)}</span></td><td><span class="chip c-${r.verdict}">${r.verdict}</span></td>${C.map(k=>`<td>${typeof r.values[k]==="number"?f(r.values[k],4):esc(r.values[k]??"–")}</td>`).join("")}</tr>`).join("")+"</table><style>.nt th{cursor:pointer;white-space:normal;min-width:70px}</style>";
 document.querySelectorAll(".nt th[data-k]").forEach(th=>th.onclick=()=>{const k=th.dataset.k;sd=sk===k?-sd:1;sk=k;draw();});}
document.getElementById("sec").onchange=draw;document.getElementById("q").oninput=draw;
document.getElementById("csv").onclick=()=>{const C=cols(),q=v=>`"${String(v??"").replace(/"/g,'""')}"`;
 const t=[["module","ext","ccd","verdict",...C.map(k=>F[k].label+(F[k].unit?` [${F[k].unit}]`:""))].map(q).join(",")].concat(rows().map(r=>[r.module,r.ext,r.ccd,r.verdict,...C.map(k=>r.values[k])].map(q).join(","))).join("\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));a.download="campaign_numbers.csv";a.click();};
draw();
"""
