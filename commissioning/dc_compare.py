"""The DC-fits page (dc_fits/index.html): the dark current of every extension next to the others.

Four views (one colour per extension everywhere):
  Image   one image (one module): the dark current of each extension, masked and unmasked fits with their errors,
          against the module median; the pixel-charge histograms of all extensions overlaid (fraction of pixels, the
          fitted models dashed), so the 1 e- peaks compare directly; a table with each extension's numbers and its
          difference from the median (outliers marked).
  Array   one image setting (size, binning, skips): the latest image of every module, each module's extensions
          side by side, against the median of all.
  Trend   one module: each extension's dark current over its images in time.
  (CCDs whose electron peaks are not resolved, e.g. 1-skip images, or whose dark-current fit sits at its limit, have
  no measured dark current: they are left out of the charts and say so in the tables.)
  Compare chosen images (one module or all; any binning, size, skips, exposure): each image's extensions side by side,
          one extension's histograms of those images overlaid, and a table. Units: per binned pixel (as fitted), per
          unbinned pixel (/ NPBIN NSBIN: a binned pixel adds up that many pixels), or the rate per unbinned pixel per
          day (also / (exposure + readout / 2), the mean time a pixel's charge spends on the CCD). Plain divisions, no
          model: charge that does not grow with the binning or the time (serial register, readout) stays in them.
Data: the campaign records (process_image summaries: dc_e, masked_fit, dc_hist).
"""
import datetime
import json
import os

OUTLIER_PCT = 20.0          # an extension this far (%) from its module median is marked


def entries(configs, mods_of, core_of):
    """[dict(stem, module, acm, time, setting, exts={EXTn: numbers + hist})] from the run records; core_of(stem): the
    campaign record of an image (header 'meta', 'acm')"""
    out = []
    for r in configs.values():
        s = r["summary"]
        core = core_of(r["stem"]) or {}
        m = core.get("meta") or {}
        acm = core.get("acm") or m.get("ACMID") or 0
        exts = {}
        for e, c in sorted(s["ccds"].items()):
            if "dc_e" not in c:
                continue
            mf = c.get("masked_fit") or {}
            err = ((c.get("fits") or {}).get("final") or {}).get("lam", (None, None))[1]
            exts[e] = dict(dc=c["dc_e"], dc_err=err / c["gain"] if err is not None else None, chi2=c.get("chi2ndf"),
                           dc_m=mf.get("dc_e"), dc_m_err=mf.get("dc_err_e"), chi2_m=mf.get("chi2ndf"),
                           masked_pct=100 * mf["masked_frac"] if mf.get("masked_frac") is not None else None,
                           noise=c.get("noise_e"), gain=c.get("gain"), mask=mf.get("mask") or mf.get("error"),
                           resolved=bool(c.get("resolved")) and not any(str(x).startswith("lam") for x in c.get("fit_at_limit") or []),
                           hist=c.get("dc_hist") if "error" not in (c.get("dc_hist") or {}) else None)
        if not exts:
            continue
        setting = (f"{m.get('NROW', '?')}x{m.get('NCOL', '?')}, bin {m.get('NPBIN', 1)}x{m.get('NSBIN', 1)}, "
                   f"{m.get('NDCM', m.get('NSKIPS', '?'))} skips")
        try:
            ro = (datetime.datetime.fromisoformat(str(m["DATEEND"])) - datetime.datetime.fromisoformat(str(m["DATEINI"]))).total_seconds()
        except (KeyError, TypeError, ValueError):
            ro = None
        out.append(dict(stem=r["stem"], module=mods_of(int(acm) if str(acm).isdigit() else acm), acm=acm,
                        time=str(m.get("DATEINI") or ""), setting=setting, exts=exts,
                        npbin=int(m.get("NPBIN", 1) or 1), nsbin=int(m.get("NSBIN", 1) or 1), nrow=m.get("NROW"),
                        ncol=m.get("NCOL"), ndcm=m.get("NDCM", m.get("NSKIPS")),
                        exposure=float(m.get("EXPOSURE", 0) or 0), readout=ro))
    return sorted(out, key=lambda x: (x["time"], x["stem"]))


def write(out_dir, items):
    os.makedirs(out_dir, exist_ok=True)
    for it in items:
        it["png"] = {e: f"{it['stem']}_{e}.png" for e in it["exts"] if os.path.isfile(os.path.join(out_dir, f"{it['stem']}_{e}.png"))}
    with open(os.path.join(out_dir, "index.html"), "w") as fh:
        fh.write(PAGE.replace("__DATA__", json.dumps(items, default=str)).replace("__OUT__", str(OUTLIER_PCT)))
    return len(items)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Dark current by extension</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fff;--fg:#1d2330;--muted:#5d6676;--line:#d7dce3;--grid:#eceff3;--accent:#2a6fb0;--bad:#b3261e;--panel:#f7f8fa}
@media (prefers-color-scheme:dark){:root{--bg:#15181e;--fg:#e4e7ec;--muted:#9aa3b1;--line:#343a44;--grid:#262b33;--accent:#6aa6e0;--bad:#ef6b62;--panel:#1c2027}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;max-width:1300px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:18px 0 6px}.muted{color:var(--muted)}a{color:var(--accent)}
.bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:10px 0}
select,button{font:inherit}.seg button{border:1px solid var(--line);background:var(--bg);color:var(--fg);padding:3px 10px;cursor:pointer}
.seg button.on{background:var(--accent);color:#fff;border-color:var(--accent)}.seg button:first-child{border-radius:6px 0 0 6px}.seg button:last-child{border-radius:0 6px 6px 0}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:900px){.row{grid-template-columns:1fr}}
svg{width:100%;border:1px solid var(--line);border-radius:8px;background:var(--bg)}
table{border-collapse:collapse;font-size:13px;margin:6px 0}td,th{border:1px solid var(--line);padding:3px 8px;text-align:right}
td:first-child,th:first-child{text-align:left}.bad{color:var(--bad);font-weight:600}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.thumbs img{max-width:24%;border:1px solid var(--line);border-radius:6px;margin:2px}
</style></head><body>
<div class="muted"><a href="../index.html">&larr; overview</a></div>
<h1>Dark current by extension</h1>
<div class="muted">The dark current of each extension next to the others: masked fit (clusters of &ge; 3 e- and a 1-pixel
halo left out; filled markers) and unmasked fit (every active pixel; open markers). An extension more than __OUT__ % from
its module's median is marked red. Same colour for an extension in every chart.</div>
<div class="bar"><span class="seg" id="view"><button data-v="image" class="on">Image</button><button data-v="array">Array</button><button data-v="trend">Trend</button><button data-v="compare">Compare images</button></span>
<span id="pick"></span><span class="seg" id="fit"><button data-f="m" class="on">masked</button><button data-f="u">unmasked</button></span>
<label><input type="checkbox" id="logy" checked> log scale (histograms)</label></div>
<div id="body"></div>
<script>
const D=__DATA__, OUT=__OUT__;
const COL={EXT1:"#0072B2",EXT2:"#E69F00",EXT3:"#009E73",EXT4:"#CC79A7"}, col=e=>COL[e]||"#888";
let view="image", fit="m", cur=null, chosen=null;
const ICOL=["#4e79a7","#f28e2b","#59a14f","#e15759","#76b7b2","#edc948","#b07aa1","#ff9da7","#9c755f","#bab0ac"];
function unitOf(d,v){const u=$("#unit")?.value||"bin";if(v==null)return null;if(u==="bin")return v;const pix=v/((d.npbin||1)*(d.nsbin||1));
 if(u==="pix")return pix;const t=(d.exposure||0)+(d.readout||0)/2;return t>0?pix*86400/t:null;}
function unitLabel(){const u=$("#unit")?.value||"bin";return u==="bin"?"dark current [e-/binned pix]":u==="pix"?"dark current [e-/unbinned pix]":"dark current [e-/pix/day]";}
function short(d){return `${d.npbin}x${d.nsbin} · ${d.nrow}x${d.ncol} · ${d.ndcm} sk`;}
const $=s=>document.querySelector(s), esc=x=>String(x).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const f=(v,n=4)=>v==null||isNaN(v)?"-":(Math.abs(v)>=1e-3||v===0?(+v).toPrecision(n):(+v).toExponential(2));
const med=a=>{a=a.filter(v=>v!=null&&isFinite(v)).sort((x,y)=>x-y);return a.length?(a.length%2?a[(a.length-1)/2]:(a[a.length/2-1]+a[a.length/2])/2):null;};
function nice(mx){if(!(mx>0))return {top:1,ticks:[0,0.25,0.5,0.75,1]};const raw=mx/4,p=Math.pow(10,Math.floor(Math.log10(raw)));
 const st=[1,2,2.5,5,10].map(k=>k*p).find(v=>v>=raw);const top=Math.ceil(mx/st)*st;const t=[];for(let v=0;v<=top+st/2;v+=st)t.push(+v.toPrecision(6));return {top,ticks:t};}
const ok_=x=>x.resolved!==false;
const dc=(x)=>!ok_(x)?null:fit==="m"?(x.dc_m??x.dc):x.dc, dce=(x)=>fit==="m"?(x.dc_m!=null?x.dc_m_err:x.dc_err):x.dc_err;
function seg(id,attr,cb){document.querySelectorAll(`#${id} button`).forEach(b=>b.onclick=()=>{document.querySelectorAll(`#${id} button`).forEach(x=>x.classList.remove("on"));b.classList.add("on");cb(b.dataset[attr]);});}
seg("view","v",v=>{view=v;picker();draw();});seg("fit","f",v=>{fit=v;draw();});$("#logy").onchange=draw;
function picker(){const p=$("#pick");
 if(view==="image"){p.innerHTML=`image <select id="sel">${D.map((d,i)=>`<option value="${i}">${esc(d.module)} · ${esc(d.time.slice(0,16)||d.stem)} · ${esc(d.setting)}</option>`).join("")}</select>`;$("#sel").value=String(cur??D.length-1);}
 else if(view==="array"){const st=[...new Set(D.map(d=>d.setting))];p.innerHTML=`setting <select id="sel">${st.map(s=>`<option>${esc(s)}</option>`).join("")}</select>`;}
 else if(view==="trend"){const ms=[...new Set(D.map(d=>d.module))];p.innerHTML=`module <select id="sel">${ms.map(s=>`<option>${esc(s)}</option>`).join("")}</select>`;}
 else{const ms=[...new Set(D.map(d=>d.module))];p.innerHTML=`module <select id="sel"><option value="*">all modules</option>${ms.map(s=>`<option>${esc(s)}</option>`).join("")}</select>
  units <select id="unit"><option value="bin">per binned pixel (as fitted)</option><option value="pix">per unbinned pixel (/ NPBIN x NSBIN)</option><option value="rate">rate per unbinned pixel per day</option></select>
  histograms of <select id="hx">${["EXT1","EXT2","EXT3","EXT4"].map(e=>`<option>${e}</option>`).join("")}</select>`;
  $("#unit").onchange=draw;$("#hx").onchange=draw;chosen=null;}
 $("#sel").onchange=()=>{if(view==="image")cur=+$("#sel").value;if(view==="compare")chosen=null;draw();};}
// ---- a dot chart: groups of points (x labels), y = dark current with error bars, a median line
function dots(groups,title,medv,ylab){const n0=groups.reduce((a,g)=>a+g.pts.length+1,0),W=Math.max(640,46*n0+90),H=345,L=70,R=14,T=34,B=72;const vals=groups.flatMap(g=>g.pts.flatMap(p=>[p.y+(p.e||0),p.y2!=null?p.y2+(p.e2||0):null])).filter(v=>v!=null&&isFinite(v));
 const nk=nice(Math.max(...vals,medv||0)*1.12),ymax=nk.top,Y=v=>H-B-(v/ymax)*(H-T-B),n=groups.reduce((a,g)=>a+g.pts.length,0)||1,step=(W-L-R)/(n+groups.length);
 let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}"><text x="${L}" y="20" font-size="13" font-weight="600" fill="var(--fg)">${esc(title)}</text>`;
 for(const v of nk.ticks){s+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${L-6}" y="${Y(v)+4}" font-size="11" text-anchor="end" fill="var(--muted)">${v}</text>`;}
 s+=`<text transform="translate(14 ${(T+H-B)/2}) rotate(-90)" font-size="11" text-anchor="middle" fill="var(--muted)">${esc(ylab||"dark current [e-/pix]")}</text>`;
 if(medv!=null)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(medv)}" y2="${Y(medv)}" stroke="var(--muted)" stroke-dasharray="5 4"/><text x="${W-R}" y="20" font-size="11" text-anchor="end" fill="var(--muted)">- - - median ${f(medv,3)}</text>`;
 let x=L+step;for(const g of groups){const x0=x;for(const p of g.pts){
  if(p.y2!=null){s+=`<line x1="${x}" x2="${x}" y1="${Y(p.y2-(p.e2||0))}" y2="${Y(p.y2+(p.e2||0))}" stroke="${p.c}" stroke-width="1"/><circle cx="${x}" cy="${Y(p.y2)}" r="5" fill="var(--bg)" stroke="${p.c}" stroke-width="1.5"><title>${esc(p.lab)} ${fit==="m"?"unmasked":"masked"}: ${f(p.y2)} ± ${f(p.e2,2)}</title></circle>`;}
  s+=`<line x1="${x}" x2="${x}" y1="${Y(p.y-(p.e||0))}" y2="${Y(p.y+(p.e||0))}" stroke="${p.c}" stroke-width="2"/><circle cx="${x}" cy="${Y(p.y)}" r="6" fill="${p.c}" stroke="${p.bad?"var(--bad)":"var(--bg)"}" stroke-width="${p.bad?3:1.5}"><title>${esc(p.lab)}: ${f(p.y)} ± ${f(p.e,2)} e-/pix</title></circle>`;
  s+=`<text x="${x}" y="${Y(p.y)-12}" font-size="10" text-anchor="middle" fill="${p.bad?"var(--bad)":"var(--fg)"}">${f(p.y,3)}</text><text x="${x}" y="${H-B+16}" font-size="11" text-anchor="middle" fill="var(--fg)">${esc(p.short)}</text>`;x+=step;}
  if(g.name)s+=`<text x="${(x0+x-step)/2}" y="${H-B+32}" font-size="11" text-anchor="middle" fill="var(--fg)">${esc(g.name)}</text>`;
  if(g.sub)s+=`<text x="${(x0+x-step)/2}" y="${H-B+46}" font-size="10" text-anchor="middle" fill="var(--muted)">${esc(g.sub)}</text>`;x+=step;}
 s=s.replace("<svg ",`<svg style="max-width:${W}px" `);
 return s+`<text x="${L}" y="${H-6}" font-size="10" fill="var(--muted)">filled: ${fit==="m"?"masked":"unmasked"} fit · open: ${fit==="m"?"unmasked":"masked"} fit · bars: fit errors</text></svg>`;}
// ---- the histograms of all extensions overlaid (fraction of the fit's pixels per bin), models dashed
function hists(d){const W=640,H=330,L=60,R=14,T=34,B=44,tag=fit==="m"?"masked":"unmasked",logy=$("#logy").checked;
 const ser=Object.entries(d.exts).filter(([e,x])=>x.hist&&x.hist["counts_"+tag]);if(!ser.length)return `<svg viewBox="0 0 ${W} 60"><text x="10" y="35" fill="var(--muted)">no histograms for this image (made from 2026-11-30 on)</text></svg>`;
 const h0=ser[0][1].hist,xmax=h0.x0+h0.bin*h0["counts_"+tag].length;let ymax=0,ymin=1;
 const S=ser.map(([e,x])=>{const n=x.hist["n_"+tag]||1,y=x.hist["counts_"+tag].map(v=>v/n),m=(x.hist["model_"+tag]||[]).map(v=>v/n);y.forEach(v=>{if(v>ymax)ymax=v;if(v>0&&v<ymin)ymin=v;});return {e,y,m,b:x.hist.bin,x0:x.hist.x0};});
 ymin=Math.max(ymin,1e-7);const X=v=>L+(v-h0.x0)/(xmax-h0.x0)*(W-L-R),Y=v=>logy?(v>0?H-B-(Math.log10(v)-Math.log10(ymin))/(Math.log10(ymax*2)-Math.log10(ymin))*(H-T-B):H-B):H-B-v/(ymax*1.05)*(H-T-B);
 let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="pixel-charge histograms"><text x="${L}" y="20" font-size="13" font-weight="600" fill="var(--fg)">Pixel charge, all extensions (${tag} fit)</text>`;
 for(let k=Math.ceil(h0.x0);k<=xmax;k++)s+=`<line x1="${X(k)}" x2="${X(k)}" y1="${T}" y2="${H-B}" stroke="var(--grid)"/><text x="${X(k)}" y="${H-B+15}" font-size="11" text-anchor="middle" fill="var(--muted)">${k}</text>`;
 if(logy){for(let k=Math.ceil(Math.log10(ymin));k<=Math.floor(Math.log10(ymax*2));k++)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(10**k)}" y2="${Y(10**k)}" stroke="var(--grid)"/><text x="${L-6}" y="${Y(10**k)+4}" font-size="10" text-anchor="end" fill="var(--muted)">1e${k}</text>`;}
 else{for(const v of nice(ymax*1.05).ticks)s+=`<text x="${L-6}" y="${Y(v)+4}" font-size="10" text-anchor="end" fill="var(--muted)">${v}</text>`;}
 s+=`<text x="${(L+W-R)/2}" y="${H-8}" font-size="11" text-anchor="middle" fill="var(--muted)">pixel charge [e-]</text><text transform="translate(12 ${(T+H-B)/2}) rotate(-90)" font-size="11" text-anchor="middle" fill="var(--muted)">fraction of pixels per bin</text>`;
 for(const q of S){let p="";q.y.forEach((v,i)=>{const xa=X(q.x0+i*q.b),xb=X(q.x0+(i+1)*q.b),yy=Y(v);p+=(i?"L":"M")+xa+" "+yy+"L"+xb+" "+yy;});
  s+=`<path d="${p}" fill="none" stroke="${col(q.e)}" stroke-width="1.3"><title>${q.e}</title></path>`;
  if(q.m.length){let pm="";q.m.forEach((v,i)=>{pm+=(i?"L":"M")+X(q.x0+(i+0.5)*q.b)+" "+Y(Math.max(v,ymin))});s+=`<path d="${pm}" fill="none" stroke="${col(q.e)}" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>`;}}
 let lx=W-R-70;S.forEach((q,i)=>{s+=`<rect x="${lx}" y="${T+4+i*16}" width="10" height="10" fill="${col(q.e)}"/><text x="${lx+14}" y="${T+13+i*16}" font-size="11" fill="var(--fg)">${q.e}</text>`;});
 return s+"</svg>";}
function table(d){const ex=Object.entries(d.exts),mm=med(ex.map(([e,x])=>dc(x)));
 let h=`<table><tr><th>extension</th><th>DC masked [e-/pix]</th><th>DC unmasked [e-/pix]</th><th>events' share</th><th>pixels masked</th><th>vs module median</th><th>noise [e-]</th><th>gain [ADU/e-]</th><th>chi2/ndf masked / unmasked</th></tr>`;
 for(const [e,x] of ex){if(!ok_(x)){h+=`<tr><td><span class="sw" style="background:${col(e)}"></span>${e}</td><td colspan="8" class="muted">peaks not resolved (or the fit at its limit): no measured dark current</td></tr>`;continue;}
  const v=dc(x),dev=mm?100*(v-mm)/mm:null,bad=dev!=null&&Math.abs(dev)>OUT;
  h+=`<tr><td><span class="sw" style="background:${col(e)}"></span>${e}</td><td>${f(x.dc_m)} ± ${f(x.dc_m_err,2)}</td><td>${f(x.dc)} ± ${f(x.dc_err,2)}</td><td>${x.dc_m!=null&&x.dc?f(100*(x.dc-x.dc_m)/x.dc,3)+" %":"-"}</td><td>${x.masked_pct!=null?f(x.masked_pct,3)+" %":"-"}</td><td class="${bad?"bad":""}">${dev!=null?(dev>0?"+":"")+f(dev,3)+" %":"-"}</td><td>${f(x.noise,3)}</td><td>${f(x.gain,4)}</td><td>${f(x.chi2_m,3)} / ${f(x.chi2,3)}</td></tr>`;}
 return h+`</table><div class="muted">events' share: (unmasked - masked) / unmasked, the part of the unmasked dark current that came from events. vs module median: the ${fit==="m"?"masked":"unmasked"} fit.</div>`;}
function draw(){const b=$("#body"),v=$("#sel")?.value;
 if(view==="image"){const d=D[+v];cur=+v;const ex=Object.entries(d.exts),mm=med(ex.map(([e,x])=>dc(x)));
  const pts=ex.filter(([e,x])=>ok_(x)).map(([e,x])=>{const y=dc(x),o=fit==="m"?x.dc:x.dc_m,oe=fit==="m"?x.dc_err:x.dc_m_err;return {y,e:dce(x),y2:o,e2:oe,c:col(e),lab:e,short:e,bad:mm&&Math.abs(100*(y-mm)/mm)>OUT};});
  b.innerHTML=`<h2>${esc(d.module)} · ${esc(d.stem)}</h2><div class="muted">${esc(d.setting)} · ${esc(d.time)}</div><div class="row">${dots([{name:"",pts}],"Dark current per extension",mm)}${hists(d)}</div>${table(d)}
   <h2>The fits of each extension</h2><div class="thumbs">${Object.entries(d.png).map(([e,p])=>`<a href="${p}"><img src="${p}" loading="lazy"></a>`).join("")}</div>
   <div class="muted">${Object.keys(d.exts).map(e=>`<a href="../plots/${d.stem}_FitDarkCurrentProcess_DCfit_${e}.pdf">${e} PDF</a> · <a href="../plots/${d.stem}_FitDarkCurrentProcess_DCfit_masked_${e}.pdf">masked</a>`).join(" &nbsp; ")}</div>`;}
 else if(view==="array"){const sel=D.filter(d=>d.setting===v),last={};sel.forEach(d=>{last[d.module]=d;});const mods=Object.values(last);
  const all=med(mods.flatMap(d=>Object.values(d.exts).map(dc)));
  const groups=mods.map(d=>({name:d.module,pts:Object.entries(d.exts).filter(([e,x])=>ok_(x)).map(([e,x])=>({y:dc(x),e:dce(x),c:col(e),lab:`${d.module} ${e}`,short:e.replace("EXT",""),bad:all&&Math.abs(100*(dc(x)-all)/all)>OUT}))}));
  b.innerHTML=`<h2>Every module, setting ${esc(v)}</h2><div class="muted">The latest image of each module with this setting; the line is the median of every extension shown.</div>${dots(groups,"Dark current per module and extension",all)}
   <table><tr><th>module</th>${["EXT1","EXT2","EXT3","EXT4"].map(e=>`<th><span class="sw" style="background:${col(e)}"></span>${e}</th>`).join("")}<th>image</th></tr>${mods.map(d=>`<tr><td>${esc(d.module)}</td>${["EXT1","EXT2","EXT3","EXT4"].map(e=>{const x=d.exts[e];if(!x)return "<td>-</td>";const y=dc(x),bad=all&&Math.abs(100*(y-all)/all)>OUT;return `<td class="${bad?"bad":""}">${f(y,3)}</td>`;}).join("")}<td>${esc(d.stem)}</td></tr>`).join("")}</table>`;}
 else if(view==="compare"){const pool=D.filter(d=>v==="*"||d.module===v);if(chosen===null)chosen=new Set(pool.filter(d=>Object.values(d.exts).some(ok_)).map(d=>d.stem));
  const sel=pool.filter(d=>chosen.has(d.stem)),hx=$("#hx").value;
  const list=`<div class="bar" style="display:block">${pool.map(d=>`<label style="display:inline-block;margin:2px 12px 2px 0"><input type="checkbox" data-s="${esc(d.stem)}" ${chosen.has(d.stem)?"checked":""}> ${esc(d.module)} · ${esc(short(d))} · exp ${f(d.exposure,3)} s · ${esc(d.time.slice(5,16))}${Object.values(d.exts).some(ok_)?"":" <span class='muted'>(peaks not resolved)</span>"}</label>`).join("")}</div>`;
  const all=med(sel.flatMap(d=>Object.values(d.exts).map(x=>unitOf(d,dc(x)))));
  const groups=sel.map((d,i)=>({name:`${v==="*"?d.module+" · ":""}${d.npbin}x${d.nsbin}`,sub:`${d.ndcm} sk · ${d.time.slice(5,16)}`,
   pts:Object.entries(d.exts).filter(([e,x])=>ok_(x)).map(([e,x])=>({y:unitOf(d,dc(x)),e:unitOf(d,dce(x)),c:col(e),lab:`${short(d)} ${e}`,short:e.replace("EXT",""),bad:false}))}));
  // one extension's histograms of the chosen images
  const tag=fit==="m"?"masked":"unmasked",logy=$("#logy").checked,HW=1000,HH=330,L=60,R=230,T=34,B=44;
  const ser=sel.map((d,i)=>({d,i,h:d.exts[hx]&&ok_(d.exts[hx])?d.exts[hx].hist:null})).filter(q=>q.h&&q.h["counts_"+tag]);let hs="";
  if(ser.length){let ymax=0,ymin=1,xmax=0;const S=ser.map(q=>{const n=q.h["n_"+tag]||1,y=q.h["counts_"+tag].map(c=>c/n);y.forEach(c=>{if(c>ymax)ymax=c;if(c>0&&c<ymin)ymin=c;});xmax=Math.max(xmax,q.h.x0+q.h.bin*y.length);return {...q,y};});
   ymin=Math.max(ymin,1e-7);const x0=-0.5,X=u=>L+(u-x0)/(xmax-x0)*(HW-L-R),Y=c=>logy?(c>0?HH-B-(Math.log10(c)-Math.log10(ymin))/(Math.log10(ymax*2)-Math.log10(ymin))*(HH-T-B):HH-B):HH-B-c/(ymax*1.05)*(HH-T-B);
   hs=`<svg viewBox="0 0 ${HW} ${HH}" style="max-width:${HW}px" role="img" aria-label="histograms of ${hx}"><text x="${L}" y="20" font-size="13" font-weight="600" fill="var(--fg)">${hx}: pixel charge of the chosen images (${tag} fit, fraction of pixels per bin)</text>`;
   for(let k=0;k<=Math.floor(xmax);k++)hs+=`<line x1="${X(k)}" x2="${X(k)}" y1="${T}" y2="${HH-B}" stroke="var(--grid)"/><text x="${X(k)}" y="${HH-B+15}" font-size="11" text-anchor="middle" fill="var(--muted)">${k}</text>`;
   if(logy)for(let k=Math.ceil(Math.log10(ymin));k<=Math.floor(Math.log10(ymax*2));k++)hs+=`<text x="${L-6}" y="${Y(10**k)+4}" font-size="10" text-anchor="end" fill="var(--muted)">1e${k}</text>`;
   hs+=`<text x="${(L+HW-R)/2}" y="${HH-8}" font-size="11" text-anchor="middle" fill="var(--muted)">charge per binned pixel [e-]</text>`;
   S.forEach((q,j)=>{let p="";q.y.forEach((c,i)=>{const a=X(q.h.x0+i*q.h.bin),b2=X(q.h.x0+(i+1)*q.h.bin),yy=Y(c);p+=(i?"L":"M")+a+" "+yy+"L"+b2+" "+yy;});const cc=ICOL[j%ICOL.length];
    hs+=`<path d="${p}" fill="none" stroke="${cc}" stroke-width="1.3"/><rect x="${HW-R+12}" y="${T+j*16}" width="10" height="10" fill="${cc}"/><text x="${HW-R+26}" y="${T+9+j*16}" font-size="10" fill="var(--fg)">${esc((v==="*"?q.d.module+" ":"")+short(q.d))}</text>`;});
   hs+="</svg>";}
  const tbl=`<table><tr><th>image</th><th>module</th><th>binning</th><th>size</th><th>skips</th><th>exposure [s]</th><th>readout [s]</th>${["EXT1","EXT2","EXT3","EXT4"].map(e=>`<th><span class="sw" style="background:${col(e)}"></span>${e}</th>`).join("")}<th>mean</th></tr>${sel.map(d=>{const vs=["EXT1","EXT2","EXT3","EXT4"].map(e=>d.exts[e]?unitOf(d,dc(d.exts[e])):null);const ok=vs.filter(x=>x!=null);
   return `<tr><td>${esc(d.stem)}</td><td>${esc(d.module)}</td><td>${d.npbin}x${d.nsbin}</td><td>${d.nrow}x${d.ncol}</td><td>${d.ndcm}</td><td>${f(d.exposure,3)}</td><td>${d.readout!=null?Math.round(d.readout):"-"}</td>${["EXT1","EXT2","EXT3","EXT4"].map((e,k)=>`<td>${d.exts[e]&&!ok_(d.exts[e])?"<span class='muted'>not resolved</span>":f(vs[k],3)}</td>`).join("")}<td>${ok.length?f(ok.reduce((a,b)=>a+b,0)/ok.length,3):"-"}</td></tr>`;}).join("")}</table>`;
  b.innerHTML=`<h2>Compare images${v==="*"?"":" · "+esc(v)}</h2><div class="muted">Tick the images to compare (different binning, size, skips, exposure). Units: ${esc(unitLabel())}${($("#unit").value!=="bin")?"; plain divisions, no model: charge that does not grow with the binning or the time (serial register, readout) stays in the number":""}.</div>${list}
   ${dots(groups,"Dark current per extension, image by image",all,unitLabel())}${hs}${tbl}`;
  b.querySelectorAll("input[data-s]").forEach(cb=>cb.onchange=()=>{cb.checked?chosen.add(cb.dataset.s):chosen.delete(cb.dataset.s);draw();});}
 else{const sel=D.filter(d=>d.module===v);const W=1000,H=340,L=70,R=90,T=30,B=50;const ys=sel.flatMap(d=>Object.values(d.exts).map(dc)).filter(x=>x!=null);const nk=nice(Math.max(...ys,0)*1.12),ymax=nk.top;
  const X=i=>L+(sel.length>1?i/(sel.length-1):0.5)*(W-L-R),Y=v=>H-B-v/ymax*(H-T-B);
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="dark current over time"><text x="${L}" y="18" font-size="13" font-weight="600" fill="var(--fg)">${esc(v)}: dark current of each extension, image by image</text>`;
  for(const yv of nk.ticks){s+=`<line x1="${L}" x2="${W-R}" y1="${Y(yv)}" y2="${Y(yv)}" stroke="var(--grid)"/><text x="${L-6}" y="${Y(yv)+4}" font-size="11" text-anchor="end" fill="var(--muted)">${yv}</text>`;}
  const ends=[];
  sel.forEach((d,i)=>{if(sel.length<=14||i%Math.ceil(sel.length/14)===0)s+=`<text x="${X(i)}" y="${H-B+16}" font-size="10" text-anchor="middle" fill="var(--muted)">${esc(d.time.slice(5,16)||i)}</text>`;});
  for(const e of ["EXT1","EXT2","EXT3","EXT4"]){const p=sel.map((d,i)=>d.exts[e]&&ok_(d.exts[e])?[X(i),Y(dc(d.exts[e])),d]:null).filter(Boolean);if(!p.length)continue;
   s+=`<path d="${p.map((q,i)=>(i?"L":"M")+q[0]+" "+q[1]).join("")}" fill="none" stroke="${col(e)}" stroke-width="1.6"/>`+p.map(q=>`<circle cx="${q[0]}" cy="${q[1]}" r="3.5" fill="${col(e)}"><title>${e} ${esc(q[2].stem)}: ${f(dc(q[2].exts[e]))}</title></circle>`).join("");ends.push([p[p.length-1][0],p[p.length-1][1],e]);}
  ends.sort((a,b)=>a[1]-b[1]);for(let i=1;i<ends.length;i++)if(ends[i][1]-ends[i-1][1]<14)ends[i][1]=ends[i-1][1]+14;
  s+=ends.map(([x,y,e])=>`<text x="${x+8}" y="${y+4}" font-size="11" fill="${col(e)}">${e}</text>`).join("");
  b.innerHTML=`<h2>Trend, ${esc(v)}</h2><div class="muted">Images of every setting in time order; mixing settings can show steps that are the setting, not the CCD.</div>`+s+`<text x="${(L+W-R)/2}" y="${H-10}" font-size="11" text-anchor="middle" fill="var(--muted)">image start (DATEINI)</text><text transform="translate(16 ${(T+H-B)/2}) rotate(-90)" font-size="11" text-anchor="middle" fill="var(--muted)">dark current [e-/pix]</text></svg>`;}}
const h=location.hash.slice(1);if(["image","array","trend","compare"].includes(h)){view=h;document.querySelectorAll("#view button").forEach(x=>x.classList.toggle("on",x.dataset.v===h));}
picker();draw();
</script></body></html>
"""
