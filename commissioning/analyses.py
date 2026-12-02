"""Extra analysis scripts (run_CICERO --analysis FILE.py [--phase N] --campaign DIR).

The campaign keeps a copy of the script (DIR/analyses/<name>.py) and runs it again whenever a run brings data of its
phase (all data when it was given without --phase), so later runs, also other people's, include it. Its results
show on the module's phase page (on the module's summary without a phase) and on the campaign's Studies tab.
--drop-analysis NAME takes it out again (its results too).

A script is one Python file with one function:

    def analyse(inputs, out_dir):
        ...

  inputs   one dict per input of the phase:
             path, name (file name), kind ('image', 'trace', 'psd', 'L1', 'var'), phase, module, acm, added
             images also: stem, meta (FITS header values), ccds {EXTn: numbers of the fit: gain, noise_e, dc_e,
             dc_masked_e, chi2ndf, resolved, ...}
  out_dir  its folder (DIR/analyses/<name>/<phase<N> | all>/), emptied before each run: write PNG and CSV files
           there. A file named <module>_... shows only on that module's pages, any other on every module's.
  returns  nothing, a list of text lines, or dict(text=[lines], table=dict(head=[...], rows=[[...], ...]))

The script's docstring (its first line) is the title on the pages. See analyses/example_noise_vs_time.py.
"""
import datetime
import importlib.util
import json
import os
import re
import shutil
import sys
import traceback

import inputs as IN


def name_of(path):
    return re.sub(r"[^\w-]+", "_", os.path.splitext(os.path.basename(path))[0])


def out_dir(root, name, phase):
    return os.path.join(root, "analyses", name, f"phase{phase}" if phase else "all")


def register(camp, path, phase):
    """copy the script into the campaign and remember it; returns its name"""
    name = name_of(path)
    d = os.path.join(camp.root, "analyses")
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, name + ".py")
    if os.path.abspath(path) != os.path.abspath(dst):
        shutil.copyfile(path, dst)
    camp.data["analyses"][name] = dict(file=os.path.relpath(dst, camp.root), source=os.path.abspath(path),
                                       phase=phase, added=datetime.datetime.now().isoformat(timespec="seconds"))
    return name


def drop(camp, name):
    a = camp.data["analyses"].pop(name, None)
    if a is None:
        return False
    shutil.rmtree(os.path.join(camp.root, "analyses", name), ignore_errors=True)
    try:
        os.remove(os.path.join(camp.root, a["file"]))
    except OSError:
        pass
    return True


def title(camp, name):
    a = camp.data["analyses"].get(name) or {}
    try:
        src = open(os.path.join(camp.root, a.get("file", ""))).read()
        m = re.search(r'^\s*(?:"""|\'\'\')\s*(.+)', src)
        return m.group(1).strip().rstrip('."') if m else name
    except OSError:
        return name


def inputs_for(camp, phase, mods_of):
    """the inputs of one phase (None: every input), as the scripts get them"""
    out = []
    for p, e in sorted(camp.data["inputs"].items()):
        kind = IN.kind_of(p) or e.get("kind")
        if kind is None:
            continue
        rec = camp.load_record("images", e["stem"]) if e.get("stem") else None
        ph = e.get("phase") or (rec or {}).get("phase") or camp.phase(p)
        if phase and ph != phase:
            continue
        d = dict(path=p, name=os.path.basename(p), kind=kind, phase=ph, added=e.get("added"))
        if rec:
            acm = rec.get("acm") or 0
            ccds = {}
            for ext, c in ((rec.get("summary") or {}).get("ccds") or {}).items():
                x = {k: v for k, v in c.items() if v is None or isinstance(v, (int, float, str, bool))}
                x["dc_masked_e"] = (c.get("masked_fit") or {}).get("dc_e")
                ccds[ext] = x
            d.update(stem=e["stem"], acm=acm, module=mods_of(acm), meta=rec.get("meta") or {}, ccds=ccds)
        else:
            items = camp.load_record("packet", os.path.basename(p)) or []
            acm = next((it.get("acm") for it in items if it.get("acm")), None)
            if acm is not None:
                d.update(acm=acm, module=mods_of(acm), ext=next((f"EXT{it['ext']}" for it in items if it.get("ext")), None))
        out.append(d)
    return out


def due(camp, given, phases_now):
    """the analyses to run: those given in this run, and those whose phase got data in this run (phases_now: the
    phases of this run's inputs; 'removed' when inputs were taken out)"""
    return [n for n, a in sorted(camp.data["analyses"].items())
            if n in given or (phases_now and (a.get("phase") is None or a.get("phase") in phases_now
                                              or "removed" in phases_now))]


def run(camp, names, mods_of, log_dir, log=print):
    """run the analyses; returns (summary lines, [(name, error)])"""
    lines, failed = [], []
    for name in names:
        a = camp.data["analyses"][name]
        d = out_dir(camp.root, name, a.get("phase"))
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        ins = inputs_for(camp, a.get("phase"), mods_of)
        where = f"phase {a['phase']}" if a.get("phase") else "every phase"
        log(f"analysis {name} ({where}, {len(ins)} input(s))")
        res = dict(name=name, title=title(camp, name), phase=a.get("phase"), n_inputs=len(ins),
                   made=datetime.datetime.now().isoformat(timespec="seconds"))
        try:
            spec = importlib.util.spec_from_file_location(f"cicero_analysis_{name}", os.path.join(camp.root, a["file"]))
            mod = importlib.util.module_from_spec(spec)
            keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # no __pycache__ in the campaign
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.dont_write_bytecode = keep
            r = mod.analyse(ins, d)
            if isinstance(r, dict):
                res.update(text=[str(x) for x in r.get("text") or []], table=r.get("table"))
            elif r:
                res["text"] = [str(x) for x in r]
            lines.append(f"  analysis {name} ({where}): {len(ins)} input(s), {len(os.listdir(d))} file(s) in {d}")
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, f"analysis_{name}.log"), "w") as fh:
                fh.write(traceback.format_exc())
            lines.append(f"  analysis {name}: FAILED ({res['error']}; logs/analysis_{name}.log)")
            failed.append((name, res["error"]))
        with open(os.path.join(d, "result.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    return lines, failed


def results(root, data, phase="any"):
    """[(name, result dict, folder)] of the campaign's analyses (phase: only those of that phase; None: those
    without one; 'any': all)"""
    out = []
    for name, a in sorted((data.get("analyses") or {}).items()):
        if phase != "any" and a.get("phase") != phase:
            continue
        d = out_dir(root, name, a.get("phase"))
        try:
            res = json.load(open(os.path.join(d, "result.json")))
        except (OSError, ValueError):
            continue
        out.append((name, res, d))
    return out
