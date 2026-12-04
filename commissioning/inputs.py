"""What a run is given, and what a campaign holds, with the standard library only (run_CICERO uses it before the
conda environment is found).

  expand(path, skip_variance)  (run name, [paths], report lines) from one file, a .txt list (of files and / or
                               folders) or a data folder
  sift(folder, skip_variance)  every file CICERO can analyse in a data folder and its subfolders, and what is left
                               out and why: averaged images, skip-resolved images (only when no avg_ image of them is
                               there), level-0 traces and PSD traces (binary or .csv), level-1 images, var_ / std_ images (with
                               --skip-variance); not DAQ binaries of averaged images, .meta files on their own, plots,
                               logs, ROOT files, folders of results (CICERO_*, campaign folders) or DAQ settings
  matches(inputs, targets)     the campaign's inputs that --remove TARGET ... names (a file, a folder, a .txt list, a
                               pattern on the name or path)
  derived(root, path, entry)   the campaign's files made from one input, deleted with it
"""
import fnmatch
import glob
import os
import re

IMAGE_EXT = (".fz", ".fits", ".fits.bz2", ".fits.gz")
RAW_RE = re.compile(r"\.RJ45ADCDATA\d$")
CSV_RE = re.compile(r"^(trace|psd)_ch\d_.*\.csv$")       # traces written as text by the older DAQ (basic tests)
SKIP_DIRS = ("bcfiles", "__pycache__")
KIND_LABEL = {"image": "image(s)", "trace": "trace(s)", "psd": "PSD trace(s)", "L1": "level-1 channel file(s)",
              "var": "var_ / std_ image(s)"}


def kind_of(path):
    """'image', 'var', 'trace', 'psd', 'L1', or None (nothing CICERO analyses on its own)."""
    n = os.path.basename(path)
    if CSV_RE.match(n):
        return "psd" if n.startswith("psd_") else "trace"
    if RAW_RE.search(n):
        if n.startswith(("trace_", "psd_")) or "_L0_" in n:
            return "psd" if n.startswith("psd_") else "trace"
        return "L1" if "_L1_" in n else None
    if n.endswith(IMAGE_EXT):
        return "var" if n.startswith(("var_", "std_")) else "image"
    return None


def _name(n):
    for e in sorted(IMAGE_EXT, key=len, reverse=True):
        if n.endswith(e):
            return n[:-len(e)]
    return n


def sift(folder, skip_variance=False):
    """([(kind, path)], {reason: [paths]}) of a data folder and its subfolders."""
    take, left = [], {}
    for d, dirs, fs in os.walk(folder):
        keep = []
        for x in sorted(dirs):
            p = os.path.join(d, x)
            if x.startswith((".", "CICERO_")) or x in SKIP_DIRS or os.path.exists(os.path.join(p, "campaign.json")):
                left.setdefault("folders of results or DAQ settings (not searched)", []).append(p)
            else:
                keep.append(x)
        dirs[:] = keep
        names = set(fs)
        for n in sorted(fs):
            if n.startswith("."):
                continue
            p = os.path.join(d, n)
            k = kind_of(p)
            if k is None:
                if RAW_RE.search(n):
                    why = "DAQ binaries of averaged images (their avg_ image is used)"
                elif n.endswith(".meta"):
                    continue                                  # read with its data file
                else:
                    why = "files that are not data"
                left.setdefault(why, []).append(p)
            elif k == "var" and not skip_variance:
                left.setdefault("var_ / std_ images (used with --skip-variance, on in --phase 1)", []).append(p)
            elif k == "image" and not n.startswith("avg_") and any(f"avg_{_name(n)}{e}" in names for e in IMAGE_EXT):
                left.setdefault("skip-resolved images whose avg_ image is there (the avg_ image is used)", []).append(p)
            else:
                take.append((k, p))
    return take, left


def expand(path, skip_variance=False):
    """(run name, [paths], report lines). Raises ValueError with the reason when the input cannot be used."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path):
        name, entries = os.path.basename(path.rstrip(os.sep)), [path]
    elif not os.path.isfile(path):
        raise ValueError(f"{path} not found")
    elif path.endswith(".txt"):
        name, entries, base = os.path.basename(path)[:-4], [], os.path.dirname(path)
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = os.path.expanduser(line if os.path.isabs(line) else os.path.join(base, line))
                if not os.path.exists(p):
                    raise ValueError(f"{p} (from {os.path.basename(path)}) not found")
                entries.append(os.path.abspath(p))
        if not entries:
            raise ValueError(f"nothing listed in {path}")
    else:
        if kind_of(path) is None:
            raise ValueError(f"{path} is neither an image ({', '.join(IMAGE_EXT)}), a raw DAQ file (.RJ45ADCDATA<ch>), "
                             "a .txt list nor a folder")
        n = os.path.basename(path)
        return (RAW_RE.sub("", n) if RAW_RE.search(n) else n[:-4] if CSV_RE.match(n) else _name(n)), [path], []
    files, left, report, folders = [], {}, [], []
    for p in entries:
        if os.path.isdir(p):
            take, lf = sift(p, skip_variance)
            folders.append(p)
            files += [q for _, q in take]
            for k, v in lf.items():
                left.setdefault(k, []).extend(v)
        else:
            files.append(p)
    seen, out = {}, []                       # one image per name: the same image in two subfolders is taken once
    for p in files:
        k = kind_of(p)
        key = _name(os.path.basename(p)) if k in ("image", "var") else p
        if key in seen:
            left.setdefault("same name as another image (the first one is used)", []).append(p)
            continue
        seen[key] = p
        out.append(p)
    if not out:
        raise ValueError(f"nothing to analyse in {path}" + (": " + "; ".join(f"{len(v)} {k}" for k, v in left.items())
                                                          if left else ""))
    if folders:
        n = {}
        for p in out:
            n[kind_of(p)] = n.get(kind_of(p), 0) + 1
        report.append(f"found in {', '.join(folders)} (and subfolders): "
                      + ", ".join(f"{c} {KIND_LABEL.get(k, k)}" for k, c in sorted(n.items(), key=lambda t: str(t[0]))))
        for why, ps in sorted(left.items()):
            if why == "files that are not data":
                ext = sorted({e if 1 < len(e) <= 6 else "other" for e in (os.path.splitext(p)[1].lower() for p in ps)})
                why += f" ({', '.join(ext)})"
            report.append(f"  left out: {len(ps)} {why}, e.g. {os.path.basename(ps[0])}")
    return name, out, report


def matches(inputs, targets):
    """([paths of the campaign's inputs named by targets], [targets that named nothing]). A target is a file, a folder
    (every input under it), a .txt list (its files and folders) or a pattern (* ? [..]) on the file name or path; a
    level-1 image's FITS images go with it."""
    keys = sorted(inputs)
    found, none = [], []

    def one(t):
        t_abs = os.path.abspath(os.path.expanduser(t))
        under = [p for p in keys if p.startswith(t_abs.rstrip(os.sep) + os.sep)]
        if under or os.path.isdir(t_abs):              # a folder (also one no longer on disk)
            return under
        if os.path.isfile(t_abs) and t_abs.endswith(".txt") and t_abs not in inputs:
            got = []
            for line in open(t_abs):
                line = line.strip()
                if line and not line.startswith("#"):
                    got += one(line if os.path.isabs(line) else os.path.join(os.path.dirname(t_abs), line))
            return got
        if t_abs in inputs:
            return [t_abs]
        return [p for p in keys if fnmatch.fnmatch(os.path.basename(p), t) or fnmatch.fnmatch(p, t)
                or inputs[p].get("stem") == t]

    for t in targets:
        got = one(t)
        if not got:
            none.append(t)
        found += got
    for p in list(found):                                  # level-1 channels: their FITS images too
        found += [m for m in inputs[p].get("made") or [] if m in inputs]
    return list(dict.fromkeys(found)), none


def record_path(root, kind, name):
    return os.path.join(root, "records", kind, re.sub(r"[^\w.+-]", "_", name) + ".json.gz")


def derived(root, path, entry):
    """The files and folders inside the campaign folder made from one input (its records, cluster files, plots, pages,
    L0 / L1 products, and the input itself when it was made there)."""
    root = os.path.abspath(root)
    stem, base = entry.get("stem"), os.path.basename(path)
    g = lambda *pat: glob.glob(os.path.join(root, *pat))
    out = []
    if stem:
        out += [record_path(root, k, stem) for k in ("images", "images_packet", "images_sr")]
        out += g("root*", f"panaSKImg_clustersRec_{glob.escape(stem)}_ext*.root")
        out += [os.path.join(root, "characterisation", stem + ".json"), os.path.join(root, "image", stem + ".html")]
        for d in ("plots", "dc_fits", "hist", os.path.join("image", "data"), "compressed"):
            out += g(d, glob.escape(stem) + "_*") + g(d, glob.escape(stem) + ".*")
        out += g("tracks", f"widths_{glob.escape(stem)}_*") + g("correlated_noise", glob.escape(stem) + ".png")
    if RAW_RE.search(base) or CSV_RE.match(base):
        out.append(record_path(root, "packet", base))
        out.append(os.path.join(root, "trace_plots", base.replace(".", "_") + ".png"))
        out += g("L0", glob.escape(base.replace(".RJ45ADCDATA", "_RJ45ADCDATA")) + "*")
    if os.path.abspath(path).startswith(root + os.sep):
        out.append(os.path.abspath(path))
    return [p for p in dict.fromkeys(out) if os.path.exists(p) and os.path.abspath(p).startswith(root + os.sep)]
