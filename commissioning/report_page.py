"""The content of a commissioning study (illumination, correlated noise, skip variance, parameter scans): a title, a
few lines of what was done, then sections of text, tables and images. Written to <study>/study.json; the campaign's
Studies tab (site_campaign.py) shows it, with the study's PNGs and CSV files."""
import html
import json
import os


def esc(x):
    return html.escape(str(x))


def table(header, rows, classes=None):
    """header: [str]; rows: [[cell]]; classes: optional [[css class or '']] per cell"""
    h = "<tr>" + "".join(f"<th>{esc(c)}</th>" for c in header) + "</tr>"
    body = []
    for i, r in enumerate(rows):
        cl = (classes or [[]] * len(rows))[i] if classes else []
        body.append("<tr>" + "".join(f"<td class='{cl[j] if j < len(cl) else ''}'>{esc(fmt(c))}</td>"
                                     for j, c in enumerate(r)) + "</tr>")
    return f"<table>{h}{''.join(body)}</table>"


def fmt(v):
    if isinstance(v, float):
        if v != v:
            return "-"
        return f"{v:.4g}"
    return "-" if v is None else v


def images(paths, rel_to):
    return "<div class='grid'>" + "".join(
        f"<a href='{esc(os.path.relpath(p, rel_to))}'><img src='{esc(os.path.relpath(p, rel_to))}' loading='lazy'></a>"
        for p in paths) + "</div>"


def write(out_dir, title, intro, sections):
    """sections: [(heading, html)] (image / link paths relative to out_dir); intro: [lines of text]"""
    with open(os.path.join(out_dir, "study.json"), "w") as fh:
        json.dump(dict(title=title, intro=list(intro), sections=[list(x) for x in sections]), fh, indent=1)
