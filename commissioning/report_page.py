"""A plain self-contained report page for the commissioning studies (tracks, illumination, correlated noise, skip
variance, dark-current model, parameter scans): a title, a few lines of what was done, then sections of text, tables
and images, with links to the CSV files. Works offline; light and dark themes."""
import html
import os

CSS = """
:root{--bg:#fff;--fg:#1d2330;--muted:#5d6676;--line:#d7dce3;--accent:#2a6fb0;--warn:#b26b00;--fail:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#15181e;--fg:#e4e7ec;--muted:#9aa3b1;--line:#343a44;--accent:#6aa6e0;--warn:#e0a040;--fail:#ef6b62}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;max-width:1280px}
h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:22px 0 6px;border-bottom:1px solid var(--line);padding-bottom:3px}
.muted{color:var(--muted)}a{color:var(--accent)}img{max-width:100%;border:1px solid var(--line);border-radius:6px;margin:6px 0}
table{border-collapse:collapse;margin:6px 0;font-size:13px}td,th{border:1px solid var(--line);padding:3px 8px;text-align:right}
th{background:color-mix(in srgb,var(--line) 40%,transparent)}td:first-child,th:first-child{text-align:left}
.warn{color:var(--warn);font-weight:600}.fail{color:var(--fail);font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px}
"""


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


def write(path, title, intro, sections, back="../index.html"):
    """sections: [(heading, html)]; intro: [lines of text]"""
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>{esc(title)}</title>",
             "<meta name='viewport' content='width=device-width, initial-scale=1'>", f"<style>{CSS}</style></head><body>",
             f"<div class='muted'><a href='{esc(back)}'>&larr; overview</a></div><h1>{esc(title)}</h1>"]
    parts += [f"<div class='muted'>{esc(x)}</div>" for x in intro]
    for h, body in sections:
        parts.append(f"<h2>{esc(h)}</h2>{body}")
    parts.append("</body></html>")
    with open(path, "w") as fh:
        fh.write("\n".join(parts))
