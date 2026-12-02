"""Read noise against time, per module and extension.

An example of an extra analysis (run_CICERO ... --analysis analyses/example_noise_vs_time.py [--phase N] --campaign
DIR). Copy it and change analyse(); the format is described in commissioning/analyses.py.
"""
import csv
import datetime
import os


def analyse(inputs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for x in inputs:
        if x["kind"] != "image":
            continue
        t = x["meta"].get("DATEINI")
        for ext, c in sorted(x["ccds"].items()):
            if c.get("noise_e") is not None and t:
                rows.append([x["module"], ext, t, c["noise_e"], x["name"]])
    with open(os.path.join(out_dir, "noise_vs_time.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["module", "ext", "DATEINI", "noise_e", "image"])
        w.writerows(rows)
    for m in sorted({r[0] for r in rows}):                 # <module>_...png: shown on that module's pages
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for ext in sorted({r[1] for r in rows if r[0] == m}):
            pts = sorted((datetime.datetime.fromisoformat(str(r[2])), r[3]) for r in rows if r[0] == m and r[1] == ext)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=ext)
        ax.set_ylabel("read noise [e-]")
        ax.set_title(f"{m}: read noise against time")
        ax.legend(fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{m}_noise_vs_time.png"), dpi=90)
        plt.close(fig)
    return dict(text=[f"{len(rows)} CCD-images with a read noise"],
                table=dict(head=["module", "ext", "images", "median noise [e-]"],
                           rows=[[m, e, len(v), round(sorted(v)[len(v) // 2], 4)]
                                 for (m, e) in sorted({(r[0], r[1]) for r in rows})
                                 for v in [[r[3] for r in rows if r[0] == m and r[1] == e]]]))
