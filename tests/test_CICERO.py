"""CICERO: independence from other code (e.g. the comm_scripts folders it came from), and the command line.

    python -m unittest discover -s tests -v        (from the CICERO folder)
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import unittest

SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMD = os.path.join(SW, "run_CICERO")
MODULE_DIRS = ("engine", "clustering", "commissioning")


def modules():
    """every module of CICERO (engine/, clustering/, commissioning/; not the copied third-party scripts that
    need extra packages: raw_levels' viewers, lsm_defects' Image_4, compare_dcfit_vs_skips' pypdf)"""
    out = []
    for d in MODULE_DIRS:
        for f in sorted(glob.glob(os.path.join(SW, d, "*.py"))):
            name = os.path.basename(f)[:-3]
            if name not in ("compare_dcfit_vs_skips",):
                out.append(name)
    return out


class Independence(unittest.TestCase):
    def test_imports_come_from_CICERO(self):
        """Every CICERO module, and everything they import from comm_scripts, is loaded from CICERO/
        (never from src/, clustering_tests/ or wip/), even with those folders first on the path."""
        cs = os.path.dirname(SW)
        code = f"""
import importlib, json, os, sys
for d in ("src", "clustering_tests", "wip/lowdc/bayes", "wip/native_pipeline"):
    sys.path.insert(0, os.path.join({cs!r}, d))                # the copies elsewhere first: must not be used
sys.path.insert(0, os.path.join({SW!r}, "engine"))
import native_pipeline                                           # sets CICERO's own path
bad, failed = {{}}, {{}}
for m in {modules()!r}:
    try:
        importlib.import_module(m)
    except ImportError as e:
        failed[m] = str(e)
for name, mod in list(sys.modules.items()):
    f = getattr(mod, "__file__", None) or ""
    if f.startswith({cs!r}) and not f.startswith({SW!r}):
        bad[name] = f
print(json.dumps(dict(bad=bad, failed=failed)))
"""
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        res = json.loads(r.stdout.strip().splitlines()[-1])
        missing = {m: e for m, e in res["failed"].items() if "ROOT" not in e}
        self.assertEqual(missing, {}, "modules that cannot be imported")
        self.assertEqual(res["bad"], {}, "modules loaded from outside CICERO/")

    def test_no_reference_to_run_wader_or_src(self):
        """No CICERO code starts or imports bin/run_WADERs, or reads files from src/, clustering_tests/, wip/."""
        for f in glob.glob(os.path.join(SW, "**", "*.py"), recursive=True) + [CMD]:
            if "/tests/" in f:
                continue
            with open(f) as fh:
                text = "".join(ln for ln in fh if not ln.lstrip().startswith("#"))
            for pat in ('"run_WADERs"', "'run_WADERs'", '"src")', '"clustering_tests")', '"wip"'):
                self.assertNotIn(pat, text, f"{f}: {pat}")


class CommandLine(unittest.TestCase):
    def run_cmd(self, *args):
        return subprocess.run([sys.executable, CMD, *args], capture_output=True, text=True)

    def test_help(self):
        r = self.run_cmd("-h")
        self.assertEqual(r.returncode, 0)
        self.assertIn("--clusterer {auto,agmx,threshold}", r.stdout)
        r = self.run_cmd("-h", "-v")
        self.assertIn("auto's chains", r.stdout)

    def test_default_clusterer_is_auto(self):
        sys.path.insert(0, SW)
        import runpy
        ns = runpy.run_path(CMD, run_name="not_main")
        self.assertEqual(ns["build_parser"]().parse_args(["x.fits"]).clusterer, "auto")

    def test_bad_requests(self):
        with tempfile.TemporaryDirectory() as d:
            img = os.path.join(d, "avg_Image_5_x_106_20260101_000000_1.fits")
            open(img, "w").close()
            for args, msg in [(["--thresholds", "x"], "--thresholds"),
                              (["--autoconfig-args", "--gain 1.3"], "cannot be given"),
                              (["--composite", "--no-clusters"], "--no-clusters"),
                              (["--packet", "--dc-series"], "--packet"),
                              (["--campaign", os.path.join(d, "newcamp"), "--overwrite"], "--overwrite"),
                              (["--criteria", os.path.join(d, "nope.json")], "--criteria")]:
                r = self.run_cmd(img, "-o", d, *args)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(msg, r.stderr)
            r = self.run_cmd(os.path.join(d, "missing.fits"))
            self.assertIn("not found", r.stderr)


class Campaign(unittest.TestCase):
    """The campaign store and the verdicts (commissioning/campaign.py)."""

    def setUp(self):
        for d in MODULE_DIRS:
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)
        import campaign
        self.CA = campaign

    def test_judge(self):
        sec = dict(metrics=dict(noise=dict(label="noise", unit="e-", warn=0.2, fail=0.3),
                                gain_dev=dict(label="gain dev", unit="%", warn=3, fail=8, abs=True),
                                show=dict(label="shown", warn=None, fail=None),
                                low=dict(label="low", warn=10, fail=5, direction="below")),
                   flag_levels=dict(dead="fail", info="note", gone="off"))
        J = self.CA.judge
        self.assertEqual(J(dict(noise=0.1, gain_dev=-2, show=99, low=20), sec)[0], "pass")
        v, r, lv = J(dict(noise=0.25, gain_dev=-9, low=7), sec)
        self.assertEqual(v, "fail")
        self.assertEqual([x[1] for x in r], ["gain_dev", "noise", "low"])   # fail first
        self.assertEqual(lv, dict(noise="warn", gain_dev="fail", low="warn"))
        self.assertEqual(J(dict(noise=0.1), sec, [("info", "warn", "a note", "info")])[0], "pass")   # note: no effect
        self.assertEqual(J(dict(noise=0.1), sec, [("gone", "fail", "dropped", "gone")])[1], [])       # off: dropped
        self.assertEqual(J(dict(noise=0.1), sec, [("dead", "warn", "no charge", "dead")])[0], "fail")  # level from file
        self.assertEqual(J({}, sec, status="no CCD signal")[0], "na")

    def test_ledger_and_records(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "a.fits")
            open(f, "w").write("x")
            c = self.CA.Campaign(os.path.join(d, "camp"))
            self.assertFalse(c.current(f))
            c.add(f, "images", kind="image", stem="a")
            c.save_record("images", "a", dict(stem="a", x=[1.5, float("nan")]))
            c.save()
            c2 = self.CA.Campaign(os.path.join(d, "camp"))
            self.assertTrue(c2.has(f, "images"))
            self.assertFalse(c2.has(f, "sr"))
            self.assertEqual(c2.load_record("images", "a"), dict(stem="a", x=[1.5, None]))
            self.assertEqual(c2.stems("images"), ["a"])
            open(f, "w").write("changed")                    # a changed file is new again
            os.utime(f, ns=(1, 1))
            self.assertFalse(c2.current(f))

    def test_criteria_copy(self):
        with tempfile.TemporaryDirectory() as d:
            crit = self.CA.load_criteria(d)
            self.assertIn("images", crit)
            self.assertTrue(os.path.exists(os.path.join(d, "criteria.json")))
            for t in ("images", "packet", "dc_series", "defects", "sr"):
                self.assertIn("metrics", crit[t])

    def test_overview_views(self):
        """A tool's rows go into the campaign data only (no page of their own)."""
        self.CA.ACTIVE = None
        row = dict(module="DM01", acm=101, ext="EXT1", ccd="CCD_A", verdict="warn", values=dict(noise=0.25),
                   reasons=[["warn", "noise", "noise 0.25 > 0.2", "noise"]], levels=dict(noise="warn"))
        v = self.CA.overview_views(dict(views=[dict(name="v", ccds=[row])], review=dict(tool="packet")))
        self.assertEqual(v[0]["ccds"][0]["module"], "DM01")

    def test_review_paths(self):
        """Every page finds the campaign's reviews.js from where it is."""
        with tempfile.TemporaryDirectory() as d:
            c = self.CA.Campaign(os.path.join(d, "camp"))
            self.assertTrue(c.data["id"].startswith("camp@"))
            for rel, root in (("index.html", ""), ("images/index.html", "../"), ("defects/G/defect_map.html", "../../")):
                ctx = self.CA.review_context(os.path.join(c.root, rel), "images")
                self.assertEqual((ctx["root"], ctx["campaign"]), (root, c.data["id"]))


    def test_datasets(self):
        """--dataset: rows of <module>@<data set> go to their data set's view, newest first."""
        CA = self.CA
        with tempfile.TemporaryDirectory() as d:
            c = CA.Campaign(os.path.join(d, "camp"))
            for name, ds, added in (("a.fits", "", "2026-01-01"), ("b.fits", "retest", "2026-02-01")):
                f = os.path.join(d, name)
                open(f, "w").write(name)
                c.add(f, "packet", kind="image", stem=name[:-5], dataset=ds)
                c.entry(f)["added"] = added
            self.assertEqual(c.dataset_order("packet"), ["retest", ""])
            self.assertEqual(c.dataset_of_stem("packet"), {"a": "", "b": "retest"})
            c.add(os.path.join(d, "b.fits"), "packet")              # no --dataset: keeps its data set
            self.assertEqual(c.dataset(os.path.join(d, "b.fits"), "packet"), "retest")
            self.assertEqual(CA.split_module(CA.ds_module("DM01", "retest")), ("DM01", "retest"))
            self.assertEqual(CA.dataset_name("cool down #2"), "cool-down-2")
            rows = [dict(module="DM01", ext="EXT1"), dict(module="DM01@retest", ext="EXT1")]
            v = CA.split_datasets([dict(name="packet", ccds=rows)], c.dataset_order("packet"))
            self.assertEqual([(x["name"], x["dataset"], x["ccds"][0]["module"]) for x in v],
                             [("retest", "retest", "DM01"), ("without data set", "", "DM01")])
            plain = [dict(name="packet", ccds=rows[:1])]
            self.assertIs(CA.split_datasets(plain, ["retest", ""]), plain)
            # the campaign index: the newest data set gives the CCD's verdict
            v[0]["ccds"][0].update(verdict="pass", reasons=[])
            v[1]["ccds"][0].update(verdict="fail", reasons=[["fail", "noise", "old noise", "noise"]])
            idx = CA.campaign_index(c, {"packet": v}, {})
            self.assertEqual(idx[0]["verdict"], "pass")


class Inputs(unittest.TestCase):
    """commissioning/inputs.py (folders, removal) and analyses.py (extra scripts); the phase of an input."""

    @classmethod
    def setUpClass(cls):
        p = os.path.join(SW, "commissioning")
        if p not in sys.path:
            sys.path.insert(0, p)

    def test_folder_sift(self):
        import inputs as IN
        with tempfile.TemporaryDirectory() as d:
            for n in ("run/avg_Image_4_1.fits", "run/Image_4_1.fits", "run/Image_5_2.fz", "run/trace_x_101_1.RJ45ADCDATA0",
                      "run/psd_y_101_2.RJ45ADCDATA1", "run/img_a_L2_101_3.RJ45ADCDATA0", "run/img_b_L1_101_4.RJ45ADCDATA0",
                      "run/img_b_L1_101_4.meta", "run/var_Image_4_1.fits", "run/plot.png", "run/sub/avg_Image_6_5.fits.bz2",
                      "run/sub/avg_Image_4_1.fits", "run/bcfiles/avg_Image_9_9.fits", "run/CICERO_old/avg_Image_8_8.fits"):
                os.makedirs(os.path.dirname(os.path.join(d, n)), exist_ok=True)
                open(os.path.join(d, n), "w").write("x")
            name, files, rep = IN.expand(os.path.join(d, "run"))
            got = sorted(os.path.relpath(p, os.path.join(d, "run")) for p in files)
            self.assertEqual(name, "run")
            self.assertEqual(got, sorted(["avg_Image_4_1.fits", "Image_5_2.fz", "img_b_L1_101_4.RJ45ADCDATA0",
                                          "psd_y_101_2.RJ45ADCDATA1", "sub/avg_Image_6_5.fits.bz2", "trace_x_101_1.RJ45ADCDATA0"]))
            txt = "\n".join(rep)
            for why in ("avg_ image is used", "DAQ binaries", "--skip-variance", "not data (.png)", "same name", "not searched"):
                self.assertIn(why, txt)
            _, files, _ = IN.expand(os.path.join(d, "run"), skip_variance=True)
            self.assertTrue(any(os.path.basename(p) == "var_Image_4_1.fits" for p in files))
            open(os.path.join(d, "l.txt"), "w").write("run/sub\nrun/Image_5_2.fz\n")      # a list of a folder and a file
            self.assertEqual(len(IN.expand(os.path.join(d, "l.txt"))[1]), 3)

    def test_remove_matches_and_derived(self):
        import inputs as IN
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "camp")
            l1 = os.path.join(root, "L1", "img_b_N10.fits")
            ins = {"/data/r1/avg_Image_4_1.fits": dict(stem="avg_Image_4_1"), "/data/r1/avg_Image_5_2.fits": dict(stem="avg_Image_5_2"),
                   "/data/r2/trace_x_101_1.RJ45ADCDATA0": dict(kind="trace"),
                   "/data/r2/img_b_L1_101_4.RJ45ADCDATA0": dict(kind="L1", made=[l1]), l1: dict(stem="img_b_N10")}
            self.assertEqual(IN.matches(ins, ["*Image_5*"])[0], ["/data/r1/avg_Image_5_2.fits"])
            self.assertEqual(sorted(IN.matches(ins, ["/data/r2"])[0]), sorted(["/data/r2/img_b_L1_101_4.RJ45ADCDATA0",
                                                                               "/data/r2/trace_x_101_1.RJ45ADCDATA0", l1]))
            self.assertEqual(IN.matches(ins, ["nothing*"]), ([], ["nothing*"]))
            for n in ("records/images/avg_Image_4_1.json.gz", "root/panaSKImg_clustersRec_avg_Image_4_1_ext1.root",
                      "root/panaSKImg_clustersRec_avg_Image_4_10_ext1.root", "dc_fits/avg_Image_4_1_EXT1.png",
                      "image/avg_Image_4_1.html", "records/packet/trace_x_101_1.RJ45ADCDATA0.json.gz",
                      "L0/trace_x_101_1_RJ45ADCDATA0/summary.json", "L1/img_b_N10.fits"):
                os.makedirs(os.path.dirname(os.path.join(root, n)), exist_ok=True)
                open(os.path.join(root, n), "w").write("x")
            rel = lambda p, e: sorted(os.path.relpath(x, root) for x in IN.derived(root, p, e))
            self.assertEqual(rel("/data/r1/avg_Image_4_1.fits", ins["/data/r1/avg_Image_4_1.fits"]),
                             ["dc_fits/avg_Image_4_1_EXT1.png", "image/avg_Image_4_1.html",
                              "records/images/avg_Image_4_1.json.gz", "root/panaSKImg_clustersRec_avg_Image_4_1_ext1.root"])
            self.assertEqual(rel("/data/r2/trace_x_101_1.RJ45ADCDATA0", ins["/data/r2/trace_x_101_1.RJ45ADCDATA0"]),
                             ["L0/trace_x_101_1_RJ45ADCDATA0", "records/packet/trace_x_101_1.RJ45ADCDATA0.json.gz"])
            self.assertIn("L1/img_b_N10.fits", rel(l1, ins[l1]))           # made in the campaign: deleted too
            self.assertEqual(rel("/data/x.fits", {}), [])                   # the data files are never touched

    def test_phase_and_analysis(self):
        import campaign as CA
        import analyses as AN
        with tempfile.TemporaryDirectory() as d:
            c = CA.Campaign(os.path.join(d, "camp"))
            t, im = os.path.join(d, "trace_x_101_1.RJ45ADCDATA0"), os.path.join(d, "avg_Image_4_1.fits")
            for p in (t, im):
                open(p, "w").write("x")
            c.add(t, "packet", kind="trace")
            c.add(im, "images", kind="image", stem="avg_Image_4_1")
            self.assertEqual((c.phase(t), c.phase(im)), (1, "other"))      # defaults: traces Phase 1, images Other
            c.entry(t)["phase"] = 2                                         # given again with --phase 2: moves
            self.assertEqual(c.phase(t), 2)
            c.save_record("images", "avg_Image_4_1", dict(acm=101, meta={"DATEINI": "2026-12-14T10:00:00"},
                                                          summary=dict(ccds={"EXT1": dict(noise_e=0.15, masked_fit=dict(dc_e=1e-3))})))
            s = os.path.join(d, "my_check.py")
            open(s, "w").write('"""My check."""\nimport os\ndef analyse(inputs, out_dir):\n'
                               '    open(os.path.join(out_dir, "DM01_a.png"), "w").write("x")\n'
                               '    return dict(text=[str(len(inputs))], table=dict(head=["k"], rows=[[x["kind"]] for x in inputs]))\n')
            n = AN.register(c, s, 2)
            self.assertTrue(os.path.isfile(os.path.join(c.root, "analyses", "my_check.py")))   # the campaign's copy
            self.assertEqual(AN.due(c, [], {1}), [])
            self.assertEqual(AN.due(c, [], {2}), [n])
            lines, failed = AN.run(c, [n], lambda acm, *a: "DM01", os.path.join(d, "logs"), log=lambda m: None)
            self.assertEqual(failed, [])
            (name, res, folder), = AN.results(c.root, c.data, 2)
            self.assertEqual((res["title"], res["text"], res["table"]["rows"]), ("My check", ["1"], [["trace"]]))
            self.assertTrue(os.path.isfile(os.path.join(folder, "DM01_a.png")))
            self.assertTrue(AN.drop(c, n))
            self.assertEqual(AN.results(c.root, c.data), [])


class PhaseSummaries(unittest.TestCase):
    """.csv traces (raw_data.load_trace), the plan steps and the basic-test numbers (phase_summary), the text export"""

    @classmethod
    def setUpClass(cls):
        for q in ("commissioning", os.path.join("commissioning", "raw_levels")):
            p = os.path.join(SW, q)
            if p not in sys.path:
                sys.path.insert(0, p)

    def test_trace_pages_get_the_site_bar(self):
        import site_pages as SP
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "packet"))
        with open(os.path.join(d, "packet", "t.html"), "w") as fh:
            fh.write("<html><body>x</body></html>")
        nav = dict(mods=["DM22"], phases={"DM22": [1]}, topics={},
                   packet={"DM22": [dict(phase=1, links=[("Trace", "t.html")])]})
        SP.decorate_packet_pages(d, nav)
        with open(os.path.join(d, "packet", "t.html")) as fh:
            self.assertIn("<div id='sitebar'>", fh.read())

    def test_csv_trace(self):
        import inputs as IN
        import raw_data as RD
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "trace_ch2_124_20250621_041215_7.csv")
            rows = ["clk,V2,H2,TG,OG,SW,DG,RU,RD,val"] + ["1,0,0,1,1,0,1,0,0,0"] * 30   # (a window cut by the start: not used)
            for pix in range(3):                         # 3 pixels x 4 skips: pedestal 10 samples, signal 10, gap
                for sk in range(4):
                    rows += [f"1,0,0,1,1,0,1,0,1,{100 + pix}"] * 10 + [f"1,0,0,1,1,0,1,1,0,{90 + pix}"] * 10 + ["1,0,0,1,1,0,1,0,0,0"] * 5
                rows += ["1,0,0,1,1,0,1,0,0,0"] * 200
            open(f, "w").write("\n".join(rows) + "\n")
            self.assertEqual(IN.kind_of(f), "trace")
            self.assertEqual(RD.kind(f), "csv")
            self.assertEqual(RD.channel_of(f), 2)
            t = RD.load_trace(f)
            sk = t.skips()
            self.assertEqual(len(sk["cds"]), 12)
            self.assertEqual(len(set(sk["pixel"].tolist())), 3)
            self.assertTrue(all(abs(c - 10) < 1e-9 for c in sk["cds"]))
            self.assertEqual(t.quality_problems(), [])

    def test_steps_basic_numbers_and_text(self):
        import datetime
        import phase_summary as PS
        t = datetime.datetime(2025, 6, 21, 4, 0)
        ex = lambda **k: {e: dict(dict(gain=1.3, noise=3.5, resolved=False, clusters=5), **k) for e in ("EXT1", "EXT2")}
        ims = [dict(stem="a1", t=t, params=dict(npbin=1, nsbin=1, ndcm=1, nrow=100), exts=ex()),
               dict(stem="a500", t=t, params=dict(npbin=10, nsbin=10, ndcm=500, nrow=10),
                    exts=ex(gain=1.25, noise=0.15, resolved=True, dc_m=0.1))]
        b = PS.basic_numbers(ims)
        r = b["rows"][0]
        self.assertAlmostEqual(r["single_adu"], 3.5 * 1.3)
        self.assertAlmostEqual(r["single_e"], 3.5 * 1.3 / 1.25)           # recalibrated with the 500-skip gain
        self.assertEqual((b["nskips"], r["gain"], r["res_e"]), (500, 1.25, 0.15))
        steps = {k: fs for k, _, _, fs, _ in PS.step_data(1, ims, [])}
        self.assertEqual(steps["img1"], ["a1"])
        self.assertEqual(steps["img500"], ["a500"])
        self.assertEqual(steps["l1"], [])
        sr = {k: fs for k, _, _, fs, _ in PS.step_data(2, [dict(stem="s", t=t, params=dict(npbin=100, nsbin=5, ndcm=500),
                                                                  exts=ex())], [])}
        self.assertEqual(sr["sr100x5"], ["s"])
        text = PS.module_text("DM22", 1, ims, [], PS.step_data(1, ims, []), [dict(b, acm=124, label="ACM 124")], 124)
        two = PS.basic_sets([dict(im, acm=124) for im in ims] + [dict(ims[0], acm=109, stem="b1")])
        self.assertEqual([x["acm"] for x in two], [109, 124])           # boards are not mixed
        self.assertIsNone(two[0]["multi"])
        rv = [dict(id="1", created="2026-12-04T10:00", status="approved", reviewer="A", comment="fine",
                   target=dict(tool="phase1", module="DM22", page="summary", tab="img1")),
              dict(id="2", created="2026-12-04T11:00", status="note", reviewer="B", comment="see image",
                   target=dict(tool="image", module="DM22", page="a500")),
              dict(id="3", created="2026-12-04T11:00", status="rejected", reviewer="C", comment="other module",
                   target=dict(tool="phase1", module="DM23", page="summary", tab="img1"))]
        out = PS.fill_text(text, rv, "DM22", 1, ["a1", "a500"])
        sec = out.split("Nskip = 1, binning 1×1")[1].split("\n****")[0]
        self.assertIn("Normal?  YES", sec)
        self.assertIn("A (approved", sec)
        self.assertNotIn("other module", out)
        self.assertIn("see image", out.split("All comments")[1])
        self.assertIn("Single skip resolution: 4.55 ADU", out)


class Reviews(unittest.TestCase):
    """commissioning/reviews.py: merge, import, the files the pages read; run_CICERO --campaign DIR (no INPUT)."""

    def setUp(self):
        p = os.path.join(SW, "commissioning")
        if p not in sys.path:
            sys.path.insert(0, p)
        import reviews
        self.R = reviews

    def camp(self, d):
        root = os.path.join(d, "camp")
        os.makedirs(root)
        json.dump(dict(id="camp@x", inputs={}, runs=[]), open(os.path.join(root, "campaign.json"), "w"))
        return root

    def test_merge(self):
        a = dict(id="1", created="t1", updated="t1", status="note")
        b = dict(id="1", created="t1", updated="t2", status="concern")         # edited later: wins
        c = dict(id="2", created="t0", updated="t0", status="approved")
        d = dict(id="2", created="t0", updated="t3", deleted=True)             # deleted later: stays deleted
        m = self.R.merge([b, a, c, d])
        self.assertEqual([r["id"] for r in m], ["2", "1"])
        self.assertEqual(m[1]["status"], "concern")
        self.assertEqual(self.R.live(m), [b])

    def test_files_and_import(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.camp(d)
            r1 = self.R.new_review(root, "Ana", "concern", "noise high", dict(tool="campaign", module="DM01", ext="EXT2"))
            self.R.save(root, [r1], "Ana")
            dl = os.path.join(d, "reviews_Ben.json")                           # as downloaded from a page
            r2 = dict(r1, id="b", reviewer="Ben", status="approved", comment="fine", created="z", updated="z")
            json.dump(dict(format=self.R.FORMAT, campaign="camp@x", reviews=[r2]), open(dl, "w"))
            lines = self.R.refresh(root, [dl], log=lambda *a: None)
            self.assertIn("2 (1 approved, 1 concern) by Ana, Ben", lines[0])
            self.assertEqual(self.R.import_files(root, [dl], log=lambda *a: None), 0)   # the same file again: nothing new
            self.assertFalse(os.path.exists(os.path.join(root, "reviews")))           # one file: reviews.js
            js = open(os.path.join(root, "reviews.js")).read()
            self.assertTrue(js.startswith("window.SW_REVIEWS = "))
            self.assertEqual(len(self.R.read_file(os.path.join(root, "reviews.js"))), 2)
            # a reviews.js downloaded from a page (the campaign's file + a new review) merges in; a deletion wins
            gone = dict(r1, deleted=True, updated="zz")
            dl2 = os.path.join(d, "reviews.js")
            open(dl2, "w").write(self.R.store_text("camp@x", [gone, dict(r2, id="c", created="zz", updated="zz")]))
            self.assertEqual(self.R.import_files(root, [dl2], log=lambda *a: None), 2)
            self.assertEqual(sorted(r["id"] for r in self.R.live(self.R.load(root))), ["b", "c"])
            with open(os.path.join(root, "reviews.csv")) as fh:
                self.assertEqual(len(fh.read().strip().splitlines()), 3)
            with self.assertRaises(ValueError):
                self.R.new_review(root, "Ana", "maybe", "", {})

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.camp(d)
            r = subprocess.run([sys.executable, os.path.join(SW, "commissioning", "reviews.py"), root, "--add",
                                "--reviewer", "Cy", "--status", "rejected", "--module", "DM03", "--ext", "EXT1",
                                "--comment", "dead amplifier"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("DM03", r.stdout)
            r = subprocess.run([sys.executable, CMD, "--campaign", root, "--no-review-helper"], capture_output=True, text=True)   # no INPUT
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("1 rejected", r.stdout)
            self.assertTrue(os.path.exists(os.path.join(root, "review_server.py")))   # travels with the folder
            r = subprocess.run([sys.executable, CMD, "--campaign", os.path.join(d, "nothing")], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not a campaign folder", r.stderr)


class ReviewServer(unittest.TestCase):
    """review_server.py: pages served, reviews posted by a page saved at once; other sites refused."""

    @staticmethod
    def R_read(root):
        sys.path.insert(0, os.path.join(SW, "commissioning"))
        import reviews
        return reviews.read_file(os.path.join(root, "reviews.js"))

    def test_post(self):
        import socket
        import time
        import urllib.request
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "camp")
            os.makedirs(root)
            json.dump(dict(id="camp@x", inputs={}, runs=[]), open(os.path.join(root, "campaign.json"), "w"))
            open(os.path.join(root, "index.html"), "w").write("<html>ok</html>")
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.close()
            pr = subprocess.Popen([sys.executable, os.path.join(SW, "commissioning", "reviews.py"), root, "--serve",
                                   "--port", str(port), "--no-browser"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                url = f"http://127.0.0.1:{port}"
                for _ in range(50):
                    try:
                        urllib.request.urlopen(url + "/index.html")
                        break
                    except OSError:
                        time.sleep(0.1)
                self.assertIn(b"ok", urllib.request.urlopen(url + "/index.html").read())
                rev = dict(id="r1", campaign="camp@x", created="t", updated="t", reviewer="Ana", status="approved",
                           comment="fine", target=dict(tool="campaign", module="DM01", ext="EXT1"))
                body = json.dumps(dict(reviewer="Ana", reviews=[rev])).encode()
                bad = urllib.request.Request(url + "/api/reviews", data=body, headers={"Content-Type": "text/plain"})
                with self.assertRaises(urllib.error.HTTPError):          # not from a page (no header): refused
                    urllib.request.urlopen(bad)
                ok = urllib.request.Request(url + "/api/reviews", data=body,
                                            headers={"Content-Type": "application/json", "X-SW-Reviews": "1"})
                j = json.loads(urllib.request.urlopen(ok).read())
                self.assertEqual([r["id"] for r in j["reviews"]], ["r1"])
                self.assertIn('"r1"', open(os.path.join(root, "reviews.js")).read())
                urllib.request.urlopen(urllib.request.Request(url + "/api/reviews", data=json.dumps(dict(reviews=[dict(
                    rev, id="r2")])).encode(), headers={"Content-Type": "application/json", "X-SW-Reviews": "1"}))
                self.assertEqual(sorted(r["id"] for r in self.R_read(root)), ["r1", "r2"])   # both in the one file
                self.assertFalse(os.path.exists(os.path.join(root, "reviews")))
                j = json.loads(urllib.request.urlopen(url + "/api/reviews").read())
                self.assertTrue(j["server"])
                # a page opened by double-click (origin null): only with the token of review_server_info.js
                info = open(os.path.join(root, "review_server_info.js")).read()
                tok = json.loads(info.split("=", 1)[1].strip().rstrip(";"))["token"]
                hdr = {"Content-Type": "application/json", "X-SW-Reviews": "1", "Origin": "null"}
                body3 = json.dumps(dict(reviews=[dict(rev, id="r3")])).encode()
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(urllib.request.Request(url + "/api/reviews", data=body3, headers=hdr))
                r = urllib.request.urlopen(urllib.request.Request(url + "/api/reviews", data=body3,
                                                                  headers=dict(hdr, **{"X-SW-Token": tok})))
                self.assertEqual(r.headers.get("Access-Control-Allow-Origin"), "null")
                with self.assertRaises(urllib.error.HTTPError):      # the token file itself is not served
                    urllib.request.urlopen(url + "/review_server_info.js")
                self.assertTrue(os.path.exists(os.path.join(root, "review_server.py")))
            finally:
                pr.terminate()
                pr.communicate(timeout=10)
            self.assertFalse(os.path.exists(os.path.join(root, "review_server_info.js")))   # removed when it stops


class ReviewHelper(unittest.TestCase):
    """run_CICERO starts the review helper in the background once; a second start finds it running."""

    def test_helper(self):
        import signal
        sys.path.insert(0, os.path.join(SW, "commissioning"))
        import reviews as R
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "camp")
            os.makedirs(root)
            json.dump(dict(id="camp@h", inputs={}, runs=[]), open(os.path.join(root, "campaign.json"), "w"))
            url = R.ensure_helper(root, port=8890, log=lambda *a: None)
            try:
                self.assertTrue(url and url.startswith("http://127.0.0.1:"))
                self.assertEqual(R.ensure_helper(root, port=8890, log=lambda *a: None), url)   # reused
                self.assertEqual(R.helper_url(root), url)
            finally:
                info = open(os.path.join(root, R.INFO)).read()
                os.kill(json.loads(info.split("=", 1)[1].strip().rstrip(";"))["pid"], signal.SIGTERM)
            import time
            for _ in range(30):
                if not os.path.exists(os.path.join(root, R.INFO)):
                    break
                time.sleep(0.1)
            self.assertIsNone(R.helper_url(root))



class Histograms(unittest.TestCase):
    """commissioning/histograms.py (--hist): range parsing, comb-aligned and Knuth binning."""

    @classmethod
    def setUpClass(cls):
        p = os.path.join(SW, "commissioning")
        if p not in sys.path:
            sys.path.insert(0, p)
        import histograms
        cls.H = histograms

    def test_parse(self):
        sp = self.H.parse_spec("pixels:-1:5")
        self.assertEqual((sp["kind"], sp["lo"], sp["hi"], sp["unit"]), ("pixels", -1.0, 5.0, "e-"))
        self.assertEqual(self.H.parse_spec("clusters:5:7")["unit"], "keV")
        for bad in ("pixels:5:1", "photons:0:1", "pixels:0"):
            with self.assertRaises(ValueError):
                self.H.parse_spec(bad)

    def test_comb_bins_centre_the_electron_peaks(self):
        import numpy as np
        rng = np.random.default_rng(1)
        x = rng.poisson(0.4, 400000) + rng.normal(0, 0.15, 400000)        # resolved peaks, noise 0.15 e-
        h = self.H.histogram(x, self.H.parse_spec("pixels:-1:4"), resolved=True)
        self.assertEqual(h["method"], "comb")
        self.assertEqual(h["range"], [-1.5, 4.5])                           # widened to the half-integers
        k = h["bins_per_unit"]
        self.assertGreater(k, 1)                                            # resolves the peak shapes
        self.assertEqual(k % 2, 1)
        edges = np.array(h["edges"])
        self.assertTrue(np.allclose((edges + 0.5) * k, np.round((edges + 0.5) * k)))
        centres = (edges[:-1] + edges[1:]) / 2
        for n in range(-1, 5):                                              # a bin centred on every whole electron
            self.assertTrue(np.any(np.isclose(centres, n)), n)
        self.assertEqual(h["n"], int(np.sum((x >= -1.5) & (x <= 4.5))))

    def test_knuth_picks_a_sensible_number_of_bins(self):
        import numpy as np
        rng = np.random.default_rng(2)
        flat = self.H.histogram(rng.uniform(0, 10, 20000), self.H.parse_spec("clusters:0:10"))
        peak = self.H.histogram(rng.normal(5.9, 0.06, 20000), self.H.parse_spec("clusters:5:7"))
        self.assertEqual(flat["method"], "knuth")
        self.assertLessEqual(flat["bins"], 10)                               # a flat density needs few bins
        self.assertLessEqual(peak["width"], 0.03)                            # a narrow line needs bins well below sigma
        self.assertGreaterEqual(peak["width"], 0.002)

    def test_outputs(self):
        import numpy as np
        rng = np.random.default_rng(3)
        sp = self.H.parse_spec("clusters:5:7")
        it = dict(self.H.histogram(rng.normal(5.9, 0.1, 5000), sp), spec=sp["tag"], image="img", ext="EXT1")
        with tempfile.TemporaryDirectory() as d:
            lines = self.H.write_all(d, [it], [sp])
            self.assertTrue(lines[0].startswith("histograms (--hist): 1"))
            for ext in (".csv", ".png"):
                self.assertTrue(os.path.isfile(os.path.join(d, "img_EXT1_clusters_5-7" + ext)))
            rows = open(os.path.join(d, "img_EXT1_clusters_5-7.csv")).read().splitlines()
            self.assertTrue(rows[1].startswith("# binning: knuth"))
            self.assertEqual(sum(int(r.split(",")[2]) for r in rows[3:]), it["n"])
            self.assertFalse(os.path.exists(os.path.join(d, "index.html")))          # shown on the site pages



def _l1_file(path, ped, sig, ncol, n=150):
    """a level-1 file (decode_l1 layout) from per-skip pedestal / signal window MEANS (pixels x skips)"""
    import numpy as np
    sys.path.insert(0, os.path.join(SW, "commissioning", "raw_levels"))
    import decode_l1 as L1
    npx, nskip = ped.shape
    words = [L1.START, 0xC2555359, 0xE0B503E8]
    for r in range(npx // ncol):
        words.append(L1.LINE)
        for c in range(ncol):
            P = np.round(ped[r * ncol + c] * n).astype(np.int64)
            S = np.round(sig[r * ncol + c] * n).astype(np.int64)
            px = np.zeros(4 * nskip + 2 + L1.TRAILER, dtype=np.int64)
            px[0:4 * nskip:4] = 0x50000000 | n
            px[1:4 * nskip:4] = P & 0x7FFFFFFF
            px[2:4 * nskip:4] = 0x58000000 | n
            px[3:4 * nskip:4] = S & 0x7FFFFFFF
            px[4 * nskip] = 0x50000000 | n
            tot = int((S - P).sum())
            px[4 * nskip + 2] = 0x70000000 | (n * nskip & 0xFFFFF)
            px[4 * nskip + 3] = (tot >> 31) & 0x7FFFFFFF
            px[4 * nskip + 4] = tot & 0x7FFFFFFF
            px[-1] = L1.EPIX
            words.extend(px.tolist())
    np.asarray(words, dtype=np.uint64).astype(">u4").tofile(path)


class Level1(unittest.TestCase):
    """raw_data: resetless readout (--l1-cds cts) and the skip-variance curve (NDCMPRE)."""

    @classmethod
    def setUpClass(cls):
        for d in ("commissioning", "engine", "clustering"):
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)
        import raw_data
        cls.RD = raw_data

    def test_cts_removes_a_ramping_baseline(self):
        import numpy as np
        rng = np.random.default_rng(4)
        npx, nsk, ncol = 40, 30, 10
        q = rng.integers(0, 4, npx) * 10.0                     # true charge per pixel [ADU]
        # resetless: the baseline ramps down within each pixel (P_k, S_k, P_k+1 in time order), steeper per pixel
        slope = rng.uniform(5, 40, npx)[:, None]
        t = np.arange(nsk)[None, :]
        base = 1e5 - slope * (2 * t)
        ped, sig = base, base - slope - q[:, None]             # S_k half-way between P_k and P_k+1, minus the charge
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "img_4x10x30_1x1_L1_101_x.RJ45ADCDATA0")
            _l1_file(f, ped, sig, ncol)
            std, *_ = self.RD.l1_skip_means(f, ncol, nsk, 0, [nsk], "standard")
            cts, *_ = self.RD.l1_skip_means(f, ncol, nsk, 0, [nsk], "cts")
        truth = q.reshape(-1, ncol)
        self.assertGreater(np.abs(std[nsk] - truth).mean(), 5.0)          # standard CDS: biased by the ramp
        self.assertLess(np.abs(cts[nsk] - truth).max(), 0.05)              # CTS: the ramp cancels

    def test_auto_picks_cts_on_a_resetless_ramp(self):
        import numpy as np
        rng = np.random.default_rng(8)
        npx, nsk, ncol = 60, 40, 10
        t = np.arange(2 * nsk + 1)[None, :]                       # P0 S0 P1 S1 ... in time order
        base = 1e5 - 3000 * (1 - np.exp(-t / rng.uniform(15, 40, (npx, 1))))   # the output ramps down, no reset
        base = base + rng.normal(0, 1.0, base.shape)              # white noise per sample
        ped, sig = base[:, 0:2 * nsk:2], base[:, 1:2 * nsk:2] - 20.0
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "img_6x10x40_1x1_L1_101_x.RJ45ADCDATA0")
            _l1_file(f, ped, sig, ncol)
            mode, s1 = self.RD.choose_cds(f, ncol, nsk, 0)
        self.assertEqual(mode, "cts")
        self.assertLess(s1["cts"], 0.5 * s1["standard"])

    def test_skip_variance_finds_the_transient(self):
        import numpy as np
        rng = np.random.default_rng(5)
        npx, nsk, ncol = 200, 60, 20
        noise = rng.normal(0, 2.0, (npx, nsk))
        noise[:, :4] += rng.normal(0, 6.0, (npx, 4))           # the first 4 skips are noisier (a transient)
        base = np.full((npx, nsk), 1e5)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "img_10x20x60_1x1_L1_101_x.RJ45ADCDATA0")
            _l1_file(f, base, base - 50 - noise, ncol)
            _, _, _, D = self.RD.l1_skip_means(f, ncol, nsk, 0, [nsk])
        dg = self.RD.l1_diagnostics(D, 0, nsk)
        self.assertIn(dg["suggested_ndcmpre"], (5, 7))
        self.assertAlmostEqual(dg["skip_variance"]["10"], 4.0, delta=0.4)


class Studies(unittest.TestCase):
    """the commissioning studies' calculations (illumination, scan, correlated_noise, ccd_metrics)."""

    @classmethod
    def setUpClass(cls):
        for d in ("commissioning", "engine", "clustering"):
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)

    def test_ptc_gain(self):
        import numpy as np
        import illumination as IL
        g, noise = 1.3, 2.0
        rng = np.random.default_rng(6)
        pts = []
        for e in (200, 500, 1000, 2000):                        # electrons per pixel at four LED levels
            x = g * rng.poisson(e, 4000) + rng.normal(0, noise, 4000)
            pts.append((x.mean(), x.var(ddof=1)))
        r = IL.ptc(pts, noise)
        self.assertAlmostEqual(r["gain_median"], g, delta=0.05)
        self.assertAlmostEqual(r["gain_fit"], g, delta=0.1)

    def test_scan_keys_and_groups(self):
        import scan as SC
        import correlated_noise as CN
        ims = [dict(stem=f"i{k}", meta=dict(VCLK=k, DATEINI="2026-12-14T10:00:00", NCOL=640, NROW=480, NAME=f"x{k}"))
               for k in range(3)]
        self.assertIn("VCLK", SC.keys_auto(ims))
        self.assertNotIn("DATEINI", SC.keys_auto(ims))
        g = CN.groups(ims)
        self.assertEqual(len(g[0]), 3)                           # one synchro group of the three, then each alone
        self.assertEqual(len(g), 4)

    def test_deferred_charge(self):
        import numpy as np
        import ccd_metrics as CM
        rng = np.random.default_rng(7)
        q = rng.normal(0, 0.1, (200, 300))
        rs, cs = rng.integers(2, 198, 300), rng.integers(2, 298, 300)
        q[rs, cs] = 500.0
        q[rs, cs - 1] += 5.0                                     # 1 % deferred into the pixel read after (lower column)
        out = CM.deferred(q, 300)
        self.assertAlmostEqual(out["deferred_x"], 0.01, delta=0.002)
        self.assertAlmostEqual(out["deferred_y"], 0.0, delta=0.002)



class ArrayNoise(unittest.TestCase):
    """array_noise.py (--array-noise): its pieces, and a simulated array (sim_array.py) against what was put in."""

    @classmethod
    def setUpClass(cls):
        for d in ("commissioning", "engine", "clustering", os.path.join("commissioning", "raw_levels")):
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)

    def test_gain_fit_not_half(self):
        """the 0 / 1 / 2 e- likelihood fit finds the gain, not half of it, also with a tail of negative pixels"""
        import numpy as np
        import array_noise as AN
        rng = np.random.default_rng(4)
        g, s = 1.3, 0.2
        q = rng.poisson(0.01, 200000).astype(float)
        q[:1500] = -rng.uniform(0.1, 3, 1500)                 # negative crosstalk into this CCD
        v = g * (q + rng.normal(0, s, q.size))
        mu, sig = AN.zero_peak(v)
        self.assertAlmostEqual(sig / g, s, delta=0.01)
        self.assertAlmostEqual(AN.estimate_gain(v - mu, sig, 1.0), g, delta=0.02 * g)

    def test_crosstalk_bin_fit(self):
        """a line through the bin means; a bin moved by a chance coincidence is dropped"""
        import numpy as np
        import array_noise as AN
        c = -1e-3
        q = np.array([5, 18, 55, 170, 550, 1800, 5500, 18000, 50000], float)
        n = np.array([500, 400, 300, 200, 100, 50, 20, 8, 0], float)
        m = c * q
        m[6] += 3.0                                           # one bin off the line
        b = np.stack([n, n * m, n * (m * m + 0.04), np.zeros_like(n), n * q], 1)
        coef, err, used, dropped = AN.bin_fit(b)
        self.assertAlmostEqual(coef, c, delta=0.02 * abs(c))
        self.assertEqual(dropped, 1)

    def test_module_groups(self):
        """a group of half the array is a link above the array-wide level, not the level itself"""
        import numpy as np
        import array_noise as AN
        rng = np.random.default_rng(5)
        n = 20
        u = rng.uniform(0.2, 0.4, n)
        M = np.outer(u, u)
        M[:10, :10] += 0.05                                   # modules 0-9 share a crate
        mods = [str(101 + i) for i in range(n)]
        res, _ = AN.global_residual(M, 0.01)
        self.assertEqual(AN.groups_of(mods, res, 0.01), [mods[:10]])

    def test_simulated_array(self):
        """12 modules, 3 readouts (averaged and level 1): every injected effect found, nothing else"""
        import contextlib
        import io
        import array_noise as AN
        import sim_array as SA
        with tempfile.TemporaryDirectory() as d:
            sim, res = os.path.join(d, "sim"), os.path.join(d, "res")
            with contextlib.redirect_stdout(io.StringIO()):
                SA.simulate(sim, n_mod=12, n_readouts=3, seed=3, rows=120, active=400, overscan=40, l1_rows=8,
                            l1_active=72, l1_skips=64)
                avg, l1 = AN.find_inputs([sim])
                AN.run(res, avg, l1, log=lambda *a: None)
            for item, ok, detail in SA.check(sim, res):
                if item.startswith("gains"):                  # small images: few 1 e- pixels per CCD
                    self.assertIn("median 0.00", detail)
                else:
                    self.assertTrue(ok, f"{item}: {detail}")


class DarkCurrentFits(unittest.TestCase):
    """native_pipeline.masked_dc_fit: the unmasked fit carries the events' charge, the masked one does not."""

    def test_masked_fit_removes_the_events(self):
        import numpy as np
        for d in ("engine", "clustering", "commissioning"):
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)
        import native_pipeline as NP
        rng = np.random.default_rng(9)
        g, lam, sig = 1.3, 0.05, 0.15
        q = rng.poisson(lam, (400, 600)).astype(float)
        ev = np.zeros(q.shape, bool)
        for r, c in zip(rng.integers(5, 395, 1500), rng.integers(5, 595, 1500)):  # events' faint tails: 3x3 of 1-2 e-
            blob = rng.integers(1, 3, (3, 3))
            q[r - 1:r + 2, c - 1:c + 2] += blob
            ev[r - 1:r + 2, c - 1:c + 2] = True
        ps = (q + rng.normal(0, sig, q.shape)) * g
        active = np.ones(q.shape, bool)
        s = dict(rows_to_mask=[], cols_to_mask=[], x_min=-0.5 * g, x_max=1.5 * g, binning_size=0.01 * g, n_peaks=3,
                 mu_min=-0.2 * g, mu_max=0.2 * g, sigma_min=0.05 * g, sigma_max=0.5 * g, dc_min=1e-4 * g, dc_max=2.0 * g,
                 gain_min=0.8 * g, gain_max=1.2 * g)
        fit = NP.fit_dark_current(ps, active, s, dict(gain=g, sigma=sig * g, lam=lam), gain_fixed=g)
        rows, cols = np.nonzero(ev)
        m = NP.masked_dc_fit(ps, ps / g, active, fit, g, (rows, cols), "test")
        unmasked = fit["lam"][0] / g
        self.assertGreater(unmasked, lam * 1.3)                    # the events' 1-2 e- pixels inflate it
        self.assertAlmostEqual(m["dc_e"], lam, delta=0.004)        # masked: back to the true dark current
        m2 = NP.masked_dc_fit(ps, ps / g, active, fit, g, None, None)   # no clusters: pixels above 3 e- + halo
        self.assertLess(m2["dc_e"], unmasked)


class Phases(unittest.TestCase):
    """--phase N sets that phase's options, never over options given on the command line."""

    def test_phase_presets(self):
        import argparse
        import importlib.machinery
        import importlib.util
        loader = importlib.machinery.SourceFileLoader("run_cicero_mod", CMD)
        spec = importlib.util.spec_from_loader("run_cicero_mod", loader)
        RC = importlib.util.module_from_spec(spec)
        loader.exec_module(RC)
        a = argparse.Namespace(phase=1, packet=False, tracks=None, correlated_noise=False, array_noise=False,
                               skip_variance=False, scan="time")
        line = RC.apply_phase(a, ["x.txt", "--phase", "1", "--scan", "time"])
        # --array-noise is no longer part of the phase-1 preset (only when given)
        self.assertEqual((a.tracks, a.correlated_noise, a.array_noise, a.skip_variance, a.scan), (8, True, False, True, "time"))
        self.assertIn("--tracks 8", line)
        b = argparse.Namespace(phase=2, packet=True, dc_series=False, scan=None)
        RC.apply_phase(b, ["x.txt", "--phase", "2", "--packet"])
        self.assertFalse(b.dc_series)                              # not with --packet



class SitePages(unittest.TestCase):
    """site_pages (home / module / phase / image pages) and image_view (the viewer's pictures)."""

    @classmethod
    def setUpClass(cls):
        for d in ("commissioning", "engine", "clustering"):
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)

    def test_datasets_by_setting_and_time(self):
        import datetime as dt
        import site_pages as SP
        t = dt.datetime(2026, 12, 14, 10)
        p1 = dict(nrow=480, ncol=1280, npbin=1, nsbin=1, ndcm=500, exposure=500.0, readout=1000.0)
        p2 = dict(p1, npbin=10)
        mk = lambda i, h, p: dict(stem=f"i{i}", t=t + dt.timedelta(hours=h), t_end=t + dt.timedelta(hours=h + 0.3), params=p)
        ims = [mk(1, 0, p1), mk(2, 1, p1), mk(3, 2, p2), mk(4, 30, p1), mk(5, 31, p1)]
        d = SP.datasets(ims)
        self.assertEqual([len(x["images"]) for x in d], [2, 1, 2])          # setting change, then a gap > 12 h
        self.assertIn("bin 10×1", d[1]["label"])
        self.assertTrue(d[0]["label"].startswith("14 Dec 2026 10:00 – 11:00 · 2 images"))
        self.assertNotIn("i1", d[0]["label"])                               # labelled by time and parameters only

    def test_pages_of_earlier_versions_removed(self):
        import site_campaign as SC
        with tempfile.TemporaryDirectory() as d:
            for p in ("overview.html", "tracks/index.html", "legacy/overview.html", "tracks/widths_a.png"):
                os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
                open(os.path.join(d, p), "w").write("x")
            self.assertEqual(SC.remove_old(d), 3)
            self.assertEqual(sorted(os.listdir(d)), ["tracks"])
            self.assertEqual(os.listdir(os.path.join(d, "tracks")), ["widths_a.png"])   # the study's plots stay
            self.assertEqual(SC.remove_old(d), 0)

    def test_traces_section(self):
        """Traces / PSD traces (packet rows) per phase: numbers per extension and the trace / spectrum page."""
        import site_pages as SP
        rows = [dict(module="DM22", ext="EXT1", ccd="CCD_D", phase=1, verdict="warn", values={"psd_sigma_adu": 41.4, "traces": 1},
                     reasons=[["warn", "trace", "trace t.RJ45: quality off", "trace quality"]], links=[["module page", "A.html"]]),
                dict(module="DM22", ext="EXT2", ccd="CCD_E", phase=2, verdict="pass", values={"psd_sigma_adu": 7.0},
                     reasons=[], links=[["module page", "phase2/A.html"]])]
        h = SP.packet_html("../", rows, 1)
        self.assertIn("41.4", h)
        self.assertIn("../packet/A.html", h)
        self.assertIn("trace t.RJ45: quality off", h)
        self.assertNotIn("EXT2", h)                                       # Phase 2's trace is on Phase 2
        self.assertIn("../packet/phase2/A.html", SP.packet_html("../", rows, 2))
        self.assertIn("<th>phase</th>", SP.packet_html("../", rows))      # Noise tab: every phase
        self.assertEqual(SP.packet_html("../", rows, 3), "")

    def test_viewer_png_and_lut(self):
        import numpy as np
        import zlib, struct
        import image_view as IV
        a = (np.arange(256, dtype=np.uint8)[None, :] * np.ones((3, 1), np.uint8))
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "x.png")
            IV.png_gray8(f, a)
            b = open(f, "rb").read()
        self.assertEqual(b[:8], b"\x89PNG\r\n\x1a\n")
        w, h = struct.unpack(">II", b[16:24])
        self.assertEqual((w, h), (256, 3))
        i = b.index(b"IDAT")
        n = struct.unpack(">I", b[i - 4:i])[0]
        raw = zlib.decompress(b[i + 4:i + 4 + n])
        self.assertEqual(raw[1:257], bytes(range(256)))                     # filter byte, then the row

    def test_number_format(self):
        import site_pages as SP
        self.assertEqual(SP.f(935.0), "935")
        self.assertEqual(SP.f(0.0861234), "0.0861")
        self.assertEqual(SP.f(None), "–")
        self.assertEqual(SP.f(2.5e-5), "2.50e-05")


class GeometryFromData(unittest.TestCase):
    """autoconfig.geometry_from_data: active columns from where the charge stops, for headers without them"""

    @staticmethod
    def _image(nrow=300, npre=8, nact=150, novr=16, nev=60, dc=0.02, gain=10.0, noise=0.2, seed=3):
        import numpy as np
        rng = np.random.default_rng(seed)
        e = np.zeros((nrow, nact))
        e += rng.poisson(dc, e.shape)
        for _ in range(nev):                                 # 5x5 blobs of charge, anywhere in the active region
            r, c = rng.integers(0, nrow - 5), rng.integers(0, nact - 5)
            e[r:r + 5, c:c + 5] += rng.integers(1, 30, (5, 5))
        full = np.zeros((nrow, npre + nact + novr))
        full[:, npre:npre + nact] = e
        return 1000.0 + gain * full + rng.normal(0, gain * noise, full.shape)

    @staticmethod
    def _hdul(datas):
        from astropy.io import fits
        return fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(d) for d in datas])

    def setUp(self):
        sys.path.insert(0, os.path.join(SW, "engine"))
        import autoconfig_panaSKImg
        self.A = autoconfig_panaSKImg

    def test_edges_found(self):
        hd = self._hdul([self._image(seed=s) for s in range(4)])
        g = self.A.geometry_from_data(hd, 174)
        self.assertEqual(g["first_overscan_col"], 158, g["note"])
        self.assertEqual(g["first_active_col"], 8, g["note"])

    def test_geometry_uses_data_without_header_keys(self):
        hd = self._hdul([self._image(seed=s) for s in range(4)])
        img = json.loads(self.A.REFERENCE_JSON)["input"]["image"]
        args = self.A.parse_args(["x", "-o", os.devnull])
        _, cfg, ncol, _ = self.A.geometry(hd[0].header, hd, img, args)
        self.assertEqual((cfg["geometry_source"], cfg["n_cols_prescan"], cfg["ccd_cols"]), ("data", 8, 158))
        args = self.A.parse_args(["x", "-o", os.devnull, "--ccd-cols", "100"])
        _, cfg, _, _ = self.A.geometry(hd[0].header, hd, img, args)   # --ccd-cols still wins
        self.assertEqual((cfg["geometry_source"], cfg["ccd_cols"]), ("--ccd-cols", 100))

    def test_too_little_charge_keeps_reference(self):
        hd = self._hdul([self._image(nrow=16, nev=1, dc=0.001, seed=s) for s in range(4)])
        g = self.A.geometry_from_data(hd, 174)
        self.assertIsNone(g["first_overscan_col"], g["note"])

    def test_raw_width_not_used(self):
        hd = self._hdul([self._image()])
        g = self.A.geometry_from_data(hd, 50)                # width != NCOL: a skip-resolved file, not looked at
        self.assertIsNone(g["first_overscan_col"])


class GainPriorInCharacterisation(unittest.TestCase):
    """--gain is the prior of the characterisation too (else a 10 ADU/e- CCD is called unresolved with the 1.31
    reference prior and gets the threshold clusterer)"""

    def test_gain_reaches_autoconfig(self):
        sys.path.insert(0, os.path.join(SW, "engine"))
        import characterise as CH
        seen = []
        orig = CH.characterise
        CH.characterise = lambda p, out_dir, autoconfig_args, exts, skip_start: seen.append(list(autoconfig_args)) or {}
        try:
            CH.characterise_many(["a.fits"], None, gain="10")
            CH.characterise_many(["a.fits"], None, gain="EXT1=10,EXT2=10.7")
            CH.characterise_many(["a.fits"], None, gain="10", autoconfig_args=["--gain", "9"])
            CH.characterise_many(["a.fits"], None)
        finally:
            CH.characterise = orig
        self.assertEqual(seen[0], ["--gain", "10.0"])
        self.assertEqual(seen[1], ["--gain", "EXT1=10.0,EXT2=10.7"])
        self.assertEqual(seen[2], ["--gain", "9"])                     # explicit autoconfig --gain wins
        self.assertEqual(seen[3], [])


class FastPathsIdentical(unittest.TestCase):
    """The A_GMX / Bayes speed-ups (2026-12-02) give the same bits as the code they replace."""

    def setUp(self):
        import numpy as np
        for d in ("engine", "clustering", "commissioning"):
            p = os.path.join(SW, d)
            if p not in sys.path:
                sys.path.insert(0, p)
        self.np = np

    def _image(self):
        """a small skipper image in e-: dark charge, read noise, a few X-rays and one elongated deposit"""
        np = self.np
        rng = np.random.default_rng(3)
        H, W = 60, 90
        Q = rng.poisson(0.05, (H, W)) + rng.normal(0, 0.15, (H, W))
        yy, xx = np.mgrid[0:H, 0:W]
        for y0, x0, A, s in ((15, 20, 1600, 0.6), (17, 23, 400, 1.2), (40, 60, 1600, 0.3), (45, 30, 90, 0.8)):
            Q += A * np.exp(-0.5 * ((yy - y0) ** 2 + (xx - x0) ** 2) / s ** 2) / (2 * np.pi * s * s)
        Q += 30 * np.exp(-0.5 * ((yy - 30 - 0.4 * (xx - 50)) ** 2) / 0.5 ** 2) * ((xx > 50) & (xx < 75))
        return Q, np.ones((H, W), bool)

    def test_exact_numba_matches_numpy_and_scipy(self):
        np = self.np
        import exact_numba as XN
        from scipy.special import ndtr
        rng = np.random.default_rng(1)
        if XN.NDTR_FMA is not None:
            x = np.r_[rng.normal(0, 3, 200000), np.linspace(-40, 40, 20001)]
            self.assertTrue(np.array_equal(XN._ndtr_vec(x, XN.NDTR_FMA), ndtr(x)))
        if XN.INTERP_FMA is not None:
            xp = np.sort(rng.random(300)); fp = rng.random(300); x = rng.uniform(-0.1, 1.1, 100000)
            self.assertTrue(np.array_equal(XN._interp_vec(x, xp, fp, XN.INTERP_FMA), np.interp(x, xp, fp)))

    def test_em_and_evaluate(self):
        np = self.np
        import gmx as GX
        if not GX.EM_NUMBA:
            self.skipTest("numba not installed")
        Q, valid = self._image()
        R = Q - 0.05; Rp = np.clip(R, 0, None); eps = np.full(Q.shape, 0.2)
        mix = GX.Mix([1500, 350, 1500, 80, 60, 60], [[15, 20], [17, 23], [40, 60], [45, 30], [34, 60], [38, 70]],
                     [[0.4, 0.4, 0.0], [1.4, 1.4, 0.0], [0.1, 0.1, 0.0], [0.6, 0.6, 0.0], [0.3, 2.0, 0.6], [0.3, 2.0, 0.6]])
        for kw in (dict(), dict(iso=True), dict(fix_shape=True)):
            a = GX.em_numba(mix, Rp, eps, valid, 12, **kw)
            b = GX.em(mix, Rp, eps, valid, 12, **kw)
            for x, y in ((a.A, b.A), (a.mu, b.mu), (a.S, b.S)):
                self.assertTrue(np.array_equal(x, y), kw)
        fit = GX.em(mix, Rp, eps, valid, 12)
        for x, y in zip(GX._evaluate_py(fit, Q.shape, valid), GX.evaluate(fit, Q.shape, valid)):
            self.assertTrue(np.array_equal(x, y))

    def test_null_logp_and_table(self):
        np = self.np
        import gmx as GX
        from scipy import stats
        rng = np.random.default_rng(2)
        lam = rng.uniform(1e-4, 2.0, 5000); s = rng.uniform(0.05, 0.4, 5000)
        for j in (1, 2, 3, 4, 7):
            n = np.full(lam.size, float(j)); tot = np.zeros(lam.size)
            for d in range(-3, 4):          # the formula with the scipy distribution objects (before 2026-12-02)
                k = n + d
                pk = np.where(k >= 0, stats.poisson.pmf(np.maximum(k, 0), lam), 0.0)
                tot += pk * (stats.norm.cdf((n + 0.5 - k) / s) - stats.norm.cdf((n - 0.5 - k) / s))
            ref = np.log(np.maximum(tot, 1e-300))
            self.assertTrue(np.array_equal(GX.pix_null_logp(n, lam, s), ref), j)
        self.assertTrue(np.array_equal(GX.null_logp_table(lam, s, 4),
                                       np.stack([GX.pix_null_logp(np.full(lam.size, float(j)), lam, s) for j in (1, 2, 3, 4)])))

    def test_components_match_scipy(self):
        np = self.np
        import crowded_shapes as CS
        from scipy.sparse.csgraph import connected_components
        rng = np.random.default_rng(4)
        for _ in range(200):
            n = int(rng.integers(2, 25))
            a = np.triu(rng.random((n, n)) < 0.12, 1)
            nc, lab = CS._components(a)
            nc2, lab2 = connected_components(a, directed=False)
            self.assertEqual(nc, nc2)
            self.assertTrue(np.array_equal(lab, lab2))

    def test_clustering_with_and_without_shortcuts(self):
        """general_cluster(mix_only=True) gives the first pass's clouds; crowded mode with it = the full first pass"""
        np = self.np
        import gmx as GX
        Q, valid = self._image()
        full, inf = GX.general_cluster(Q, valid, return_info=True, split_crossings=True)
        _, inf2 = GX.general_cluster(Q, valid, return_info=True, split_crossings=True, mix_only=True)
        for x, y in ((inf["mix"].A, inf2["mix"].A), (inf["mix"].mu, inf2["mix"].mu), (inf["mix"].S, inf2["mix"].S)):
            self.assertTrue(np.array_equal(x, y))
        self.assertGreater(len(full), 2)

    def test_bayes_cache(self):
        """finder.nbhd_logJ with NB_CACHE (prepare_run -> apply): the same values, from the cache"""
        np = self.np
        import finder as FD
        rr = np.array([0, 0, 1, 2]); cc = np.array([0, 1, 1, 1])
        LG = np.log(np.random.default_rng(5).uniform(0.1, 2.0, (4, FD.KCAP + 4)))
        wsig = FD.sigma_prior("physics")
        a = FD.nbhd_logJ(rr, cc, LG, 8, FD.SIG_NODES, wsig)
        FD.NB_CACHE = {}
        try:
            b = FD.nbhd_logJ(rr, cc, LG, 8, FD.SIG_NODES, wsig)
            c = FD.nbhd_logJ(rr, cc, LG, 8, FD.SIG_NODES, wsig)
            self.assertEqual(len(FD.NB_CACHE), 1)
        finally:
            FD.NB_CACHE = None
        for x, y, z in zip(a, b, c):
            self.assertTrue(np.array_equal(x, y, equal_nan=True) and np.array_equal(x, z, equal_nan=True))


if __name__ == "__main__":
    unittest.main()
