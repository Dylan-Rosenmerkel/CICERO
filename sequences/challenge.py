"""Blind injection challenge on a real store: hidden 32Si and surface 210Pb rates are added (true decay times, series
started before the data so daughters of earlier decays appear as singles), the truth is sealed in a file, and the
analyst runs the search without knowing it. usage:
  python -m sequences.challenge make  STORE OUT_STORE SEAL.json [--seed S]
  python -m sequences.challenge score SEAL.json RESULTS_DIR"""
import json, os, sys
import numpy as np


def make(store_dir, out, seal, seed=None):
    from .store import Store
    from .simulate import build_library
    from .inject import inject_series
    from . import search as SR
    rng = np.random.default_rng(seed); st = Store.load(store_dir); lib = build_library()
    rates = dict(si32=float(rng.choice([0, 1, 1])*rng.uniform(20, 150)), pb210_surface=float(rng.choice([0, 1, 1])*rng.uniform(50, 400)))
    plat = {k: v for k, v in SR.plateau_per_ccd(st).items() if v}
    live_days = ((st.images.re.max()-st.images.rs.min())/86400)
    nccd = st.images.ccd.nunique(); geo = lib.geo
    n_si = rng.poisson(rates["si32"]*geo.mass_kg*nccd*(live_days+71))
    st, t1 = inject_series(st, [("Si32", None), ("P32", 14.268)], n_si, lib, rng, live_only=False, pre_days=71, plateau=plat)
    n_pb = rng.poisson(rates["pb210_surface"]*86400e-9*2*geo.area_cm2*nccd*(live_days+25))
    st, t2 = inject_series(st, [("Pb210", None), ("Bi210", 5.012)], n_pb, lib, rng, mode="surface", live_only=False, pre_days=25, plateau=plat)
    st.save(out)
    json.dump(dict(rates=rates, n_series=dict(si32=int(n_si), pb210_surface=int(n_pb)), units=dict(si32="per kg-day", pb210_surface="nBq/cm^2 per face"),
                   note="added on top of whatever the data contain"), open(seal, "w"), indent=1)
    print(f"challenge store -> {out}; truth sealed in {seal} (do not open before the analysis)")


def score(seal, results):
    s = json.load(open(seal)); r = json.load(open(os.path.join(results, "summary.json")))
    comps = {c["chain"]: c for c in r.get("joint", {}).get("components", [])}
    for ch, true in s["rates"].items():
        c = comps.get(ch) or r.get(ch, {})
        print(f"{ch}: injected {true:.1f} {s['units'][ch]}; measured {c.get('rate', float('nan')):.1f} (95% {c.get('rate_ci95')})")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[6]) if len(sys.argv) > 6 else None)
    else:
        score(sys.argv[2], sys.argv[3])
