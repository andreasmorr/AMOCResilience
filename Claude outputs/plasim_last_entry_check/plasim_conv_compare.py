"""Reproduce PlaSim ellipse-based convergence times (plasim_utils.jl) and compare
first-entry vs last-entry definitions. Read-only on the project data."""
import sys, json
from pathlib import Path
import numpy as np, netCDF4 as nc

ROOT = Path(sys.argv[1])
DATA = ROOT / "data" / "custom_readouts"
VARS = ["salt_na", "salt_trop"]
SIGMA = 4.0
FINAL_FRACTION = 0.1
EDGE_CUT = {"285ppm": 4, "360ppm": 60}
LEVELS = {"285ppm": (37, lambda i: f"plasimelancholia_285ppm_edgetrack_itx{i:03d}.etc.nc"),
          "360ppm": (38, lambda i: f"plasimelancholia_360ppm_edgetrack_iter{i:03d}.etc.nc")}

def read(f, v):
    with nc.Dataset(f) as d:
        return np.ma.filled(d[v][:].astype(float), np.nan), d[v].dimensions

def load_tracks(level):
    n, pat = LEVELS[level]
    trajs = []
    for i in range(n):
        f = DATA / pat(i)
        if not f.exists():
            print("missing", f); continue
        arrs = []
        for v in VARS:
            a, dims = read(f, v)
            assert dims == ("track", "time"), dims
            arrs.append(a)
        for tr in range(arrs[0].shape[0]):
            trajs.append(dict(file=i, track=tr, X=np.column_stack([a[tr] for a in arrs])))
    return trajs

def state_ts(f):
    return np.column_stack([read(f, v)[0] for v in VARS])

def maha2(X, mu, Cinv):
    d = X - mu
    return np.einsum("ij,jk,ik->i", d, Cinv, d)

def classify(trajs):
    finals = []
    for t in trajs:
        X = t["X"][~np.isnan(t["X"]).any(axis=1)]
        nf = max(1, round(FINAL_FRACTION * len(X)))
        finals.append(X[-nf:].mean(axis=0))
    finals = np.array(finals)
    thr = np.median(finals[:, 0])
    return np.where(finals[:, 0] > thr, 1, 2)  # on_is_low = false

def conv_times(X, edge_mu, Cedi, att_mu, Catti):
    inside_edge = maha2(X, edge_mu, Cedi) <= SIGMA**2      # NaN -> False
    inside_att = maha2(X, att_mu, Catti) <= SIGMA**2
    times = np.arange(1, len(X) + 1, dtype=float)
    idx = np.flatnonzero(inside_edge)
    if idx.size == 0:
        return np.nan, np.nan, dict(reason="never in edge ellipse")
    te = idx[-1]
    post = inside_att[te:]
    hits = np.flatnonzero(post)
    first = times[te + hits[0]] - times[te] if hits.size else np.nan
    # last entry: start of the final run of "inside" that lasts to the end of the record
    valid = ~np.isnan(X).any(axis=1)
    last_valid = np.flatnonzero(valid)[-1]
    if last_valid < te or not inside_att[last_valid]:
        last = np.nan
    else:
        k = last_valid
        while k - 1 >= te and inside_att[k - 1]:
            k -= 1
        last = times[k] - times[te]
    n_exits = int(np.sum(post[:-1] & ~post[1:])) if post.size > 1 else 0
    return first, last, dict(t_exit=float(times[te]), n_len=len(X), ends_inside=bool(inside_att[last_valid]),
                             n_exits_after_first_entry=n_exits, frac_inside_after_first=(float(post[hits[0]:].mean()) if hits.size else np.nan))

out = {}
for level in LEVELS:
    trajs = load_tracks(level)
    labels = classify(trajs)
    att = {1: np.nanmean(state_ts(DATA / f"plasimelancholia_{level}_on.etc.nc"), axis=0),
           2: np.nanmean(state_ts(DATA / f"plasimelancholia_{level}_of.etc.nc"), axis=0)}
    covs = {}
    for lbl, suf in [(1, "on"), (2, "of")]:
        ts = state_ts(DATA / f"plasimelancholia_{level}_{suf}.etc.nc")
        ts = ts[~np.isnan(ts).any(axis=1)]
        covs[lbl] = np.cov(ts.T)
    ed = state_ts(DATA / f"plasimelancholia_{level}_ed.etc.nc")[EDGE_CUT[level]:]
    ed = ed[~np.isnan(ed).any(axis=1)]
    edge_mu, edge_C = ed.mean(axis=0), np.cov(ed.T)
    Cedi = np.linalg.inv(edge_C)
    rows = []
    for t, lbl in zip(trajs, labels):
        f, l, info = conv_times(t["X"], edge_mu, Cedi, att[lbl], np.linalg.inv(covs[lbl]))
        rows.append(dict(level=level, file=t["file"], track=t["track"], state="on" if lbl == 1 else "off",
                         first_entry=f, last_entry=l, **info))
    out[level] = rows

json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)
for level, rows in out.items():
    for st in ["on", "off"]:
        r = [x for x in rows if x["state"] == st]
        fe = np.array([x["first_entry"] for x in r]); le = np.array([x["last_entry"] for x in r])
        print(f"{level} {st:3s} n={len(r)} | first: conv={np.sum(~np.isnan(fe))} mean={np.nanmean(fe):.3f} "
              f"median={np.nanmedian(fe):.1f} | last: conv={np.sum(~np.isnan(le))} mean={np.nanmean(le):.3f} median={np.nanmedian(le):.1f}")
