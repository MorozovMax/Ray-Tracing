
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def infer_meta(csv_path: Path, df: pd.DataFrame):
    """Infer grain (nm) and t_gamma (optional) from columns or filename."""
    name = csv_path.stem.lower()
    grain = None
    tgamma = None

    # Columns first
    for gcol in ["grain_nm","grain_diam_nm","grain","G_nm","grain_size_nm","grain_diameter_nm"]:
        if gcol in df.columns:
            v = pd.to_numeric(df[gcol], errors="coerce").dropna()
            if len(v) > 0:
                try:
                    grain = float(v.iloc[0])
                    break
                except Exception:
                    pass
    for tcol in ["t_gamma","tgamma","t","T_gamma","tGamma"]:
        if tcol in df.columns:
            v = pd.to_numeric(df[tcol], errors="coerce").dropna()
            if len(v) > 0:
                try:
                    tgamma = float(v.iloc[0])
                    break
                except Exception:
                    pass

    # Fallback: filename
    if grain is None:
        m = re.search(r"grain[_\- ]?(\d+(\.\d+)?)", name) or re.search(r"\bg(\d+(\.\d+)?)\b", name) or re.search(r"(\d+(\.\d+)?)\s*nm", name)
        if m:
            try:
                grain = float(m.group(1))
            except Exception:
                pass
    if tgamma is None:
        m = re.search(r"(?:^|[_\-])t(?:gamma)?[_=\- ]?(\d+(\.\d+)?)", name) or re.search(r"(?:^|[_\-])tg[_=\- ]?(\d+(\.\d+)?)", name)
        if m:
            try:
                tgamma = float(m.group(1))
            except Exception:
                pass
    return grain, tgamma

def collect_points(dumpdir: Path, pattern: str, grains_hint: list[float]|None):
    """Return DataFrame with columns: grain_nm, c_eq, kappa (summed)."""
    rows = []
    specs = sorted(dumpdir.glob(pattern))
    if not specs and (dumpdir / "spectral_last_run.csv").exists():
        specs = [dumpdir / "spectral_last_run.csv"]
    for csv in specs:
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        if "k_bin" not in df.columns:
            continue
        kbin = pd.to_numeric(df["k_bin"], errors="coerce").fillna(0.0).to_numpy()
        if not np.isfinite(kbin).any() or kbin.sum() <= 0:
            continue
        kappa = float(kbin.sum())
        teff_eff = None
        if "T_eff" in df.columns:
            teff = pd.to_numeric(df["T_eff"], errors="coerce").fillna(0.0).to_numpy()
            if np.isfinite(teff).any():
                teff_eff = float((kbin * teff).sum() / kbin.sum())
        grain, _tg = infer_meta(csv, df)
        if grain is None:
            # Try parent folder names like .../grain_10/ or .../g50/
            parent = csv.parent.name.lower()
            import re as _re
            m = _re.search(r"grain[_\- ]?(\d+(\.\d+)?)", parent) or _re.search(r"\bg(\d+(\.\d+)?)\b", parent) or _re.search(r"(\d+(\.\d+)?)\s*nm", parent)
            if m:
                try:
                    grain = float(m.group(1))
                except Exception:
                    pass
        # If still None and grains_hint is provided, assign by order
        if grain is None and grains_hint is not None:
            try:
                idx = specs.index(csv)
                if 0 <= idx < len(grains_hint):
                    grain = float(grains_hint[idx])
            except Exception:
                pass
        if grain is None:
            continue
        c_eq = None
        if teff_eff is not None and teff_eff > 0:
            c_eq = float((1.0 - teff_eff) / teff_eff)
        if c_eq is None or not np.isfinite(c_eq):
            continue
        rows.append({"grain_nm": grain, "c_eq": c_eq, "kappa": kappa})
    return pd.DataFrame(rows)

def make_grid(x, y, nx, ny, x_min=None, x_max=None, y_min=None, y_max=None):
    if x_min is None: x_min = float(np.min(x))
    if x_max is None: x_max = float(np.max(x))
    if y_min is None: y_min = float(np.min(y))
    if y_max is None: y_max = float(np.max(y))
    gx = np.linspace(x_min, x_max, nx)
    gy = np.linspace(y_min, y_max, ny)
    return gx, gy

def heatmap_plot(Z, gx, gy, out_png, title="Heatmap: κ(d, c_eq)", xlabel="c_eq = (1-T_eff_eff)/T_eff_eff", ylabel="Average grain diameter d (nm)"):
    fig = plt.figure(figsize=(7,5))
    ax = plt.gca()
    im = ax.imshow(Z, origin="lower", aspect="auto", extent=[gy.min(), gy.max(), gx.min(), gx.max()])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="κ (W/m·K)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

def build_bin_heatmap(x, y, z, gx, gy):
    """Fast rectangular binning with simple averaging inside each bin."""
    # Compute bin edges from centers
    if len(gx) < 2 or len(gy) < 2:
        raise ValueError("Grid must have at least 2 points along each axis")
    gx_edges = np.concatenate(([gx[0] - (gx[1]-gx[0])/2], (gx[:-1]+gx[1:])/2, [gx[-1] + (gx[-1]-gx[-2])/2]))
    gy_edges = np.concatenate(([gy[0] - (gy[1]-gy[0])/2], (gy[:-1]+gy[1:])/2, [gy[-1] + (gy[-1]-gy[-2])/2]))
    # Digitize
    ix = np.digitize(x, gx_edges) - 1
    iy = np.digitize(y, gy_edges) - 1
    Z = np.full((len(gx), len(gy)), np.nan, dtype=float)
    C = np.zeros((len(gx), len(gy)), dtype=int)
    S = np.zeros((len(gx), len(gy)), dtype=float)
    for xi, yi, zi in zip(ix, iy, z):
        if 0 <= xi < len(gx) and 0 <= yi < len(gy):
            C[xi, yi] += 1
            S[xi, yi] += zi
    mask = C > 0
    Z[mask] = S[mask] / C[mask]
    # Fill gaps via nearest-neighbor
    if np.isnan(Z).any():
        coords = np.array(np.nonzero(~np.isnan(Z))).T
        if coords.size > 0:
            for i in range(len(gx)):
                for j in range(len(gy)):
                    if np.isnan(Z[i,j]):
                        d = np.abs(coords - np.array([i,j]))
                        k = np.argmin(d.sum(axis=1))
                        Z[i,j] = Z[tuple(coords[k])]
    return Z

def build_idw_heatmap(x, y, z, gx, gy, power=2.0, eps=1e-12):
    """Smooth IDW interpolation over the grid."""
    Z = np.full((len(gx), len(gy)), np.nan, dtype=float)
    for i in range(len(gx)):
        dx = gx[i] - x
        for j in range(len(gy)):
            dy = gy[j] - y
            d2 = dx*dx + dy*dy + eps
            w = 1.0 / np.power(d2, power/2.0)
            Z[i, j] = np.sum(w * z) / np.sum(w)
    return Z

def main():
    ap = argparse.ArgumentParser(description="Build κ(d,c) heatmap from scattered single-run spectral CSVs.")
    ap.add_argument("--dumpdir", required=True, help="Directory with CSVs")
    ap.add_argument("--pattern", default="_spec_*.csv", help="Glob pattern for spectral CSVs (default: _spec_*.csv)")
    ap.add_argument("--grains", default=None, help="Comma-separated list of grain diameters (nm) to assign in order to matched files")
    ap.add_argument("--nx", type=int, default=40, help="Grid size along grain (d)")
    ap.add_argument("--ny", type=int, default=40, help="Grid size along c_eq")
    ap.add_argument("--method", choices=["bin","idw"], default="bin", help="Heatmap method: rectangular binning or IDW interpolation")
    ap.add_argument("--power", type=float, default=2.0, help="IDW power (if method=idw)")
    ap.add_argument("--x-min", type=float, default=None); ap.add_argument("--x-max", type=float, default=None)
    ap.add_argument("--y-min", type=float, default=None); ap.add_argument("--y-max", type=float, default=None)
    args = ap.parse_args()

    dumpdir = Path(args.dumpdir).resolve()
    grains_hint = [float(x) for x in args.grains.split(',')] if args.grains else None
    pts = collect_points(dumpdir, args.pattern, grains_hint)
    if pts.empty:
        raise SystemExit("No usable points found. Need _spec_*.csv with k_bin (+ T_eff) and detectable grain_nm.")

    x = pts["grain_nm"].to_numpy(dtype=float)
    y = pts["c_eq"].to_numpy(dtype=float)
    z = pts["kappa"].to_numpy(dtype=float)

    gx, gy = make_grid(x, y, args.nx, args.ny, args.x_min, args.x_max, args.y_min, args.y_max)

    if args.method == "bin":
        Z = build_bin_heatmap(x, y, z, gx, gy)
        out_csv = dumpdir / "heatmap_kappa_dc_SCATTER_BIN.csv"
        out_png = dumpdir / "heatmap_kappa_dc_SCATTER_BIN.png"
        dfZ = pd.DataFrame(Z, index=np.round(gx,3), columns=np.round(gy,4))
        dfZ.to_csv(out_csv)
        heatmap_plot(Z, gx, gy, out_png, title="Heatmap: κ(d, c_eq) [SCATTER BIN]")
    else:
        Z = build_idw_heatmap(x, y, z, gx, gy, power=args.power)
        out_csv = dumpdir / "heatmap_kappa_dc_SCATTER_IDW.csv"
        out_png = dumpdir / "heatmap_kappa_dc_SCATTER_IDW.png"
        dfZ = pd.DataFrame(Z, index=np.round(gx,3), columns=np.round(gy,4))
        dfZ.to_csv(out_csv)
        heatmap_plot(Z, gx, gy, out_png, title=f"Heatmap: κ(d, c_eq) [SCATTER IDW p={args.power}]")

    print("Saved:", out_csv)
    print("Saved:", out_png)

if __name__ == "__main__":
    main()
