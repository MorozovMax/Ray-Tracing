# ncsi_analysis_plots.py
# Аналитика для voronoi_ray_tracing.py с сохранением ВСЕГО в --outdir

import argparse, json, subprocess, sys, os, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _ensure_outdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def run_case(vrt_path: Path,
             hdf5: str, temp: float,
             grain_nm: float, scale_nm: float,
             freq_bins: int, n_rays: int, seed: int,
             periodic: bool, inj_deg: float, lambda3d: bool,
             t_gamma: float,
             geom: str,
             grid_jitter_nm: float,
             outdir: Path,
             width: float,
             height:float,
             shape_factor:float,
             geom_rotate_deg:int,
             seed_mode:str,
             rough_enabled:str,
             rough_stretch_axis:str,
             rough_theta_deg:int,
             rough_p_smooth:float,
             rough_p_rough:float,
             porosity:float,
             pore_fraction:float,
             pore_radius_mean_nm:int,
             pore_radius_sigma_rel:float,
             pore_min_gap_factor:float,
             teff_aniso_enabled:str,
             teff_k_parallel:float,
             teff_k_perp:float,
             kappa_comp:str):

    """Запуск одного случая; пишет спектральный CSV в outdir и возвращает (kappa, df, Teff_avg, c_eq_avg)."""
    _ensure_outdir(outdir)
    out_csv = outdir / f"_spec_{hdf5}_{geom}_g{float(grain_nm)}_tg{t_gamma:.3g}_shape{shape_factor}_rot{geom_rotate_deg}_{seed_mode}_stretch {rough_stretch_axis}_roughdeg{rough_theta_deg}_psmooth{rough_p_smooth}_prough{rough_p_rough}_porosity{porosity}_fraction{pore_fraction}.csv"

    cmd = [
        sys.executable, vrt_path.as_posix(),
        "--spectral-hdf5", hdf5,
        "--temperature", str(temp),
        "--freq-bins", str(freq_bins),
        "--n-rays-spectral", str(n_rays),
        "--grain-diam-nm", str(grain_nm),
        "--t-gamma", str(t_gamma),
        "--scale-nm", str(scale_nm),
        "--geom", geom,
        "--dump-spectral", out_csv.as_posix(),
        "--verbose",
        "--grain-seed", str(seed),
        "--width", str(width),
        "--height", str(height),
        "--shape-factor", str(shape_factor),
        "--geom-rotate-deg", str(geom_rotate_deg),
        "--seed-mode", str(seed_mode),
        "--rough-stretch-axis", str(rough_stretch_axis),
        "--rough-theta-deg", str(rough_theta_deg),
        "--rough-p-smooth", str(rough_p_smooth),
        "--rough-p-rough", str(rough_p_rough),
        "--porosity", str(porosity),
        "--pore-fraction", str(pore_fraction),
        "--pore-radius-mean-nm", str(pore_radius_mean_nm),
        "--pore-radius-sigma-rel", str(pore_radius_sigma_rel),
        "--pore-min-gap-factor", str(pore_min_gap_factor),
        "--teff-k-parallel", str(teff_k_parallel),
        "--teff-k-perp", str(teff_k_perp),
        "--kappa-comp", str(kappa_comp),
    ]
    if periodic:            cmd.append("--periodic")
    if inj_deg is not None: cmd += ["--inj-deg", str(inj_deg)]
    #if specular_p is not None: cmd += ["--specular-p", str(specular_p)]
    if lambda3d:   cmd.append("--lambda-3d-correct")
    if geom == "grid":
        cmd += ["--grid-jitter-nm", str(grid_jitter_nm)]
    if rough_enabled:
        cmd.append("--rough-enabled")
    if teff_aniso_enabled:
        cmd.append("--teff-aniso-enabled")

    print("[run]", " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env, bufsize=1)

    captured = []
    for line in proc.stdout:
        print(line, end="")
        captured.append(line)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError("voronoi_ray_tracing.py failed")

    # Парс κ (JSON или regex)
    blob = "".join(captured)
    kappa_total = None
    for line in reversed(captured):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                kappa_total = obj.get("kappa_total_W_mK", obj.get("kappa_bulk_W_mK", None))
                if kappa_total is not None:
                    break
            except Exception:
                pass
    if kappa_total is None:
        m = re.search(r'"kappa_total_W_mK"\s*:\s*([0-9eE+\-\.]+)', blob) or \
            re.search(r'"kappa_bulk_W_mK"\s*:\s*([0-9eE+\-\.]+)', blob)
        if m:
            kappa_total = float(m.group(1))
    if kappa_total is None:
        raise ValueError("Could not find kappa in child's output.")

    df = pd.read_csv(out_csv)
    if {"T_eff","k_bin"}.issubset(df.columns):
        w = df["k_bin"].clip(lower=0.0).to_numpy()
        wsum = float(np.sum(w))
        if wsum > 0:
            Teff_avg = float(np.sum(df["T_eff"].to_numpy() * w) / wsum)
            c_eq_avg = float((1.0 - Teff_avg) / Teff_avg) if Teff_avg > 0 else float("inf")
        else:
            Teff_avg, c_eq_avg = float("nan"), float("nan")
    else:
        Teff_avg, c_eq_avg = float("nan"), float("nan")

    # для референсных спектральных графиков перезапишем unified файл:
    df.to_csv(outdir / "spectral_last_run.csv", index=False)
    return float(kappa_total), df, Teff_avg, c_eq_avg


def run_bulk_only(vrt_path: Path, hdf5: str, temp: float) -> float:
    cmd = [sys.executable, vrt_path.as_posix(), "--spectral-hdf5", hdf5, "--temperature", str(temp), "--bulk-only"]
    print("[run bulk]", " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    m = re.search(r'"kappa_bulk_W_mK"\s*:\s*([0-9eE+\-\.]+)', out)
    if m:
        return float(m.group(1))
    for line in out.splitlines()[::-1]:
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                kb = obj.get("kappa_bulk_W_mK", None)
                if kb is not None:
                    return float(kb)
            except Exception:
                pass
    raise RuntimeError("Could not read bulk-only kappa.")


def calibrate_tgamma_for_target_c(vrt_path: Path, hdf5: str, temp: float,
                                  grain_nm: float, scale_nm: float,
                                  freq_bins: int, n_rays: int, seed: int,
                                  target_c: float,
                                  geom: str, grid_jitter_nm: float, periodic: bool,
                                  inj_deg: float, specular_p: float, lambda3d: bool,
                                  outdir: Path,
                                  t_lo: float = 1e-3, t_hi: float = 1e3, iters: int = 10):
    def f(tg):
        _, _, Teff, _ = run_case(vrt_path=vrt_path, hdf5=hdf5, temp=temp, grain_nm=grain_nm, scale_nm=scale_nm,
                                 freq_bins=freq_bins, n_rays=n_rays, seed=seed, t_gamma=tg, geom=geom, grid_jitter_nm=grid_jitter_nm, periodic=periodic, inj_deg=inj_deg, specular_p=specular_p, lambda3d=lambda3d, outdir=outdir)
        if not np.isfinite(Teff) or Teff <= 0:
            return np.inf
        return (1.0 - Teff) / Teff

    lo, hi = float(t_lo), float(t_hi)
    clo, chi = f(lo), f(hi)
    if not np.isfinite(clo) or not np.isfinite(chi):
        lo, hi = 1e-6, 1e6
        clo, chi = f(lo), f(hi)
    for _ in range(iters):
        mid = 0.5*(lo + hi)
        cmid = f(mid)
        if not np.isfinite(cmid):
            hi = hi * 10.0
            continue
        if cmid < target_c:
            lo, clo = mid, cmid
        else:
            hi, chi = mid, cmid
    return 0.5*(lo + hi)


def build_heatmap_kappa_dc(vrt_path: Path, hdf5: str, temp: float,
                           grains_nm: list, c_list: list, scale_nm: float,
                           freq_bins: int, n_rays: int, seed: int,
                           geom: str, grid_jitter_nm: float, outdir: Path):
    G = np.array(sorted(set(float(g) for g in grains_nm)), float)
    C = np.array(sorted(set(float(c) for c in c_list)), float)
    K = np.zeros((G.size, C.size), float)
    TG = np.zeros((G.size, C.size), float)

    for i, gd in enumerate(G):
        for j, ctar in enumerate(C):
            tg_cal = calibrate_tgamma_for_target_c(vrt_path, hdf5, temp, gd, scale_nm,
                                                   freq_bins, n_rays, seed,
                                                   target_c=ctar, geom=geom,
                                                   grid_jitter_nm=grid_jitter_nm, outdir=outdir)
            kappa, df, Teff, ceq = run_case(vrt_path, hdf5, temp, gd, scale_nm,
                                            freq_bins, n_rays, seed, tg_cal,
                                            geom=geom, grid_jitter_nm=grid_jitter_nm, outdir=outdir)
            K[i, j] = kappa
            TG[i, j] = tg_cal
    return G, C, K, TG


def main():
    ap = argparse.ArgumentParser(description="Automate runs of voronoi_ray_tracing.py and build comparison plots.")
    ap.add_argument("--vrt", default="voronoi_ray_tracing_cpp.py")
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--temp", type=float, default=300.0)
    ap.add_argument("--scale-nm", type=float, default=2000.0)
    ap.add_argument("--freq-bins", type=int, default=40)
    ap.add_argument("--rays", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=str, default="out_voronoi_cshells", help="Folder to store ALL outputs")

    # geometry
    ap.add_argument("--geom", choices=["voronoi","grid"], default="voronoi")
    ap.add_argument("--grid-jitter-nm", type=float, default=0.0)

    # κ(d) for fixed t_gamma
    ap.add_argument("--grain", type=float, nargs="+", default=[30, 50, 100, 200, 500])
    # По умолчанию НЕ гоняем фиксированные t_gamma, если задан target-c.
    # Чтобы также прогнать фиксированные, укажи --also-fixed и список --tgamma ...
    ap.add_argument("--tgamma", type=float, nargs="*", default=[], help="Explicit list of fixed t_gamma values (e.g., 0.1 1 5 10).")
    ap.add_argument("--also-fixed", action="store_true",help="Also run fixed-t_gamma sweeps in addition to target-c calibration (if any).")

    # target-c (article-style shells)
    ap.add_argument("--target-c", type=float, nargs="*", default=[],help="Target c values (e.g., 2.4 26.8) to calibrate t_gamma per grain size.")

    # heatmap κ(d,c)
    ap.add_argument("--heatmap-grain", type=float, nargs="*", default=[])
    ap.add_argument("--heatmap-c", type=float, nargs="*", default=[])

    # bulk line
    ap.add_argument("--plot-bulk", action="store_true")

    ap.add_argument("--periodic", action="store_true")
    ap.add_argument("--inj-deg", type=float, default=90.0)
    #ap.add_argument("--specular-p", type=float, default=0.0)
    ap.add_argument("--lambda-3d-correct", action="store_true")

    ap.add_argument("--seed-mode", choices=["uniform", "optimized"], default="optimized")
    ap.add_argument("--rough-enabled", action="store_true")
    ap.add_argument("--rough-stretch-axis", choices=["x", "y"])
    ap.add_argument("--rough-theta-deg", type=int, default=45.0)
    ap.add_argument("--rough-p-smooth", type=float)
    ap.add_argument("--rough-p-rough", type=float)
    ap.add_argument("--porosity", type=float)
    ap.add_argument("--pore-fraction", type=float)

    ap.add_argument("--pore-radius-mean-nm", type=int)
    ap.add_argument("--pore-radius-sigma-rel", type=float)
    ap.add_argument("--pore-min-gap-factor", type=float)
    ap.add_argument("--teff-aniso-enabled", action="store_true")
    ap.add_argument("--teff-k-parallel", type=float)
    ap.add_argument("--teff-k-perp", type=float)
    ap.add_argument("--kappa-comp", type=str)

    ap.add_argument("--width")
    ap.add_argument("--height")
    ap.add_argument("--shape-factor")
    ap.add_argument("--geom-rotate-deg")

    args = ap.parse_args()
    vrt_path = Path(args.vrt).resolve()
    outdir = Path(args.outdir).resolve()
    _ensure_outdir(outdir)

    # bulk-only kappa (optional)
    k_bulk = None
    if args.plot_bulk:
        try:
            k_bulk = run_bulk_only(vrt_path, args.hdf5, args.temp)
            print(f"[bulk] kappa_bulk_W_mK = {k_bulk}")
        except Exception as e:
            print(f"[bulk] warning: failed to get bulk-only κ: {e}")

    rows = []

    # 1) Если указан target-c: СНАЧАЛА калибруем t_gamma, СРАЗУ считаем финальный кейс
    if len(args.target_c) > 0:
        for ctar in args.target_c:
            for gd in args.grain:
                tg_cal = calibrate_tgamma_for_target_c(
                    vrt_path, args.hdf5, args.temp, gd, args.scale_nm,
                    args.freq_bins, args.rays, args.seed,
                    periodic=args.periodic, inj_deg=args.inj_deg, specular_p=args.specular_p, lambda3d=args.lambda_3d_correct,
                    target_c=ctar, geom=args.geom,
                    grid_jitter_nm=args.grid_jitter_nm, outdir=outdir
                )
                print(f"[target-c] grain={gd} nm, c={ctar} -> calibrated t_gamma={tg_cal:.6g}")
                kappa, df, Teff, ceq = run_case(
                    vrt_path, args.hdf5, args.temp, gd, args.scale_nm,
                    args.freq_bins, args.rays, args.seed, tg_cal,
                    periodic=args.periodic, inj_deg=args.inj_deg, specular_p=args.specular_p,
                    lambda3d=args.lambda_3d_correct,
                    geom=args.geom, grid_jitter_nm=args.grid_jitter_nm,
                    outdir=outdir
                )
                rows.append(dict(mode=f"target_c={ctar}", geom=args.geom,
                                 grain_nm=gd, t_gamma=tg_cal,
                                 kappa=kappa, T_eff_avg=Teff, c_eq_avg=ceq))

    # 2) Фиксированные t_gamma: по умолчанию пропускаем, если был target-c.
    #    Если target-c НЕ задан, или пользователь явно просит (--also-fixed), — выполняем.
    run_fixed = (len(args.target_c) == 0 and len(args.tgamma) > 0) or (args.also_fixed and len(args.tgamma) > 0)
    if run_fixed:
        for tg in args.tgamma:
            for gd in np.linspace(30, 50, 20, dtype=int):
                kappa, df, Teff, ceq = run_case(
                    vrt_path, args.hdf5, args.temp, gd, gd * 30,
                    args.freq_bins, args.rays, args.seed, t_gamma=tg,
                    periodic=args.periodic, inj_deg=args.inj_deg,
                    lambda3d=args.lambda_3d_correct,
                    geom=args.geom, grid_jitter_nm=args.grid_jitter_nm,
                    outdir=outdir,
                    width=args.width, height=args.height, shape_factor=args.shape_factor, geom_rotate_deg=args.geom_rotate_deg,
                    seed_mode=args.seed_mode, rough_enabled=args.rough_enabled, rough_stretch_axis=args.rough_stretch_axis,
                    rough_theta_deg=args.rough_theta_deg, rough_p_smooth=args.rough_p_smooth,
                    rough_p_rough=args.rough_p_rough, porosity=args.porosity, pore_fraction=args.pore_fraction,

                    pore_radius_mean_nm=gd * 1.8, pore_radius_sigma_rel=args.pore_radius_sigma_rel,
                    pore_min_gap_factor=args.pore_min_gap_factor, teff_aniso_enabled = args.teff_aniso_enabled,
                    teff_k_parallel=args.teff_k_parallel, teff_k_perp=args.teff_k_perp, kappa_comp = args.kappa_comp
                )
                rows.append(dict(mode="fixed_tgamma", geom=args.geom,
                                 grain_nm=gd, t_gamma=tg,
                                 kappa=kappa, T_eff_avg=Teff, c_eq_avg=ceq))
    res = pd.DataFrame(rows)
    if k_bulk is not None:
        res["kappa_bulk_W_mK"] = k_bulk
    res.sort_values(["mode", "t_gamma", "grain_nm"], inplace=True)

    res_path = outdir / f"results_sweep_{args.geom}.csv"
    res.to_csv(res_path, index=False)
    print(f"Saved: {res_path.as_posix()}")

    # A) κ(d) фикс. t_gamma + bulk линия
    fig = plt.figure(figsize=(7, 5))
    for tg in sorted(set(args.tgamma)):
        sub = res[(res["mode"] == "fixed_tgamma") & (res["t_gamma"].round(6) == round(tg, 6))]
        if sub.empty: continue
        xs = sub["grain_nm"].values; ys = sub["kappa"].values
        order = np.argsort(xs)
        plt.plot(xs[order], ys[order], marker="o", label=f"t_gamma={tg:g}")
    if k_bulk is not None:
        plt.axhline(k_bulk, color="k", linestyle="--", linewidth=1.0, label=f"bulk = {k_bulk:.1f} W/mK")
    plt.xlabel("Average grain diameter (nm)")
    plt.ylabel("Thermal conductivity κ (W/m·K)")
    plt.title(f"κ vs grain size for fixed t_gamma  [{args.geom}]")
    plt.grid(True, linestyle="--", linewidth=0.5); plt.legend(); plt.tight_layout()
    plt.savefig(outdir / f"kappa_vs_grains_by_tgamma_{args.geom}.png", dpi=160)

    # B) κ(d) при целевых c (после автокалибровки) + bulk линия
    if len(args.target_c) > 0:
        fig = plt.figure(figsize=(7, 5))
        for ctar in args.target_c:
            sub = res[res["mode"] == f"target_c={ctar}"]
            if sub.empty: continue
            xs = sub["grain_nm"].values; ys = sub["kappa"].values
            order = np.argsort(xs)
            plt.plot(xs[order], ys[order], marker="o", label=f"c={ctar:g}")
        if k_bulk is not None:
            plt.axhline(k_bulk, color="k", linestyle="--", linewidth=1.0, label=f"bulk = {k_bulk:.1f} W/mK")
        plt.xlabel("Average grain diameter (nm)")
        plt.ylabel("Thermal conductivity κ (W/m·K)")
        plt.title(f"κ vs grain size at target c (calibrated)  [{args.geom}]")
        plt.grid(True, linestyle="--", linewidth=0.5); plt.legend(); plt.tight_layout()
        plt.savefig(outdir / f"kappa_vs_grains_by_target_c_{args.geom}.png", dpi=160)

    # C) Спектральные графики (последний прогон)
    spec_path = outdir / "spectral_last_run.csv"
    if spec_path.exists():
        dspec = pd.read_csv(spec_path)
        if {"omega_THz", "k_bin", "Lambda_bdy", "T_eff"}.issubset(dspec.columns):
            fig = plt.figure(figsize=(7, 5))
            plt.plot(dspec["omega_THz"], dspec["k_bin"], marker="o")
            plt.xlabel("ω (THz)"); plt.ylabel("k_bin (W/m·K)")
            plt.title(f"Spectral contribution k_bin(ω) [{args.geom}]")
            plt.grid(True, linestyle="--", linewidth=0.5); plt.tight_layout()
            plt.savefig(outdir / f"spectral_partial_k_ref_{args.geom}.png", dpi=160)

            fig = plt.figure(figsize=(7, 5))
            plt.plot(dspec["omega_THz"], dspec["T_eff"], marker="o")
            plt.xlabel("ω (THz)"); plt.ylabel("T_eff (dimensionless)")
            plt.title(f"Effective transmissivity T_eff(ω) [{args.geom}]")
            plt.grid(True, linestyle="--", linewidth=0.5); plt.tight_layout()
            plt.savefig(outdir / f"spectral_Teff_ref_{args.geom}.png", dpi=160)

            fig = plt.figure(figsize=(7, 5))
            plt.plot(dspec["omega_THz"], dspec["Lambda_bdy"], marker="o")
            plt.xlabel("ω (THz)"); plt.ylabel("Lambda_bdy (m)")
            plt.title(f"Boundary-limited MFP Λ_bdy(ω) [{args.geom}]")
            plt.grid(True, linestyle="--", linewidth=0.5); plt.tight_layout()
            plt.savefig(outdir / f"spectral_Lambda_bdy_ref_{args.geom}.png", dpi=160)

    # D) Теплокарта κ(d,c)
    if len(args.heatmap_grain) > 0 and len(args.heatmap_c) > 0:
        G, C, K, TG = build_heatmap_kappa_dc(vrt_path, args.hdf5, args.temp,
                                             args.heatmap_grain, args.heatmap_c, args.scale_nm,
                                             args.freq_bins, args.rays, args.seed, args.periodic, args.inj_deg, args.specular_p, args.lambda_3d_correct,
                                             geom=args.geom, grid_jitter_nm=args.grid_jitter_nm,
                                             outdir=outdir)
        dfK = pd.DataFrame(K, index=G, columns=C); dfK.index.name = "grain_nm"
        dfK.to_csv(outdir / f"heatmap_kappa_dc_{args.geom}.csv")
        dfTG = pd.DataFrame(TG, index=G, columns=C); dfTG.index.name = "grain_nm"
        dfTG.to_csv(outdir / f"heatmap_tgamma_dc_{args.geom}.csv")

        fig = plt.figure(figsize=(7, 5))
        ax = plt.gca()
        im = ax.imshow(K, origin="lower", aspect="auto",
                       extent=[C.min(), C.max(), G.min(), G.max()])
        ax.set_xlabel("c = (1-T_eff)/T_eff (dimensionless)")
        ax.set_ylabel("Average grain diameter (nm)")
        ax.set_title(f"Heatmap: κ(d, c) at T={args.temp} K  [{args.geom}]")
        fig.colorbar(im, ax=ax, label="κ (W/m·K)")
        plt.tight_layout()
        plt.savefig(outdir / f"heatmap_kappa_dc_{args.geom}.png", dpi=160)

    print("Saved into:", outdir.as_posix())


if __name__ == "__main__":
    """
    Примеры (Windows, ^ = перенос строки):

    # 1) Sweep по целевому c (автоподбор t_gamma), bulk-линия, всё в папку
    python ncsi_analysis_plots.py --hdf5 kappa-m191919.hdf5 --temp 300 ^
      --geom voronoi --grain 50 100 200 500 ^
      --target-c 2.4 26.8 --plot-bulk ^
      --scale-nm 2000 --freq-bins 40 --rays 30000 --seed 42 ^
      --outdir out_voronoi_cshells

    # 2) То же для GRID-геометрии
    python ncsi_analysis_plots.py --hdf5 kappa-m191919.hdf5 --temp 300 ^
      --geom grid --grid-jitter-nm 2 ^
      --grain 50 100 200 500 ^
      --target-c 2.4 26.8 --plot-bulk ^
      --scale-nm 2000 --freq-bins 40 --rays 30000 --seed 42 ^
      --outdir out_grid_cshells

    # 3) Фиксированное зерно, разные t_gamma (понимание чувствительности)
    python ncsi_analysis_plots.py --hdf5 kappa-m191919.hdf5 --temp 300 ^
      --geom voronoi --grain 100 --tgamma 0.1 0.5 1 2 5 10 ^
      --scale-nm 2000 --freq-bins 40 --rays 30000 --seed 42 ^
      --plot-bulk --outdir out_sweep_tg

    # 4) Теплокарта κ(d,c) + bulk
    python ncsi_analysis_plots.py --hdf5 kappa-m191919.hdf5 --temp 300 ^
      --geom voronoi ^
      --heatmap-grain 30 50 100 200 500 ^
      --heatmap-c 2.4 4 8 16 26.8 ^
      --scale-nm 2000 --freq-bins 40 --rays 30000 --seed 42 ^
      --plot-bulk --outdir out_heatmap
    """
    main()
