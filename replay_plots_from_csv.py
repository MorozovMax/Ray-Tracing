import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------- helpers ----------------------------

def _infer_meta_from_df_and_name(csv_path: Path, df: pd.DataFrame):
    """
    Старый вспомогательный хелпер:
    пытается вытащить grain_nm и t_gamma из колонок CSV
    и/или из имени файла.
    """
    name = csv_path.stem.lower()
    grain = None
    tgamma = None

    # From columns
    for gcol in ["grain_nm", "grain_diam_nm", "grain", "G_nm", "grain_size_nm", "grain_diameter_nm"]:
        if gcol in df.columns:
            try:
                v = pd.to_numeric(df[gcol], errors="coerce").dropna()
                if len(v) > 0:
                    grain = float(v.iloc[0])
                    break
            except Exception:
                pass
    for tcol in ["t_gamma", "tgamma", "t", "T_gamma", "tGamma"]:
        if tcol in df.columns:
            try:
                v = pd.to_numeric(df[tcol], errors="coerce").dropna()
                if len(v) > 0:
                    tgamma = float(v.iloc[0])
                    break
            except Exception:
                pass

    # From filename
    if grain is None:
        m = (
            re.search(r"grain[_\- ]?(\d+(\.\d+)?)", name)
            or re.search(r"g(\d+(\.\d+)?)", name)
            or re.search(r"(\d+(\.\d+)?)\s*nm", name)
        )
        if m:
            try:
                grain = float(m.group(1))
            except Exception:
                pass

    if tgamma is None:
        m = (
            re.search(r"(?:^|[_\-])t(?:gamma)?[_=\- ]?(\d+(\.\d+)?)", name)
            or re.search(r"(?:^|[_\-])tg[_=\- ]?(\d+(\.\d+)?)", name)
        )
        if m:
            try:
                tgamma = float(m.group(1))
            except Exception:
                pass

    return grain, tgamma


def _extract_meta_from_name(csv_path: Path):
    """
    НОВЫЙ хелпер: вытаскивает rot, stretch_axis, porosity, fraction
    из имени файла.
    Пример имени:
    _spec_kappa-pyro-1p75.hdf5_voronoi_g32.0_tg0.1_shape2.0_rot0_optimized_stretch x_..._porosity0.0_fraction0.0
    """
    name = csv_path.stem.lower()
    meta = {
        "rot_deg": None,
        "stretch_axis": None,
        "porosity": None,
        "fraction": None,
    }

    m = re.search(r"\brot(\d+(\.\d+)?)", name)
    if m:
        try:
            meta["rot_deg"] = float(m.group(1))
        except Exception:
            pass

    # stretch x / stretch y / stretch_x / stretch-y
    m = re.search(r"stretch[_\- ]?([xy])", name)
    if m:
        meta["stretch_axis"] = m.group(1)

    m = re.search(r"porosity[_=\- ]?(\d+(\.\d+)?)", name)
    if m:
        try:
            meta["porosity"] = float(m.group(1))
        except Exception:
            pass

    m = re.search(r"fraction[_=\- ]?(\d+(\.\d+)?)", name)
    if m:
        try:
            meta["fraction"] = float(m.group(1))
        except Exception:
            pass

    return meta


def _iter_spec_csvs(dumpdir: Path, select_substrings: list[str] | None = None):
    """
    НОВЫЙ хелпер: список *_spec_*.csv (и spectral_last_run.csv),
    с дополнительной фильтрацией по подстрокам имени файла.
    """
    specs = sorted(dumpdir.glob("_spec_*.csv"))
    if (dumpdir / "spectral_last_run.csv").exists():
        specs.append(dumpdir / "spectral_last_run.csv")

    for csv in specs:
        name = csv.name.lower()
        if select_substrings:
            if not all(sub.lower() in name for sub in select_substrings):
                continue
        yield csv


def find_bulk_value(dumpdir: Path):
    """Look for kappa_bulk_W_mK in ANY csv in dumpdir and return a representative value."""
    vals = []
    for csv in sorted(dumpdir.glob("*.csv")):
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        if "kappa_bulk_W_mK" in df.columns:
            v = pd.to_numeric(df["kappa_bulk_W_mK"], errors="coerce").dropna().unique()
            if len(v) > 0:
                try:
                    vals.append(float(v[0]))
                except Exception:
                    pass
    if vals:
        try:
            return float(np.median(vals))
        except Exception:
            return vals[0]
    return None

# ---------------------------- sweep & spectral & heatmaps ----------------------------

def replay_results_sweep(dumpdir: Path):
    csvs = list(dumpdir.glob("results_sweep_*.csv"))
    out = []
    for csv in csvs:
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        geom = csv.stem.replace("results_sweep_", "")
        # A) κ(d) fixed t_gamma + bulk
        fig = plt.figure(figsize=(7, 5))
        bulk_val = None
        if "kappa_bulk_W_mK" in df.columns and np.isfinite(df["kappa_bulk_W_mK"]).any():
            bulk_vals = df["kappa_bulk_W_mK"].dropna().unique()
            if len(bulk_vals) > 0:
                bulk_val = float(bulk_vals[0])
                plt.axhline(bulk_val, linestyle="--", linewidth=1.0, label=f"bulk = {bulk_val:.1f} W/mK")
        tg_set = []
        if "mode" in df.columns and "t_gamma" in df.columns and "grain_nm" in df.columns and "kappa" in df.columns:
            tg_set = sorted({float(x) for x in df.loc[df["mode"] == "fixed_tgamma", "t_gamma"].dropna().unique()})
        for tg in tg_set:
            sub = df[(df.get("mode", "") == "fixed_tgamma") & (df["t_gamma"].round(6) == round(tg, 6))]
            if sub.empty:
                continue
            xs = sub["grain_nm"].to_numpy()
            ys = sub["kappa"].to_numpy()
            order = np.argsort(xs)
            plt.plot(xs[order], ys[order], marker="o", label=f"t_gamma={tg:g}")
        plt.xlabel("Average grain diameter (nm)")
        plt.ylabel("Thermal conductivity κ (W/m·K)")
        plt.title(f"κ vs grain size for fixed t_gamma  [{geom}]")
        plt.grid(True, linestyle="--", linewidth=0.5)
        plt.legend()
        plt.tight_layout()
        out_png = dumpdir / f"kappa_vs_grains_by_tgamma_{geom}_REPLAY.png"
        plt.savefig(out_png, dpi=160)
        plt.close(fig)

        # B) κ(d) at target c
        if "mode" in df.columns:
            fig = plt.figure(figsize=(7, 5))
            if bulk_val is not None:
                plt.axhline(bulk_val, linestyle="--", linewidth=1.0, label=f"bulk = {bulk_val:.1f} W/mK")
            target_modes = [m for m in df["mode"].dropna().unique() if str(m).startswith("target_c=")]
            for mode in target_modes:
                label = mode.split("=", 1)[-1]
                sub = df[df["mode"] == mode]
                if sub.empty:
                    continue
                xs = sub["grain_nm"].to_numpy()
                ys = sub["kappa"].to_numpy()
                order = np.argsort(xs)
                plt.plot(xs[order], ys[order], marker="o", label=f"c={label}")
            if target_modes:
                plt.xlabel("Average grain diameter (nm)")
                plt.ylabel("Thermal conductivity κ (W/m·K)")
                plt.title(f"κ vs grain size at target c (calibrated)  [{geom}]")
                plt.grid(True, linestyle="--", linewidth=0.5)
                plt.legend()
                plt.tight_layout()
                out_png = dumpdir / f"kappa_vs_grains_by_target_c_{geom}_REPLAY.png"
                plt.savefig(out_png, dpi=160)
                plt.close(fig)
            else:
                plt.close(fig)
        out.append(csv)
    return out


def replay_spectral(dumpdir: Path, spectral_csv: str | None = None):
    """
    Строит спектральные графики (k_bin(ω), T_eff(ω), Lambda(ω))
    из ОДНОГО выбранного CSV.

    - Если spectral_csv задан:
        * если путь относительный — интерпретируем относительно dumpdir;
        * если абсолютный — используем как есть.
    - Если spectral_csv не задан:
        * ищем файлы `_spec_*.csv` в dumpdir;
        * если их несколько — берём первый в алфавитном порядке
          и пишем об этом сообщение.
    ВНИМАНИЕ: `spectral_last_run.csv` БОЛЬШЕ НЕ ИСПОЛЬЗУЕТСЯ.
    """

    # 1) Определяем, какой CSV использовать
    if spectral_csv is not None:
        csv_path = Path(spectral_csv)
        if not csv_path.is_absolute():
            csv_path = dumpdir / csv_path
        if not csv_path.exists():
            print(f"WARN: spectral CSV '{csv_path}' not found")
            return []
        candidates = [csv_path]
    else:
        specs = sorted(dumpdir.glob("_spec_*.csv"))
        if not specs:
            print("WARN: no _spec_*.csv found in", dumpdir)
            return []
        if len(specs) > 1:
            print("INFO: multiple _spec_*.csv files found; using:", specs[0].name)
        candidates = [specs[0]]

    made = []
    for csv in candidates:   # на практике тут один файл
        try:
            df = pd.read_csv(csv)
        except Exception as ex:
            print("WARN: failed to read spectral CSV:", csv, "error:", ex)
            continue

        cols = df.columns

        # k_bin(ω)
        if {"omega_THz", "k_bin"}.issubset(cols):
            fig = plt.figure(figsize=(7, 5))
            plt.plot(df["omega_THz"], df["k_bin"], marker="o")
            plt.xlabel("ω (THz)")
            plt.ylabel("k_bin (W/m·K)")
            plt.title("Spectral contribution k_bin(ω) [REPLAY]")
            plt.grid(True, linestyle="--", linewidth=0.5)
            plt.tight_layout()
            out_png = dumpdir / "spectral_partial_k_ref_REPLAY.png"
            plt.savefig(out_png, dpi=160)
            plt.close(fig)
            made.append(out_png)

        # T_eff(ω)
        if {"omega_THz", "T_eff"}.issubset(cols):
            fig = plt.figure(figsize=(7, 5))
            plt.plot(df["omega_THz"], df["T_eff"], marker="o")
            plt.xlabel("ω (THz)")
            plt.ylabel("T_eff (dimensionless)")
            plt.title("Effective transmissivity T_eff(ω) [REPLAY]")
            plt.grid(True, linestyle="--", linewidth=0.5)
            plt.tight_layout()
            out_png = dumpdir / "spectral_Teff_ref_REPLAY.png"
            plt.savefig(out_png, dpi=160)
            plt.close(fig)
            made.append(out_png)

        # Λ(ω): Lambda_bdy или Lambda_chord
        if ({"omega_THz", "Lambda_bdy"}.issubset(cols)) or ({"omega_THz", "Lambda_chord"}.issubset(cols)):
            fig = plt.figure(figsize=(7, 5))
            plt.plot(
                df["omega_THz"],
                df["Lambda_bdy"] if "Lambda_bdy" in cols else df["Lambda_chord"],
                marker="o",
            )
            plt.xlabel("ω (THz)")
            plt.ylabel("Lambda (m)")
            plt.title("Mean free path Λ(ω) [REPLAY]")
            plt.grid(True, linestyle="--", linewidth=0.5)
            plt.tight_layout()
            out_png = dumpdir / "spectral_Lambda_ref_REPLAY.png"
            plt.savefig(out_png, dpi=160)
            plt.close(fig)
            made.append(out_png)

        if made:
            with open(dumpdir / "REPLAY_README.txt", "a", encoding="utf-8") as f:
                f.write(f"Replayed spectral plots from {csv.name}\n")

    return made



def replay_heatmap(dumpdir: Path):
    K_csv = list(dumpdir.glob("heatmap_kappa_dc_*.csv"))
    made = []
    for kcsv in K_csv:
        try:
            K = pd.read_csv(kcsv, index_col=0)
        except Exception:
            continue
        if K is None or K.empty:
            continue
        fig = plt.figure(figsize=(7, 5))
        ax = plt.gca()
        G = K.index.to_numpy(dtype=float)
        C = K.columns.to_numpy(dtype=float)
        im = ax.imshow(K.values, origin="lower", aspect="auto",
                       extent=[C.min(), C.max(), G.min(), G.max()])
        ax.set_xlabel("c = (1-T_eff)/T_eff (dimensionless)")
        ax.set_ylabel("Average grain diameter (nm)")
        ax.set_title("Heatmap: κ(d, c) [REPLAY]")
        fig.colorbar(im, ax=ax, label="κ (W/m·K)")
        plt.tight_layout()
        out_png = dumpdir / f"{kcsv.stem}_REPLAY.png"
        plt.savefig(out_png, dpi=160)
        plt.close(fig)
        made.append(out_png)
    return made

# ---------------------------- κ(d) from per-grain spectral CSVs ----------------------------

def replay_kappa_from_spectral_ensemble(
    dumpdir: Path,
    tgamma_select: float | None,
    select_substrings: list[str] | None = None
):
    """Build a single κ(d) curve by summing k_bin over ω for each per-grain CSV.
    If tgamma_select is provided, prefer the closest available t_gamma group.
    """
    rows = []
    for csv in _iter_spec_csvs(dumpdir, select_substrings):
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        cols = df.columns
        if "k_bin" not in cols:
            continue
        kappa = float(pd.to_numeric(df["k_bin"], errors="coerce").fillna(0.0).sum())
        grain, tg = _infer_meta_from_df_and_name(csv, df)
        rows.append({"csv": csv.name, "grain_nm": grain, "t_gamma": tg, "kappa": kappa})

    if not rows:
        return None

    data = pd.DataFrame(rows).dropna(subset=["grain_nm", "kappa"])
    if data.empty:
        return None

    chosen_tg = None
    if tgamma_select is not None and data["t_gamma"].notna().any():
        data["tg_err"] = (data["t_gamma"] - tgamma_select).abs()
        best = data.loc[data["tg_err"] == data["tg_err"].min()]
        if best["t_gamma"].notna().any():
            chosen_tg = float(best["t_gamma"].dropna().iloc[0])
            data = data[data["t_gamma"].round(3) == round(chosen_tg, 3)]
    elif data["t_gamma"].notna().any():
        counts = data["t_gamma"].round(3).value_counts()
        chosen_tg = float(counts.index[0])
        data = data[data["t_gamma"].round(3) == round(chosen_tg, 3)]

    if data.empty:
        return None

    fig = plt.figure(figsize=(7, 5))
    bulk_guess = find_bulk_value(dumpdir)
    if bulk_guess is not None:
        plt.axhline(bulk_guess, linestyle="--", linewidth=1.0, label=f"bulk ≈ {bulk_guess:.1f} W/mK")
    order = np.argsort(data["grain_nm"].to_numpy())
    xs = data["grain_nm"].to_numpy()[order]
    ys = data["kappa"].to_numpy()[order]
    plt.plot(xs, ys, marker="o", label="from spectral")
    plt.xlabel("Average grain diameter (nm)")
    plt.ylabel("Thermal conductivity κ (W/m·K)")
    if chosen_tg is not None:
        plt.title(f"κ vs grain size (from spectral sums), t_gamma≈{chosen_tg:g} [REPLAY]")
        out_png = dumpdir / f"kappa_vs_grains_from_spectral_tg{str(chosen_tg).replace('.', 'p')}_REPLAY.png"
    elif tgamma_select is not None:
        plt.title(f"κ vs grain size (from spectral sums), requested t_gamma≈{tgamma_select:g} [REPLAY]")
        out_png = dumpdir / f"kappa_vs_grains_from_spectral_tg{str(tgamma_select).replace('.', 'p')}_REPLAY.png"
    else:
        plt.title("κ vs grain size (from spectral sums) [REPLAY]")
        out_png = dumpdir / "kappa_vs_grains_from_spectral_REPLAY.png"
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def replay_kappa_multi_t_from_spectral(
    dumpdir: Path,
    tgammas: list[float] | None,
    logx: bool = False,
    bulk_override: float | None = None,
    select_substrings: list[str] | None = None,
    split_orient: bool = False,
):
    """
    Мульти-t-график κ(grain) из спектральных CSV.

    Если split_orient=False (по умолчанию) — поведение максимально похоже
    на старое: ориентации усредняются по κ для данного (grain, t_gamma)
    (или просто нет анизотропии, если в данных только одно направление).

    Если split_orient=True — строим отдельные линии для каждой ориентации
    (rot0/stretch x, rot90/stretch y и т.п.) и каждого t_gamma:
        label: "<ориентация>, t_gamma=<...>"
    """

    # используем общий хелпер, который уже есть в файле
    data = _build_spectral_dataframe_for_meta(dumpdir, select_substrings)
    if data is None or data.empty:
        return None

    # нормализуем t_gamma
    def normalize_tg(x):
        return None if pd.isna(x) else round(float(x), 3)

    data["tg_key"] = data["t_gamma"].apply(normalize_tg)

    # выберем интересующие t_gamma
    groups_by_tg = {k: g.copy() for k, g in data.groupby("tg_key") if k is not None}
    if not groups_by_tg:
        return None

    if tgammas:
        wanted = {round(float(t), 3) for t in tgammas}
        # сначала фильтруем по точному совпадению
        filt = {k: v for k, v in groups_by_tg.items() if k in wanted}
        if not filt and len(wanted) > 0:
            # если точного совпадения нет — берём ближайший доступный для каждого t
            avail = sorted(groups_by_tg.keys())
            for t in wanted:
                nearest = min(avail, key=lambda a: abs(a - t))
                # аккуратно мержим, если для нескольких t выбрался один и тот же nearest
                if nearest in filt:
                    filt[nearest] = pd.concat([filt[nearest], groups_by_tg[nearest]], ignore_index=True)
                else:
                    filt[nearest] = groups_by_tg[nearest].copy()
        groups_by_tg = filt

    if not groups_by_tg:
        return None

    fig = plt.figure(figsize=(7, 5))

    # bulk линия
    bulk = None
    if bulk_override is not None:
        bulk = float(bulk_override)
    else:
        bulk = find_bulk_value(dumpdir)
    if bulk is not None:
        plt.axhline(bulk, linestyle="--", linewidth=1.0, label=f"bulk ≈ {bulk:.1f} W/mK")

    # функция для красивой подписи ориентации
    def label_orient(o: str) -> str:
        if not o:
            return "avg"
        if o in ("x", "y"):
            return f"stretch {o}"
        return o  # например, 'rot0', 'rot90'

    # строим линии
    if not split_orient:
        # старое поведение: для каждого t_gamma одна линия,
        # кappa усредняем по всем ориентациям/пути, если их несколько
        for tg_key, g in sorted(groups_by_tg.items(), key=lambda kv: kv[0]):
            # усредняем по grain_nm
            sub = g.groupby("grain_nm", as_index=False)["kappa"].mean()
            xs = sub["grain_nm"].to_numpy()
            ys = sub["kappa"].to_numpy()
            order = np.argsort(xs)
            plt.plot(xs[order], ys[order], "-", linewidth=2.2, label=f"t_gamma={tg_key:g}")
    else:
        # новый режим: для каждого (ориентация, t_gamma) — отдельная линия
        for tg_key, g in sorted(groups_by_tg.items(), key=lambda kv: kv[0]):
            for orient, gg in g.groupby("orient"):
                sub = gg.groupby("grain_nm", as_index=False)["kappa"].mean()
                xs = sub["grain_nm"].to_numpy()
                ys = sub["kappa"].to_numpy()
                if len(xs) == 0:
                    continue
                order = np.argsort(xs)
                olabel = label_orient(str(orient))
                plt.plot(
                    xs[order],
                    ys[order],
                    "-", linewidth=2.0,
                    label=f"{olabel}, t_gamma={tg_key:g}",
                )

    plt.xlabel("Average grain diameter (nm)")
    plt.ylabel("Thermal conductivity κ (W/m·K)")
    title = "κ vs grain size from spectral sums [multi-t]"
    if split_orient:
        title += " (split by orientation)"
    plt.title(title)

    if logx:
        try:
            plt.xscale("log")
        except Exception:
            pass

    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    name_suffix = "_".join([f"tg{str(t).replace('.', 'p')}" for t in tgammas]) if tgammas else "auto"
    if split_orient:
        name_suffix += "_anisotropy"
    out_png = dumpdir / f"kappa_vs_grains_from_spectral_MULTI_{name_suffix}_REPLAY.png"
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png, bulk

# ---------------------------- NEW: anisotropy & porosity scans ----------------------------

def _build_spectral_dataframe_for_meta(
    dumpdir: Path,
    select_substrings: list[str] | None = None
) -> pd.DataFrame | None:
    """Общий хелпер: собирает κ, grain, t_gamma, rot, stretch_axis, porosity, fraction."""
    rows = []
    for csv in _iter_spec_csvs(dumpdir, select_substrings):
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        if "k_bin" not in df.columns:
            continue
        kappa = float(pd.to_numeric(df["k_bin"], errors="coerce").fillna(0.0).sum())
        grain, tg = _infer_meta_from_df_and_name(csv, df)
        meta = _extract_meta_from_name(csv)
        row = {
            "csv": csv.name,
            "grain_nm": grain,
            "t_gamma": tg,
            "kappa": kappa,
            **meta,
        }
        rows.append(row)
    if not rows:
        return None
    data = pd.DataFrame(rows).dropna(subset=["grain_nm", "kappa"])
    if data.empty:
        return None

    # Нормализуем ориентацию в один столбец 'orient'
    data["orient"] = ""
    if "stretch_axis" in data.columns:
        data.loc[data["stretch_axis"].notna(), "orient"] = data["stretch_axis"].astype(str)
    if (data["orient"] == "").any() and "rot_deg" in data.columns:
        data.loc[data["orient"] == "", "orient"] = data.loc[data["orient"] == "", "rot_deg"].apply(
            lambda v: f"rot{v:g}" if pd.notna(v) else ""
        )
    return data


def _filter_by_tgamma_single(data: pd.DataFrame, tgamma_select: float | None):
    """Выбор одного t_gamma: либо ближайшего к tgamma_select, либо самого частого."""
    chosen_tg = None
    if "t_gamma" not in data.columns or not data["t_gamma"].notna().any():
        return data, chosen_tg

    if tgamma_select is not None:
        tmp = data.dropna(subset=["t_gamma"]).copy()
        tmp["tg_err"] = (tmp["t_gamma"] - float(tgamma_select)).abs()
        best = tmp.loc[tmp["tg_err"] == tmp["tg_err"].min()]
        if not best.empty:
            chosen_tg = float(best["t_gamma"].iloc[0])
            data = data[data["t_gamma"].round(3) == round(chosen_tg, 3)]
    else:
        counts = data["t_gamma"].dropna().round(3).value_counts()
        chosen_tg = float(counts.index[0])
        data = data[data["t_gamma"].round(3) == round(chosen_tg, 3)]

    return data, chosen_tg


def replay_anisotropy_from_spectral(
    dumpdir: Path,
    tgamma_select: float | None,
    select_substrings: list[str] | None = None
):
    """
    Строит κ(d) по двум направлениям (анизотропия) для
    разных пористостей, если они есть.

    Ожидается, что в имени файлов есть пары:
    rot0/stretch x и rot90/stretch y (или похожие).
    """
    data = _build_spectral_dataframe_for_meta(dumpdir, select_substrings)
    if data is None:
        return []

    # Оставляем только строки с какой-то ориентацией
    data = data[data["orient"] != ""]
    if data.empty:
        return []

    # Выбираем один t_gamma
    data, chosen_tg = _filter_by_tgamma_single(data, tgamma_select)
    if data is None or data.empty:
        return []

    # Пористости для перебора
    por_vals = [None]
    if "porosity" in data.columns and data["porosity"].notna().any():
        por_vals = sorted({float(p) for p in data["porosity"].dropna().unique()})

    made = []
    for por in por_vals:
        if por is not None:
            sub = data[data["porosity"].round(6) == round(float(por), 6)]
        else:
            sub = data.copy()
        if sub.empty:
            continue

        fig = plt.figure(figsize=(7, 5))
        for orient, g in sub.groupby("orient"):
            xs = g["grain_nm"].to_numpy()
            ys = g["kappa"].to_numpy()
            order = np.argsort(xs)
            label = orient
            if orient in ("x", "y"):
                label = f"stretch {orient}"
            plt.plot(xs[order], ys[order], marker="o", label=label)

        plt.xlabel("Average grain diameter (nm)")
        plt.ylabel("Thermal conductivity κ (W/m·K)")
        title = "Anisotropy: κ vs grain size"
        if chosen_tg is not None:
            title += f", t_gamma≈{chosen_tg:g}"
        if por is not None:
            title += f", porosity={por:g}"
        plt.title(title)
        plt.grid(True, linestyle="--", linewidth=0.5)
        plt.legend()
        plt.tight_layout()

        suffix = ""
        if chosen_tg is not None:
            suffix += f"_tg{str(chosen_tg).replace('.', 'p')}"
        if por is not None:
            suffix += f"_por{str(por).replace('.', 'p')}"
        out_png = dumpdir / f"anisotropy_kappa_vs_grain{suffix}_REPLAY.png"
        plt.savefig(out_png, dpi=160)
        plt.close(fig)
        made.append(out_png)

    return made


def replay_porosity_scan_from_spectral(
    dumpdir: Path,
    tgamma_select: float | None,
    select_substrings: list[str] | None = None
):
    """
    Строит κ(d) для разных пористостей на одном графике.

    Ось X: grain_nm
    Ось Y: κ (из сумм k_bin)
    Отдельная ветка (кривая) для каждой porosity.

    Ожидается, что _build_spectral_dataframe_for_meta заполнил:
      - grain_nm
      - kappa
      - porosity (из имени файла, porosityX.X)
    Остальные параметры (rot0/rot90, shape, sample и т.п.) фиксируем через --select.
    """

    data = _build_spectral_dataframe_for_meta(dumpdir, select_substrings)
    if data is None:
        return []

    # Нужна пористость
    if "porosity" not in data.columns or not data["porosity"].notna().any():
        return []

    # Выбираем один t_gamma (или ближайший к tgamma_select)
    data, chosen_tg = _filter_by_tgamma_single(data, tgamma_select)
    if data is None or data.empty:
        return []

    # Выкинем строки без porosity
    data = data.dropna(subset=["porosity"])
    if data.empty:
        return []

    # Усредняем κ по (porosity, grain_nm), суммируя/усредняя по всем остальным индексам
    agg = data.groupby(["porosity", "grain_nm"], as_index=False)["kappa"].mean()
    if agg.empty:
        return []

    por_vals = sorted({float(p) for p in agg["porosity"].dropna().unique()})
    if not por_vals:
        return []

    fig = plt.figure(figsize=(7, 5))

    # (опционально) линия bulk для ориентира
    bulk = find_bulk_value(dumpdir)
    if bulk is not None:
        plt.axhline(bulk, linestyle="--", linewidth=1.0, label=f"bulk ≈ {bulk:.1f} W/mK")

    # Одна кривая на каждую porosity: κ(d; porosity)
    for por in por_vals:
        g = agg[agg["porosity"].round(6) == round(float(por), 6)]
        if g.empty:
            continue
        xs = g["grain_nm"].to_numpy(dtype=float)
        ys = g["kappa"].to_numpy(dtype=float)
        if len(xs) == 0:
            continue
        order = np.argsort(xs)
        plt.plot(xs[order], ys[order], marker="o", label=f"porosity={por:g}")

    plt.xlabel("Average grain diameter (nm)")
    plt.ylabel("Thermal conductivity κ (W/m·K)")

    title = "κ vs grain size for different porosities"
    if chosen_tg is not None:
        title += f", t_gamma≈{chosen_tg:g}"
    plt.title(title)

    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    suffix = ""
    if chosen_tg is not None:
        suffix += f"_tg{str(chosen_tg).replace('.', 'p')}"

    out_png = dumpdir / f"kappa_vs_grain_POROSITY_SCAN{suffix}_REPLAY.png"
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

    return [out_png]

def replay_anisotropy_ratio_from_spectral(
    dumpdir: Path,
    tgamma_select: float | None,
    select_substrings: list[str] | None = None,
):
    """
    Строит график коэффициента анизотропии
        A = kappa_parallel / kappa_perpendicular
      как функцию размера зерна.

    Определения:
      - parallel  : направление 'stretch x'  (ориентируясь на тепловой поток вдоль x)
      - perpendicular: 'stretch y'

    Ожидается, что _build_spectral_dataframe_for_meta уже заполнил столбец 'orient'
    значениями 'x' или 'y' из 'stretch_axis' в имени файла.
    """

    data = _build_spectral_dataframe_for_meta(dumpdir, select_substrings)
    if data is None:
        return []

    # оставляем только те записи, где ориентация явно x или y
    data = data[data["orient"].isin(["x", "y"])]
    if data.empty:
        return []

    # выбираем один t_gamma (или ближайший)
    data, chosen_tg = _filter_by_tgamma_single(data, tgamma_select)
    if data is None or data.empty:
        return []

    made = []

    # какие пористости есть — для каждой построим отдельную кривую
    por_vals = [None]
    if "porosity" in data.columns and data["porosity"].notna().any():
        por_vals = sorted({float(p) for p in data["porosity"].dropna().unique()})

    for por in por_vals:
        if por is not None:
            sub = data[data["porosity"].round(6) == round(float(por), 6)]
        else:
            sub = data.copy()

        if sub.empty:
            continue

        # усредняем κ по (grain_nm, orient); затем строим отношение κ_x / κ_y
        agg = sub.groupby(["grain_nm", "orient"], as_index=False)["kappa"].mean()
        if agg.empty:
            continue

        pivot = agg.pivot(index="grain_nm", columns="orient", values="kappa")
        # нужны точки, где есть и x, и y
        pivot = pivot.dropna(subset=["x", "y"], how="any")
        if pivot.empty:
            continue

        grains = pivot.index.to_numpy(dtype=float)
        k_par = pivot["x"].to_numpy()   # κ_parallel = κ_x (stretch x)
        k_perp = pivot["y"].to_numpy()  # κ_perp    = κ_y (stretch y)
        ratio = k_par / k_perp

        fig = plt.figure(figsize=(7, 5))
        plt.plot(grains, ratio, marker="o")

        plt.xlabel("Average grain diameter (nm)")
        plt.ylabel("Anisotropy ratio A = κ_parallel / κ_perpendicular")
        title = "Anisotropy ratio vs grain size"
        if chosen_tg is not None:
            title += f", t_gamma≈{chosen_tg:g}"
        if por is not None:
            title += f", porosity={por:g}"
        plt.title(title)
        plt.grid(True, linestyle="--", linewidth=0.5)
        plt.tight_layout()

        suffix = ""
        if chosen_tg is not None:
            suffix += f"_tg{str(chosen_tg).replace('.', 'p')}"
        if por is not None:
            suffix += f"_por{str(por).replace('.', 'p')}"

        out_png = dumpdir / f"anisotropy_RATIO_vs_grain{suffix}_REPLAY.png"
        plt.savefig(out_png, dpi=160)
        plt.close(fig)

        made.append(out_png)

    return made

# ---------------------------- CLI ----------------------------

def main():
    ap = argparse.ArgumentParser(description="Replay plots from saved CSV dumps without recomputation.")
    ap.add_argument("--dumpdir", required=True, help="Directory containing CSV dumps produced earlier")
    ap.add_argument("--tgamma", type=float, default=None,
                    help="Prefer/choose this t_gamma when aggregating per-grain spectral CSVs")
    ap.add_argument("--tgammas", type=str, default=None,
                    help="Comma-separated list of t_gamma values; plot all on one κ(d) graph")
    ap.add_argument("--logx", action="store_true", help="Use log scale for grain size axis")
    ap.add_argument("--bulk", type=float, default=None,
                    help="Override bulk value for horizontal reference line")
    ap.add_argument("--skip-spectral", action="store_true", help="Skip spectral plots")
    ap.add_argument("--skip-heatmaps", action="store_true", help="Skip heatmap plots")

    # НОВЫЕ опции
    ap.add_argument(
        "--select",
        type=str,
        default=None,
        help="Comma-separated substrings that CSV filename must contain (for per-grain spectral plots)"
    )
    ap.add_argument(
        "--anisotropy",
        action="store_true",
        help="Build anisotropy κ(d) plots from per-grain spectral CSVs"
    )
    ap.add_argument(
        "--porosity-scan",
        action="store_true",
        help="Build κ vs porosity plots from per-grain spectral CSVs"
    )
    ap.add_argument(
        "--split-orient",
        action="store_true",
        help="In multi-t plot, separate curves by orientation (rot0/stretch x vs rot90/stretch y)"
    )
    ap.add_argument(
        "--anisotropy-ratio",
        action="store_true",
        help="Build anisotropy ratio κ_parallel/κ_perpendicular vs grain size from per-grain spectral CSVs"
    )
    # НОВОЕ: явный выбор спектрального CSV
    ap.add_argument(
        "--spectral-csv",
        type=str,
        default=None,
        help="Name or path of spectral CSV to use for k_bin/T_eff/Lambda plots (instead of spectral_last_run)"
    )

    args = ap.parse_args()
    dumpdir = Path(args.dumpdir).resolve()
    if not dumpdir.exists():
        raise SystemExit(f"No such directory: {dumpdir}")

    select_substrings = None
    if args.select:
        select_substrings = [s.strip() for s in args.select.split(",") if s.strip()]

    made = []
    made += replay_results_sweep(dumpdir)

    if not args.skip_spectral:
        try:
            made += replay_spectral(dumpdir, spectral_csv=args.spectral_csv)
        except Exception as ex:
            print("WARN: spectral plots failed:", ex)

    # Build κ(d) from multiple spectral files if available
    try:
        k_from_spec = replay_kappa_from_spectral_ensemble(
            dumpdir, args.tgamma, select_substrings=select_substrings
        )
        if k_from_spec:
            print("Built:", k_from_spec)
    except Exception as ex:
        print("WARN: κ(d) from spectral ensemble failed:", ex)

    # Multi-t overlay if requested
    try:
        tlist = [float(x) for x in args.tgammas.split(",")] if args.tgammas else None
        mt = None
        if (tlist or args.tgammas == ""):
            mt = replay_kappa_multi_t_from_spectral(
                dumpdir,
                tlist,
                logx=args.logx,
                bulk_override=args.bulk,
                select_substrings=select_substrings,
                split_orient=args.split_orient,
            )

        if mt:
            print("Built multi-t:", mt[0], "bulk≈", mt[1] if mt[1] is not None else "n/a")
    except Exception as ex:
        print("WARN: multi-t overlay failed:", ex)

    # НОВОЕ: анизотропия
    if args.anisotropy:
        try:
            ani_files = replay_anisotropy_from_spectral(
                dumpdir, args.tgamma, select_substrings=select_substrings
            )
            for f in ani_files:
                print("Built anisotropy:", f)
        except Exception as ex:
            print("WARN: anisotropy plots failed:", ex)

    # НОВОЕ: влияние пористости
    if args.porosity_scan:
        try:
            por_files = replay_porosity_scan_from_spectral(
                dumpdir, args.tgamma, select_substrings=select_substrings
            )
            for f in por_files:
                print("Built porosity scan:", f)
        except Exception as ex:
            print("WARN: porosity scan plots failed:", ex)

    if not args.skip_heatmaps:
        try:
            made += replay_heatmap(dumpdir)
        except Exception as ex:
            print("WARN: heatmaps failed:", ex)

    print("Replayed plots into:", dumpdir.as_posix())
    for m in sorted(set(str(x) for x in made if x)):
        print(" -", m)

    # NEW: коэффициент анизотропии κ_parallel/κ_perpendicular
    if args.anisotropy_ratio:
        try:
            ar_files = replay_anisotropy_ratio_from_spectral(
                dumpdir, args.tgamma, select_substrings=select_substrings
            )
            for f in ar_files:
                print("Built anisotropy ratio:", f)
        except Exception as ex:
            print("WARN: anisotropy ratio plots failed:", ex)

if __name__ == "__main__":
    main()
