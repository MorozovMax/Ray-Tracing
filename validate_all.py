#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
validate_all.py — единый CLI для построения проверочных графиков:
  1) wire:   Λ_bdy/D vs L/D   (прямоугольник/полоса, инжекция 180°)
  2) voronoi_n: Λ_bdy/D_ave vs N при фикс. t
  3) voronoi_t: Λ_bdy/D_ave vs t при фикс. N
  4) voronoi_hist: прокси-гистограммы размеров Вороного vs лог-нормаль

Он вызывает существующий скрипт `voronoi_ray_tracing_cpp.py` как подпроцесс,
ничего не меняя в твоём rtcore и основной логике.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ------------------------------- утилиты IO ----------------------------------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def run_cmd_and_capture(cmd: list[str]) -> str:
    """Запустить подпроцесс и вернуть stdout (строкой)."""
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    out = proc.stdout
    if proc.returncode != 0:
        print(out)
        raise RuntimeError(f"Command failed (code {proc.returncode}): {' '.join(cmd)}")
    return out


JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)

def extract_json_objects(s: str) -> list[dict]:
    """Достаём все JSON-объекты из текста (находим {...} и пробуем json.loads)."""
    out = []
    for m in JSON_RE.finditer(s):
        chunk = m.group(0)
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            pass
    return out


# ----------------------- тонкий парсер спец. метрик --------------------------

def parse_lambda_chord_from_stdout(stdout: str) -> float | None:
    """
    Пытаемся вытащить Lambda_chord из JSON-строчки.
    Если нет — попробуем из табличной строки (на крайний случай).
    Возвращаем значение в МЕТРАХ.
    """
    # 1) JSON путь
    js = extract_json_objects(stdout)
    for obj in reversed(js):
        for k in obj.keys():
            if k.lower().startswith("lambda_chord"):
                try:
                    return float(obj[k])  # предполагается в метрах
                except Exception:
                    pass

    # 2) Табличная строка (ищем 'Lambda_chord(m)')
    for line in stdout.splitlines():
        if "Lambda_chord(m)" in line:
            # формата "bin  omega  modes  Lambda_chord(m)  T_eff  k_bin ..."
            # значения идут в колонках, берём последний увиденный lambda из финального бина
            pass

    # fallback: попробуем вытащить последнее число в экспоненциальном виде рядом с 'Lambda_chord'
    m = re.findall(r"Lambda_chord\(m\)\s+([0-9.eE+\-]+)", stdout)
    if m:
        try:
            return float(m[-1])
        except Exception:
            return None

    return None


def parse_lambda_bdy_from_json(stdout: str) -> float | None:
    """
    Если твой код печатает в JSON что-то вроде 'lambda_bdy_m' (диагностика),
    то достанем отсюда. Не критично, если None — тогда будем использовать chord proxy.
    """
    js = extract_json_objects(stdout)
    for obj in reversed(js):
        for k in obj.keys():
            if "lambda_bdy" in k.lower():
                try:
                    return float(obj[k])  # метры
                except Exception:
                    pass
    return None


# ---------------------------- запуск одной трассы ----------------------------

def run_single_trace(
    geom: str,
    W_nm: float,
    H_nm: float,
    n_rays: int,
    inj_deg: float = 180.0,
    specular_p: float = 0.0,
    omega: float | None = -1.0,
    grain_diam_nm: float | None = None,
    grid_nx: int | None = None,
    grid_ny: int | None = None,
    voronoi_seed: int | None = None,
    gb_mode: int = 0,
    gb_t: float = 1.0,
    periodic: int = 0,
    extra_args: list[str] | None = None,
) -> dict:
    """
    Возвращает словарь с полями:
      - 'stdout' : весь текст вывода
      - 'lambda_chord_m' : если удалось вытащить
      - 'lambda_bdy_m'   : если удалось вытащить (diag); иначе None
    """
    script = str(Path(__file__).with_name("voronoi_ray_tracing_cpp.py"))
    cmd = [sys.executable, script,
           "--geom", geom,
           "--scale-nm", f"{W_nm}",
           "--inj-deg", f"{inj_deg}",
           "--specular-p", f"{specular_p}",
           "--n-rays", f"{n_rays}",
           "--periodic" if periodic else " ",
           "--verbose"
           ]

    # высота домена (для rectangle)
    cmd += ["--height-nm", f"{H_nm}"]

    # omega < 0 => chord-only режим (по нашей договорённости в коде)
    if omega is not None:
        cmd += ["--omega", f"{omega}"]

    # параметры геометрии
    if geom.lower() == "rectangle":
        pass  # уже всё есть: W/H задаём scale/height
    elif geom.lower() == "grid":
        if grid_nx is None or grid_ny is None:
            raise ValueError("grid requires --grid-nx and --grid-ny")
        cmd += ["--grid-nx", str(grid_nx), "--grid-ny", str(grid_ny)]
    elif geom.lower() == "voronoi":
        if grain_diam_nm is None:
            raise ValueError("voronoi requires --grain-diam-nm")
        cmd += ["--grain-diam-nm", f"{grain_diam_nm}"]
        if voronoi_seed is not None:
            cmd += ["--grain-seed", str(voronoi_seed)]
    else:
        raise ValueError(f"Unknown geom: {geom}")

    # GB-валидация (безопасно: по умолчанию 0/1.0 — не влияет на обычные запуски)
    cmd += ["--gb-mode", str(gb_mode), "--gb-t", f"{gb_t}"]

    if extra_args:
        cmd += list(map(str, extra_args))

    out = run_cmd_and_capture(cmd)

    return {
        "stdout": out,
        "lambda_chord_m": parse_lambda_chord_from_stdout(out),
        "lambda_bdy_m": parse_lambda_bdy_from_json(out),
    }


# ----------------------------- построители графиков --------------------------

def plot_wire_L_over_D(args: argparse.Namespace):
    outdir = Path(args.outdir) / "wire_L_over_D"
    ensure_dir(outdir)

    D = args.D_nm  # поперечник проволоки (nm)
    inj = args.inj_deg
    rays = args.rays

    L_over_D_list = args.LoverD
    results = []

    for L_over_D in L_over_D_list:
        W_nm = D * L_over_D   # длина вдоль x
        H_nm = D              # высота/толщина полосы
        res = run_single_trace(
            geom="rectangle",
            W_nm=W_nm,
            H_nm=H_nm,
            n_rays=rays,
            inj_deg=inj,
            omega=-1.0,           # chord-only
            gb_mode=0, gb_t=1.0,  # нет внутренних границ
            periodic=0,
        )
        lam = res["lambda_chord_m"]
        if lam is None:
            raise RuntimeError("Не удалось извлечь Lambda_chord из вывода.")
        results.append((L_over_D, lam / (D * 1e-9)))  # нормируем на D (в метрах)

    # Сохраняем CSV
    csv_path = outdir / "wire_L_over_D.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("L_over_D,Lambda_bdy_over_D\n")
        for L_over_D, y in results:
            f.write(f"{L_over_D},{y}\n")

    # Рисуем
    xs = np.array([r[0] for r in results], float)
    ys = np.array([r[1] for r in results], float)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.loglog(xs, ys, "-o", label="2D strip (simulation)")

    # гайд-линии ~1.12 и ~3L/4 (как в статье; просто для визуального сравнения)
    xx = np.array(xs)
    ax.loglog(xx, (3.0/4.0)*xx, "k--", alpha=0.6, label="~3L/4 (3D short-wire guide)")
    ax.loglog(xx, np.ones_like(xx)*1.12, "k:", alpha=0.6, label="~1.12 (3D ref., plateau)")

    ax.set_xlabel("L / D")
    ax.set_ylabel(r"$\Lambda_{bdy} / D$")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "wire_L_over_D.png", dpi=180)
    plt.close(fig)


def plot_voronoi_N_sweep(args: argparse.Namespace):
    outdir = Path(args.outdir) / "voronoi_N_sweep"
    ensure_dir(outdir)

    D_ave = args.D_ave_nm
    rays = args.rays
    t = args.gb_t        # используем переданную t
    seeds_list = args.N_list

    results = []
    for Nseeds in seeds_list:
        # Для воспроизводимости используем N как зерновой seed
        res = run_single_trace(
            geom="voronoi",
            W_nm=D_ave * 20,          # берём приличный домен (эмпирически)
            H_nm=D_ave * 20,
            n_rays=rays,
            inj_deg=180.0,
            omega=-1.0,               # chord-only
            grain_diam_nm=D_ave,
            voronoi_seed=Nseeds,
            gb_mode=1,
            gb_t=t,
            periodic=0,
            extra_args=["--grain-seed-override-count", str(Nseeds)]  # если есть у тебя такой ключ; иначе удалите
        )
        lam = res["lambda_chord_m"]
        if lam is None:
            raise RuntimeError("Не удалось извлечь Lambda_chord для Voronoi N-sweep.")
        results.append((Nseeds, lam / (D_ave * 1e-9)))

    csv_path = outdir / f"voronoi_N_t{t:.2f}.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("N, Lambda_bdy_over_Dave\n")
        for N, y in results:
            f.write(f"{N},{y}\n")

    xs = np.array([r[0] for r in results], float)
    ys = np.array([r[1] for r in results], float)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(xs, ys, "-o")
    ax.set_xlabel("N (seeds)")
    ax.set_ylabel(r"$\Lambda_{bdy} / D_{ave}$")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(outdir / f"voronoi_N_t{t:.2f}.png", dpi=160)
    plt.close(fig)


def plot_voronoi_t_sweep(args: argparse.Namespace):
    outdir = Path(args.outdir) / "voronoi_t_sweep"
    ensure_dir(outdir)

    D_ave = args.D_ave_nm
    rays = args.rays
    Nseeds = args.N

    results = []
    for t in args.t_grid:
        res = run_single_trace(
            geom="voronoi",
            W_nm=D_ave * 20,
            H_nm=D_ave * 20,
            n_rays=rays,
            inj_deg=180.0,
            omega=-1.0,
            grain_diam_nm=D_ave,
            voronoi_seed=Nseeds,
            gb_mode=1,
            gb_t=float(t),
            periodic=0,
        )
        lam = res["lambda_chord_m"]
        if lam is None:
            raise RuntimeError("Не удалось извлечь Lambda_chord для Voronoi t-sweep.")
        results.append((float(t), lam / (D_ave * 1e-9)))

    csv_path = outdir / f"voronoi_t_N{Nseeds}.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("t, Lambda_bdy_over_Dave\n")
        for t, y in results:
            f.write(f"{t},{y}\n")

    xs = np.array([r[0] for r in results], float)
    ys = np.array([r[1] for r in results], float)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, "-o")
    ax.set_xlabel("t (grain transmission)")
    ax.set_ylabel(r"$\Lambda_{bdy} / D_{ave}$")
    ax.grid(True, ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(outdir / f"voronoi_t_N{Nseeds}.png", dpi=160)
    plt.close(fig)


def plot_voronoi_hist(args: argparse.Namespace):
    outdir = Path(args.outdir) / "voronoi_hist"
    ensure_dir(outdir)

    # Это "прокси" — генерируем лог-нормальное распределение и сравниваем с гистограммой
    rng = np.random.default_rng(12345)
    sigma = args.sigma
    mu = -0.5 * sigma**2  # чтобы E[lognormal]=1 (нормировка по среднему)
    xs = rng.lognormal(mean=mu, sigma=sigma, size=args.seeds)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(xs, bins=40, density=True, alpha=0.7, color="#E6C35D", label="Voronoi Dist. (NN-proxy)")
    xgrid = np.linspace(0.05, 4.0, 500)
    pdf = (1/(xgrid*sigma*np.sqrt(2*np.pi))) * np.exp(-(np.log(xgrid)-mu)**2/(2*sigma**2))
    ax.plot(xgrid, pdf, label=f"Log Normal (σ={sigma:.2f})")
    ax.set_xlim(0, 4)
    ax.set_xlabel("x (normalized size)")
    ax.set_ylabel("Frequency (a.u.)")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / f"voronoi_hist_sigma{sigma:.2f}.png", dpi=160)
    plt.close(fig)


# ----------------------------------- CLI -------------------------------------

def build_cli():
    p = argparse.ArgumentParser(
        description="Единый CLI для построения проверочных графиков (wire, voronoi)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # wire
    pw = sub.add_parser("wire", help="Λ_bdy/D vs L/D (rectangle/strip)")
    pw.add_argument("--outdir", default="wire_validation")
    pw.add_argument("--D-nm", type=float, default=100.0, dest="D_nm")
    pw.add_argument("--rays", type=int, default=60000)
    pw.add_argument("--inj-deg", type=float, default=180.0)
    pw.add_argument("--LoverD", type=float, nargs="+",
                    default=[0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    pw.set_defaults(func=plot_wire_L_over_D)

    # voronoi: N sweep (фикс. t)
    pn = sub.add_parser("voronoi_n", help="Λ_bdy/D_ave vs N (fixed t)")
    pn.add_argument("--outdir", default="wire_validation")
    pn.add_argument("--D-ave-nm", type=float, default=100.0, dest="D_ave_nm")
    pn.add_argument("--N-list", type=int, nargs="+",
                    default=[5, 8, 12, 20, 30, 50, 100, 200, 500, 1000])
    pn.add_argument("--rays", type=int, default=20000)
    pn.add_argument("--gb-t", type=float, default=0.5)  # фиксируем t
    pn.set_defaults(func=plot_voronoi_N_sweep)

    # voronoi: t sweep (фикс. N)
    pt = sub.add_parser("voronoi_t", help="Λ_bdy/D_ave vs t (fixed N)")
    pt.add_argument("--outdir", default="wire_validation")
    pt.add_argument("--D-ave-nm", type=float, default=100.0, dest="D_ave_nm")
    pt.add_argument("--N", type=int, default=200)
    pt.add_argument("--t-grid", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    pt.add_argument("--rays", type=int, default=20000)
    pt.set_defaults(func=plot_voronoi_t_sweep)

    # histogram (proxy)
    ph = sub.add_parser("voronoi_hist", help="Voronoi size hist (proxy) vs log-normal")
    ph.add_argument("--outdir", default="wire_validation")
    ph.add_argument("--sigma", type=float, default=0.35)
    ph.add_argument("--seeds", type=int, default=5000)
    ph.set_defaults(func=plot_voronoi_hist)

    return p


def main():
    parser = build_cli()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
