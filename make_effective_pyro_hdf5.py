#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_effective_pyro.py

Утилита для генерации "эффективного" спектра для пирографита/графитовой фольги
на основе шаблонного phono3py HDF5 (например, kappa-m505050.hdf5 для Si).

Делает два шага:
1) Для заданной плотности ρ (г/см^3) подбирает масштаб mode_kappa так, чтобы
   интегральная κ_bulk совпала с экспериментальной λ(ρ) из статьи Nanomaterials.
2) (опционально) Подгружает ODF-файл для ближайшей плотности из папки PF_ODF
   и сохраняет несколько текстурных параметров в атрибутах HDF5.
"""

import argparse
import math
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import h5py

# импортируем функцию вычисления κ_bulk из твоего Ray Tracing скрипта
try:
    from voronoi_ray_tracing_cpp import compute_bulk_kappa_from_hdf5
except ImportError:
    # на случай, если модуль называется по-другому
    from voronoi_ray_tracing import compute_bulk_kappa_from_hdf5  # type: ignore


# --- 1. Целевая λ(ρ) из эксперимента --------------------------------------

def lambda_target_WmK(density_gcm3: float) -> float:
    """
    Приближённая зависимость λ(ρ) для графитовых фольг из статьи Nanomaterials.

    λ(ρ) ≈ 212.7 * ρ - 45.4  (W/mK),  ρ в г/см^3
    """
    return 212.7 * float(density_gcm3) - 45.4


# --- 2. Работа с ODF / PF-файлами -----------------------------------------

# соответствие "референсная плотность -> имя ODF-файла"
ODF_FILES: Dict[float, str] = {
    0.7:  "sample 0.7_odf.txt",
    1.3:  "sample 1.3_odf.txt",
    1.75: "sample 1.75_odf.txt",
}


def _find_odf_file(base_dir: Path, density_gcm3: float) -> Optional[Tuple[Path, float]]:
    """
    Для заданной плотности ρ находит ближайшую референсную плотность,
    для которой есть ODF-файл в PF_ODF, и возвращает (путь, ρ_ref).
    Если ничего не найдено – None.
    """
    pf_dir = base_dir / "PF_ODF"
    if not pf_dir.is_dir():
        return None

    # выбираем ближайшую плотность из известных ключей
    keys = np.array(sorted(ODF_FILES.keys()), float)
    idx = int(np.argmin(np.abs(keys - float(density_gcm3))))
    rho_ref = float(keys[idx])
    fname = ODF_FILES.get(rho_ref)
    if fname is None:
        return None

    path = pf_dir / fname
    if not path.is_file():
        return None
    return path, rho_ref


def _compute_odf_texture_stats(path: Path) -> Tuple[float, float, float]:
    """
    Очень простая "сводка" по ODF:
    - mean_value: среднее значение функции распределения
    - max_value:  максимум
    - texture_index: среднее от value^2 (аналог индекса текстуры)
    """
    values = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                val = float(parts[3])
            except ValueError:
                continue
            values.append(val)
    if not values:
        return float("nan"), float("nan"), float("nan")

    v = np.array(values, float)
    mean_v = float(np.mean(v))
    max_v = float(np.max(v))
    tex_index = float(np.mean(v**2))
    return mean_v, max_v, tex_index


# --- 3. Основная логика: сделать HDF5 для заданной плотности --------------

def make_effective_pyro(template_h5: Path,
                        out_h5: Path,
                        density_gcm3: float,
                        temperature: float = 300.0,
                        use_odf: bool = True) -> None:
    """
    Создаёт новый HDF5-файл с "эффективным" спектром для пирографита.

    1) Считаем текущую κ_bulk из template_h5 при температуре T.
    2) Считаем целевую λ_target(ρ) по экспериментальной зависимости.
    3) Масштабируем mode_kappa (или gamma) так, чтобы κ_bulk == λ_target.
    4) (опц.) Читаем ODF-файл и пишем в атрибуты несколько текстурных величин.
    """
    template_h5 = template_h5.resolve()
    out_h5 = out_h5.resolve()

    if not template_h5.is_file():
        raise FileNotFoundError(f"template HDF5 not found: {template_h5}")

    # 1. текущая κ_bulk
    k_bulk = compute_bulk_kappa_from_hdf5(str(template_h5), float(temperature))
    # 2. целевая λ(ρ)
    lam_target = lambda_target_WmK(density_gcm3)
    scale = lam_target / k_bulk

    print(f"[make_effective_pyro] template={template_h5.name}")
    print(f"  ρ = {density_gcm3:.3f} g/cm³")
    print(f"  κ_bulk(template) = {k_bulk:.3f} W/mK")
    print(f"  λ_target(ρ)      = {lam_target:.3f} W/mK")
    print(f"  scale factor     = {scale:.4f}")

    # 3. копируем HDF5 и масштабируем нужные поля
    with h5py.File(template_h5, "r") as fin, h5py.File(out_h5, "w") as fout:
        # скопировать все объекты верхнего уровня
        for name, obj in fin.items():
            fin.copy(obj, fout, name)
        # скопировать атрибуты
        for k, v in fin.attrs.items():
            fout.attrs[k] = v

        # масштабируем mode_kappa (если есть)
        if "mode_kappa" in fout:
            ds = fout["mode_kappa"]
            data = ds[...]
            data_scaled = data * scale
            ds[...] = data_scaled
            print("  scaled dataset 'mode_kappa'")
        elif "gamma" in fout:
            # κ ∝ 1/γ, поэтому для масштабирования κ умножаем τ или делим γ:
            ds = fout["gamma"]
            data = ds[...]
            data_scaled = data / scale
            ds[...] = data_scaled
            print("  scaled dataset 'gamma'")
        else:
            raise RuntimeError("Neither 'mode_kappa' nor 'gamma' found in template HDF5.")

        # масштабируем агрегированную κ, если она есть
        if "kappa" in fout:
            ds_k = fout["kappa"]
            kappa_data = ds_k[...]
            kappa_data_scaled = kappa_data * scale
            ds_k[...] = kappa_data_scaled
            print("  scaled dataset 'kappa'")

        # обновим/добавим некоторые атрибуты
        fout.attrs["material_effective"] = "pyrographite_mock"
        fout.attrs["density_gcm3"] = float(density_gcm3)
        fout.attrs["lambda_target_WmK_300K"] = float(lam_target)
        fout.attrs["scale_from_template"] = float(scale)
        fout.attrs["template_file"] = str(template_h5.name)

        # 4. если нужно, подмешиваем текстурную информацию из ODF
        base_dir = Path(__file__).resolve().parent
        if use_odf:
            odf_info = _find_odf_file(base_dir, density_gcm3)
            if odf_info is not None:
                odf_path, rho_ref = odf_info
                mean_v, max_v, tex_index = _compute_odf_texture_stats(odf_path)
                fout.attrs["odf_source_file"] = odf_path.name
                fout.attrs["odf_density_ref_gcm3"] = float(rho_ref)
                fout.attrs["odf_value_mean"] = float(mean_v)
                fout.attrs["odf_value_max"] = float(max_v)
                fout.attrs["odf_texture_index"] = float(tex_index)
                print(f"  ODF: using {odf_path.name} (ρ_ref = {rho_ref})")
                print(f"       mean={mean_v:.3f}, max={max_v:.3f}, TexIndex≈{tex_index:.3f}")
            else:
                print("  ODF: no PF_ODF folder or matching file found; skipping.")

    print(f"[make_effective_pyro] written {out_h5}")



def _cli():
    ap = argparse.ArgumentParser(
        description="Сделать 'эффективный' спектральный HDF5 для пирографита "
                    "на основе шаблонного phono3py HDF5 (обычно Si).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--template-hdf5", type=str, default="kappa-m505050.hdf5",
                    help="шаблонный HDF5-файл (например, kappa-m505050.hdf5 для Si)")
    ap.add_argument("--out-hdf5", type=str, default=None,
                    help="имя выходного HDF5-файла; если не задан, формируется автоматически")
    ap.add_argument("--density-gcm3", type=float, required=True,
                    help="плотность фольги / пирографита, г/см^3 (например, 0.7, 1.3, 1.75)")
    ap.add_argument("--temperature", type=float, default=300.0,
                    help="температура для нормировки спектра, K")
    ap.add_argument("--no-odf", action="store_true",
                    help="не читать ODF и не записывать текстурные атрибуты")

    args = ap.parse_args()

    template_h5 = Path(args.template_hdf5)
    if args.out_hdf5 is None:
        rho_str = str(args.density_gcm3).replace(".", "p")
        out_name = f"kappa-pgf-rho{rho_str}.hdf5"
        out_h5 = template_h5.with_name(out_name)
    else:
        out_h5 = Path(args.out_hdf5)

    make_effective_pyro(
        template_h5=template_h5,
        out_h5=out_h5,
        density_gcm3=args.density_gcm3,
        temperature=args.temperature,
        use_odf=(not args.no_odf),
    )


if __name__ == "__main__":
    _cli()
