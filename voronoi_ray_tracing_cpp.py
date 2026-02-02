
# -*- coding: utf-8 -*-
"""
voronoi_ray_tracing.py — chord/Teff patched
(see chat message for details)
"""
import sys, pathlib, os
sys.path.append(str(pathlib.Path(__file__).parent / "cpp_rtcore" / "build"))

import numpy as np
import rtcore

import json, math, argparse, csv
from dataclasses import dataclass, asdict, field
from typing import Callable, List, Tuple, Optional, Literal
import matplotlib.pyplot as plt

WIRE_VALIDATION_DIR = pathlib.Path("wire_validation")


try:
    from scipy.spatial import Voronoi
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    from numba import njit, prange
    NUMBA_OK = True
except Exception:
    NUMBA_OK = False

@dataclass
class Domain:
    width: float = 1.0
    height: float = 1.0

@dataclass
class RayConfig:
    start_y: float = 0.5
    theta_deg: float = 20.0
    max_bounces: int = 1000
    rng_seed: int = 7

@dataclass
class GBScattering:
    transmissivity: Callable[[float, Optional[float]], float]
    diffuse_on_reflection: bool = True
    diffuse_on_transmission: bool = True

@dataclass
class PorosityConfig:
    enabled: bool = False
    target_phi: float = 0.05          # целевая пористость по площади (пока только как справка)
    seed_fraction: float = 0.05       # доля сидов, которые станут порами
    pore_material_id: int = 2         # ID материала для пор (будем использовать позже)

    # НОВОЕ:
    variable_radii: bool = True  # включить распределение радиусов
    radius_mean_nm: Optional[float] = None  # средний радиус, если явно задан
    radius_sigma_rel: float = 0.3  # относительный разброс (30% от среднего)
    min_gap_factor: float = 0.1  # минимальный зазор как доля min(R_i,R_j)
@dataclass
class RoughnessConfig:
    enabled: bool = False
    stretch_axis: Literal["x", "y"] = "y"
    sigma_nm: float = 1.0             # RMS шероховатость (для будущих моделей типа Ziman)
    corr_length_nm: float = 10.0      # корреляционная длина
    p_smooth: float = 0.9             # спекулярность для «гладких» границ
    p_rough: float = 0.1              # спекулярность для «шероховатых» границ
    theta_tol_deg: float = 20.0       # какие границы считать вдоль растяжения

@dataclass
class TeffAnisoConfig:
    enabled: bool = False
    axis: Literal["x", "y"] = "x"   # ось текстуры
    theta_deg: float = 20.0         # окно для "параллельных" границ
    k_parallel: float = 1.0         # множитель для (1 - Teff) на параллельных ГБ
    k_perp: float = 1.0             # множитель для (1 - Teff) на поперечных ГБ

@dataclass
class SimConfig:
    domain: Domain
    n_grain_seeds: int = 80
    rng_seed: int = 42
    seed_mode: str = "uniform" # NEW: 'uniform' или 'optimized'
    aspect_ratio: float = 1.0  # NEW: AR >= 1.0
    rotate_deg: float = 0.0  # NEW: поворот уже растянутой структуры
    porosity: PorosityConfig = field(default_factory=PorosityConfig)
    roughness: RoughnessConfig = field(default_factory=RoughnessConfig)

Segment = Tuple[Tuple[float, float], Tuple[float, float]]

INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8
# те же коды, что в rtcore.hpp:
EDGE_INTERNAL, EDGE_LEFT, EDGE_RIGHT, EDGE_BOTTOM, EDGE_TOP, EDGE_PORE = 0, 1, 2, 3, 4, 5

def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n == 0 else v/n

def _edge_normal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    t = np.array([b[0]-a[0], b[1]-a[1]])
    n = np.array([-t[1], t[0]])
    return _unit(n)

def _cs_code(x, y, xmin, xmax, ymin, ymax):
    c = INSIDE
    if x < xmin: c |= LEFT
    elif x > xmax: c |= RIGHT
    if y < ymin: c |= BOTTOM
    elif y > ymax: c |= TOP
    return c

def _cohen_sutherland_clip(a, b, xmin=0, xmax=1, ymin=0, ymax=1) -> Optional[Segment]:
    x1, y1 = a; x2, y2 = b
    c1 = _cs_code(x1,y1,xmin,xmax,ymin,ymax)
    c2 = _cs_code(x2,y2,xmin,xmax,ymin,ymax)
    while True:
        if c1 == 0 and c2 == 0:
            return ( (x1,y1), (x2,y2) )
        if c1 & c2:
            return None
        co = c1 if c1 != 0 else c2
        if co & TOP:
            x = x1 + (x2-x1) * (ymax - y1) / (y2 - y1); y = ymax
        elif co & BOTTOM:
            x = x1 + (x2-x1) * (ymin - y1) / (y2 - y1); y = ymin
        elif co & RIGHT:
            y = y1 + (y2-y1) * (xmax - x1) / (x2 - x1); x = xmax
        else: # LEFT
            y = y1 + (y2-y1) * (xmin - x1) / (x2 - x1); x = xmin
        if co == c1:
            x1, y1 = x, y; c1 = _cs_code(x1,y1,xmin,xmax,ymin,ymax)
        else:
            x2, y2 = x, y; c2 = _cs_code(x2,y2,xmin,xmax,ymin,ymax)

def build_geometry(sim: SimConfig) -> Tuple[List[Segment], np.ndarray]:
    """
    Строим Вороной-геометрию (или fallback-сетку) и
    возвращаем:
      - список отрезков границ,
      - массив сидов (N×2) в физических координатах,
        которые дальше можно использовать для пор.
    """
    W, H = sim.domain.width, sim.domain.height
    rng = np.random.default_rng(sim.rng_seed)

    if SCIPY_AVAILABLE:
        # 1) сиды в физических координатах
        pts = _generate_voronoi_seeds(
            sim.domain,
            sim.n_grain_seeds,
            rng,
            seed_mode=sim.seed_mode,
        )

        # 2) анизотропная метрика: вытягиваем зёрна вдоль x
        ar = max(float(getattr(sim, "aspect_ratio", 1.0)), 1.0)

        # растяжение: x * AR, y / AR (det = 1 -> площадь сохраняется)
        S = np.array([[1.0 / ar, 0.0],
                      [0.0,      ar]], dtype=float)

        M    = S              # физика -> метрическое пространство
        Minv = np.linalg.inv(M)  # обратно: метрическое -> физика

        cx, cy = 0.5 * W, 0.5 * H
        center = np.array([cx, cy], float)

        # сиды в метрических координатах
        pts0  = pts - center
        pts_m = (M @ pts0.T).T + center

        vor = Voronoi(pts_m)

        edges: List[Segment] = []

        for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
            if v1 >= 0 and v2 >= 0:
                # конечное ребро: вершины в метрическом
                A_m = vor.vertices[v1]
                B_m = vor.vertices[v2]

                # обратно в физику
                A0 = A_m - center
                B0 = B_m - center
                A  = (Minv @ A0) + center
                B  = (Minv @ B0) + center

                seg = _cohen_sutherland_clip(
                    (float(A[0]), float(A[1])),
                    (float(B[0]), float(B[1])),
                    0.0, W, 0.0, H,
                )
                if seg:
                    edges.append(seg)
            else:
                # ребро, уходящее на бесконечность
                v_m = vor.vertices[v2] if v1 == -1 else vor.vertices[v1]
                p_m = vor.points[p1]
                q_m = vor.points[p2]

                d_m = q_m - p_m
                d_m = np.array([d_m[1], -d_m[0]], float)
                d_m = _unit(d_m)
                if np.dot(v_m - center, d_m) < 0.0:
                    d_m = -d_m

                far = 10 * max(W, H)
                A_m = v_m - far * d_m
                B_m = v_m + far * d_m

                A0 = A_m - center
                B0 = B_m - center
                A  = (Minv @ A0) + center
                B  = (Minv @ B0) + center

                seg = _cohen_sutherland_clip(
                    (float(A[0]), float(A[1])),
                    (float(B[0]), float(B[1])),
                    0.0, W, 0.0, H,
                )
                if seg:
                    edges.append(seg)

        return edges, pts

    # --- fallback без scipy: простая сетка ---
    edges: List[Segment] = []
    n = max(2, int(np.sqrt(sim.n_grain_seeds)))

    # вертикальные и горизонтальные границы
    for i in range(1, n):
        x = W * i / n
        edges.append(((x, 0.0), (x, H)))
        y = H * i / n
        edges.append(((0.0, y), (W, y)))

    # "зёрна" как центры ячеек n×n (чисто для пор)
    pts = []
    dx = W / n
    dy = H / n
    for ix in range(n):
        for iy in range(n):
            cx = (ix + 0.5) * dx
            cy = (iy + 0.5) * dy
            pts.append((cx, cy))
    seeds = np.array(pts, dtype=float)

    return edges, seeds


    # --- fallback без scipy: как было ---
    edges: List[Segment] = []
    n = max(2, int(np.sqrt(sim.n_grain_seeds)))
    for i in range(1, n):
        x = W * i / n; edges.append(((x, 0.0), (x, H)))
        y = H * i / n; edges.append(((0.0, y), (W, y)))
    return edges

def assign_pore_seeds(seed_points: np.ndarray,
                      cfg: SimConfig,
                      rng: np.random.Generator) -> np.ndarray:
    """
    Возвращает массив material_id для сидов:
    0 – обычное зерно, cfg.porosity.pore_material_id – пора.
    """
    n = seed_points.shape[0]
    mat_ids = np.zeros(n, dtype=int)

    if not cfg.porosity.enabled:
        return mat_ids

    n_pore = max(1, int(cfg.porosity.seed_fraction * n))
    pore_idx = rng.choice(n, size=n_pore, replace=False)
    mat_ids[pore_idx] = cfg.porosity.pore_material_id
    return mat_ids

import math
import numpy as np

def _poly_area_xy(xs, ys) -> float:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.size < 3:
        return 0.0
    # shoelace
    return 0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))

def pore_area_of(p) -> float:
    # shapely-like
    if hasattr(p, "area"):
        return float(p.area)

    # dict-like
    if isinstance(p, dict):
        if "area" in p:
            return float(p["area"])
        if {"cx", "cy", "r"}.issubset(p.keys()):
            r = float(p["r"])
            n = int(p.get("n_sides", 0) or 0)
            if n >= 3:
                return 0.5 * n * r * r * math.sin(2.0 * math.pi / n)
            return math.pi * r * r

    # tuple/list cases
    if isinstance(p, (tuple, list)):
        # case: (xs, ys)
        if len(p) == 2 and hasattr(p[0], "__len__") and hasattr(p[1], "__len__"):
            return _poly_area_xy(p[0], p[1])

        # case: [(x,y), (x,y), ...]
        if len(p) >= 3 and isinstance(p[0], (tuple, list)) and len(p[0]) == 2:
            xs = [v[0] for v in p]
            ys = [v[1] for v in p]
            return _poly_area_xy(xs, ys)

        # case: (cx, cy, r) or (cx, cy, r, n_sides)
        if len(p) in (3, 4) and all(isinstance(v, (int, float)) for v in p[:3]):
            r = float(p[2])
            if len(p) == 4:
                n = int(p[3])
                if n >= 3:
                    # area of regular n-gon with circumradius r
                    return 0.5 * n * r * r * math.sin(2.0 * math.pi / n)
            return math.pi * r * r

    return 0.0

def build_pores_non_overlapping(
    domain: Domain,
    rng: np.random.Generator,
    porosity: PorosityConfig,
    grain_seeds: np.ndarray,
    n_sides: int = 32,
):
    """
    Строим непересекающиеся «круглые» поры.

    Возвращаем:
      pore_edges : List[Segment]  — список отрезков ((x1,y1),(x2,y2)) для ядра
      pores      : List[(cx,cy,r)] — центры и радиусы пор (для отрисовки)
    """
    if (not porosity.enabled) or (porosity.target_phi <= 0.0):
        return [], []

    W, H = domain.width, domain.height
    area_domain = W * H
    target_area = porosity.target_phi * area_domain

    # кандидаты центров пор
    n_candidates = int(len(grain_seeds) * porosity.seed_fraction)
    if n_candidates <= 0:
        return [], []

    idx = rng.choice(len(grain_seeds), size=n_candidates, replace=False)
    centers = grain_seeds[idx]  # (n_candidates, 2)

    # средний радиус
    if porosity.radius_mean_nm is not None:
        r_mean = float(porosity.radius_mean_nm) * 1e-9  # nm -> m
    else:
        # если явно не задан — возьмём одинаковые радиусы,
        # задавая виртуальное число пор = n_candidates
        r_mean = math.sqrt(target_area / (math.pi * n_candidates))

    r_sigma_rel = float(porosity.radius_sigma_rel)
    min_gap_factor = float(porosity.min_gap_factor)

    pores = []          # список (cx,cy,r)
    pores_area = 0.0

    # перемешиваем кандидатов
    rng.shuffle(centers)

    for (cx, cy) in centers:
        if pores_area >= target_area * 1.05:
            break

        # генерируем радиус > 0
        if porosity.variable_radii:
            # логнормальный множитель вокруг 1.0
            for _ in range(8):
                scale = rng.lognormal(mean=0.0, sigma=r_sigma_rel)
                r = r_mean * scale
                if 0.05 * r_mean < r < 4.0 * r_mean:
                    break
            else:
                continue
        else:
            r = r_mean

        # чтобы круг не вылезал за домен
        if cx - r < 0.0 or cx + r > W or cy - r < 0.0 or cy + r > H:
            continue

        # проверяем пересечения с уже добавленными порами
        ok = True
        for (px, py, pr) in pores:
            dist = math.hypot(cx - px, cy - py)
            min_dist = r + pr + min_gap_factor * min(r, pr)
            if dist < min_dist:
                ok = False
                break
        if not ok:
            continue

        pores.append((cx, cy, r))
        pores_area += math.pi * r * r

    # превращаем каждую пору в многоугольник
    pore_edges: List[Segment] = []
    for (cx, cy, r) in pores:
        angles = np.linspace(0.0, 2.0 * math.pi, n_sides + 1)
        xs = cx + r * np.cos(angles)
        ys = cy + r * np.sin(angles)
        for i in range(n_sides):
            x1, y1 = xs[i],   ys[i]
            x2, y2 = xs[i+1], ys[i+1]
            pore_edges.append(((float(x1), float(y1)),
                               (float(x2), float(y2))))

    pore_area = sum(pore_area_of(p) for p in pores)
    achieved_phi = pore_area / (domain.width * domain.height)
    print(
        f"[porosity] target_phi={porosity.target_phi:.3f}, achieved_phi={achieved_phi:.3f}, pores={len(pores)}, segments={len(pore_edges)}")

    return pore_edges, pores



def infer_pore_radius_mean_nm_from_spectral_name(spectral_path: str) -> Optional[float]:
    name = os.path.basename(spectral_path).lower()
    # очень грубая, но контролируемая эвристика — ты можешь потом подправить числа
    if "rho1p3" in name or "rho1p30" in name or "rho_1p3" in name:
        return 200.0  # низкая плотность -> крупные поры
    if "rho1p75" in name or "rho_1p75" in name:
        return 120.0  # средняя плотность
    if "rho2p1" in name or "rho_2p1" in name or "rho2p10" in name:
        return 80.0   # высокая плотность -> мелкие поры
    return None

def _transform_edges_aniso_rotate(
    edges: List[Segment],
    domain: Domain,
    aspect_ratio: float,
    rotate_deg: float,
) -> Tuple[List[Segment], Domain]:
    """
    1) Растягиваем структуру вдоль оси x (AR=aspect_ratio) и вращаем на rotate_deg.
    2) После этого подгоняем bounding box рёбер под домен [0,W]×[0,H],
       чтобы не было пустых зон без зёрен.
    """
    W, H = domain.width, domain.height

    ar = float(aspect_ratio)
    if ar <= 0.0:
        ar = 1.0

    phi = math.radians(float(rotate_deg))
    c, s = math.cos(phi), math.sin(phi)

    # шаг 1: растяжение (area-preserving) + поворот вокруг центра
    S = np.array([[ar, 0.0],
                  [0.0, 1.0/ar]], dtype=float)
    R = np.array([[c, -s],
                  [s,  c]], dtype=float)
    M = R @ S

    cx, cy = 0.5 * W, 0.5 * H
    center = np.array([cx, cy], float)

    tmp_edges: List[Segment] = []
    xs, ys = [], []
    for (x1, y1), (x2, y2) in edges:
        p1 = np.array([x1, y1], float) - center
        p2 = np.array([x2, y2], float) - center
        p1t = (M @ p1) + center
        p2t = (M @ p2) + center
        tmp_edges.append(((float(p1t[0]), float(p1t[1])),
                          (float(p2t[0]), float(p2t[1]))))
        xs.extend([p1t[0], p2t[0]])
        ys.extend([p1t[1], p2t[1]])

    # шаг 2: аффинно растягиваем/сдвигаем всё в ровно тот же домен [0,W]×[0,H]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    # защита от вырожденных случаев
    if xmax <= xmin:
        sx = 1.0
    else:
        sx = W / (xmax - xmin)
    if ymax <= ymin:
        sy = 1.0
    else:
        sy = H / (ymax - ymin)

    final_edges: List[Segment] = []
    for (x1, y1), (x2, y2) in tmp_edges:
        x1n = (x1 - xmin) * sx
        x2n = (x2 - xmin) * sx
        y1n = (y1 - ymin) * sy
        y2n = (y2 - ymin) * sy
        final_edges.append(((float(x1n), float(y1n)),
                            (float(x2n), float(y2n))))

    # домен остаётся тем же
    return final_edges, domain


def _generate_voronoi_seeds_uniform(domain: Domain,
                                    n_seeds: int,
                                    rng: np.random.Generator) -> np.ndarray:
    """Равномерные seeds по прямоугольнику."""
    pts = rng.random((n_seeds, 2))
    pts[:, 0] *= domain.width
    pts[:, 1] *= domain.height
    return pts


def _generate_voronoi_seeds_optimized(
    domain: Domain,
    n_seeds: int,
    rng: np.random.Generator,
    sigma_ln: float = 0.7,
    grid_n: int = 16,
) -> np.ndarray:
    """
    'Оптимизированные' seeds через importance sampling по логнормальному
    полю интенсивности λ(x,y).

    1) строим логнормальное поле λ(x,y) на grid_n×grid_n, ln λ ~ N(μ, σ²),
       где σ = sigma_ln, μ выбран так, чтобы E[λ] = 1;
    2) для каждого seed:
         - выбираем ячейку с вероятностью ∝ λ;
         - внутри ячейки берём равномерную точку.
    """

    W, H = domain.width, domain.height
    nx = ny = grid_n

    # координаты центров ячеек (для информации, но можно и не использовать)
    xs = (np.arange(nx) + 0.5) / nx * W
    ys = (np.arange(ny) + 0.5) / ny * H
    X, Y = np.meshgrid(xs, ys)

    # логнормальная интенсивность с E[λ] = 1
    sigma = float(sigma_ln)
    mu = -0.5 * sigma * sigma
    log_lambda = rng.normal(loc=mu, scale=sigma, size=(ny, nx))
    lambdas = np.exp(log_lambda)

    # нормируем в вероятности выбора ячейки
    probs = lambdas.ravel().astype(np.float64)
    probs /= probs.sum()

    # выбираем ячейку для каждого seed
    cell_idx = rng.choice(nx * ny, size=n_seeds, p=probs)
    cx = cell_idx % nx
    cy = cell_idx // nx

    cell_w = W / nx
    cell_h = H / ny

    # равномерно внутри выбранной ячейки
    jitter_x = rng.random(n_seeds) * cell_w
    jitter_y = rng.random(n_seeds) * cell_h

    xs = cx * cell_w + jitter_x
    ys = cy * cell_h + jitter_y

    return np.column_stack([xs, ys])

def _generate_voronoi_seeds(domain: Domain,
                            n_seeds: int,
                            rng: np.random.Generator,
                            seed_mode: str = "uniform") -> np.ndarray:
    """Общий вход: seed_mode = 'uniform' или 'optimized'."""
    mode = seed_mode.lower()
    if mode == "uniform":
        return _generate_voronoi_seeds_uniform(domain, n_seeds, rng)
    elif mode == "optimized":
        return _generate_voronoi_seeds_optimized(domain, n_seeds, rng)
    else:
        raise ValueError(f"Unknown seed_mode={seed_mode!r}")

def _estimate_voronoi_equiv_diameters(domain: Domain,
                                      pts: np.ndarray,
                                      grid_nx: int = 200,
                                      grid_ny: int = 200) -> np.ndarray:
    """
    Приблизительная оценка распределения эквивалентных диаметров:
    - дискретизуем домен на grid_nx×grid_ny,
    - каждому пикселю приписываем ближайший seed,
    - считаем число пикселей на зерно,
    - D_i ∝ sqrt(count_i), x_i = D_i / <D>.
    """
    W, H = domain.width, domain.height
    xs = (np.arange(grid_nx) + 0.5) / grid_nx * W
    ys = (np.arange(grid_ny) + 0.5) / grid_ny * H
    X, Y = np.meshgrid(xs, ys)
    pix = np.column_stack([X.ravel(), Y.ravel()])  # P×2

    # расстояния до сидов
    diff = pts[:, None, :] - pix[None, :, :]       # N×P×2
    dist2 = np.sum(diff * diff, axis=2)            # N×P
    owners = np.argmin(dist2, axis=0)              # P

    counts = np.bincount(owners, minlength=pts.shape[0]).astype(np.float64)
    mask = counts > 0
    counts = counts[mask]

    D_equiv = np.sqrt(counts)
    D_mean = D_equiv.mean()
    x = D_equiv / D_mean
    return x

def build_geometry_grid(domain: "Domain",
                        target_d_nm: float,
                        jitter_nm: float = 0.0,
                        rng_seed: int = 0) -> "List[Segment]":
    import math
    rng = np.random.default_rng(int(rng_seed))

    W, H = float(domain.width), float(domain.height)
    d = float(target_d_nm) * 1e-9
    d = max(d, 1e-9)

    nx = max(1, int(round(W / d)))
    ny = max(1, int(round(H / d)))

    dx = W / nx
    dy = H / ny

    jx = float(jitter_nm) * 1e-9
    jy = float(jitter_nm) * 1e-9

    xs = [0.0]
    for k in range(1, nx):
        xk = k * dx
        if jx > 0.0:
            xk += rng.uniform(-jx, jx)
        xk = min(max(xk, 0.0), W)
        xs.append(xk)
    xs.append(W)
    xs = sorted(xs)

    ys = [0.0]
    for k in range(1, ny):
        yk = k * dy
        if jy > 0.0:
            yk += rng.uniform(-jy, jy)
        yk = min(max(yk, 0.0), H)
        ys.append(yk)
    ys.append(H)
    ys = sorted(ys)

    edges: "List[Segment]" = []
    edges.extend([((0.0, 0.0), (W, 0.0)),
                  ((W, 0.0), (W, H)),
                  ((W, H), (0.0, H)),
                  ((0.0, H), (0.0, 0.0))])
    for x in xs[1:-1]:
        edges.append(((x, 0.0), (x, H)))
    for y in ys[1:-1]:
        edges.append(((0.0, y), (W, y)))
    d_eff = math.sqrt(dx * dy)
    print(f"[grains] mode=grid; nx={nx}, ny={ny}; step≈{d_eff*1e9:.1f} nm (dx={dx*1e9:.1f}, dy={dy*1e9:.1f} nm)")
    return edges

def plot_geometry_only(
    edges: List[Segment],
    domain: Domain,
    out_path: str,
    edge_color: str = "#777777",
    sim_cfg: Optional[SimConfig] = None,
    show_roughness: bool = False,
    pore_edges: Optional[List[Segment]] = None,
    highlight_pores: bool = False,
):
    """
    Рисует геометрию зёрен.
    Если show_roughness=True и sim_cfg.roughness.enabled, границы
    раскрашиваются по локальной вероятности зеркального отражения p_spec.
    Иначе все рёбра рисуются одним цветом edge_color.
    """
    W, H = domain.width, domain.height
    Lcut2 = (0.8 * max(W, H)) ** 2  # порог по длине^2 – отсекаем длинные "шлейфы"

    fig, ax = plt.subplots(figsize=(7, 7))

    use_rough_vis = (
        show_roughness
        and (sim_cfg is not None)
        and (getattr(sim_cfg, "roughness", None) is not None)
        and sim_cfg.roughness.enabled
    )

    if use_rough_vis:
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors

        r = sim_cfg.roughness

        # Ось, вдоль которой нормали считаются "гладкими"
        if r.stretch_axis.lower() == "x":
            ax_x, ax_y = 1.0, 0.0
        else:
            ax_x, ax_y = 0.0, 1.0

        # порог по углу
        if r.theta_tol_deg <= 0.0:
            cos_tol = 1.0
        else:
            cos_tol = math.cos(math.radians(r.theta_tol_deg))

        vmin = float(min(r.p_rough, r.p_smooth))
        vmax = float(max(r.p_rough, r.p_smooth))
        if vmin == vmax:
            vmax = vmin + 1e-6

        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = cm.get_cmap("viridis")

        for (x1, y1), (x2, y2) in edges:
            dx = x2 - x1
            dy = y2 - y1
            if dx * dx + dy * dy > Lcut2:
                continue

            L = math.hypot(dx, dy)
            if L == 0.0:
                continue

            # tangent
            tx, ty = dx / L, dy / L
            # normal (одна из двух)
            nx, ny = -ty, tx

            # выравнивание нормали с осью roughness
            cosA = abs(nx * ax_x + ny * ax_y)

            # вес "гладкости" 0..1
            if cosA <= cos_tol:
                w = 0.0
            else:
                denom = 1.0 - cos_tol
                w = (cosA - cos_tol) / denom if denom > 0.0 else 1.0
                if w < 0.0:
                    w = 0.0
                elif w > 1.0:
                    w = 1.0

            p_spec = r.p_rough + (r.p_smooth - r.p_rough) * w
            color = cmap(norm(p_spec))

            ax.plot([x1, x2], [y1, y2], lw=0.8, color=color)

        # цветовая шкала по p_spec
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("specular probability $p_{\\mathrm{spec}}$")

    else:
        # Стандартная визуализация – все рёбра одним цветом
        for (x1, y1), (x2, y2) in edges:
            dx = x2 - x1
            dy = y2 - y1
            if dx * dx + dy * dy > Lcut2:
                continue
            ax.plot([x1, x2], [y1, y2], lw=0.8, color=edge_color)

    # рамка домена
    for (x1, y1), (x2, y2) in [
        ((0, 0), (W, 0)),
        ((W, 0), (W, H)),
        ((W, H), (0, H)),
        ((0, H), (0, 0)),
    ]:
        ax.plot([x1, x2], [y1, y2], lw=2, color=edge_color)

    # --- визуализация пор (если включена пористость и есть SimConfig) ---
    if (sim_cfg is not None) and sim_cfg.porosity.enabled:
        try:
            from matplotlib.patches import Circle

            pores_for_plot = getattr(sim_cfg, "pores_for_plot", None)

            if pores_for_plot is None:
                # если список пор не передали, пересоберём его тем же алгоритмом
                rng = np.random.default_rng(sim_cfg.rng_seed + 10000)
                grain_seeds = getattr(
                    sim_cfg,
                    "grain_seeds_for_plot",
                    _generate_voronoi_seeds(sim_cfg.domain,
                                            sim_cfg.n_grain_seeds,
                                            rng,
                                            seed_mode=sim_cfg.seed_mode),
                )
                _, pores_for_plot = build_pores_non_overlapping(
                    domain=domain,
                    rng=rng,
                    porosity=sim_cfg.porosity,
                    grain_seeds=grain_seeds,
                    n_sides=32,
                )

            for (cx, cy, r) in pores_for_plot:
                c = Circle(
                    (float(cx), float(cy)),
                    float(r),
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.7,
                    alpha=0.8,
                    hatch="///",
                )
                ax.add_patch(c)

        except Exception as e:
            print(f"[plot_geom] warning: failed to draw pores: {e}", file=sys.stderr)

    if highlight_pores and pore_edges:
        for (x1, y1), (x2, y2) in pore_edges:
            ax.plot([x1, x2], [y1, y2], lw=2.0, color="red")

    ax.set_aspect("equal")
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Grain structure")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def run_voronoi_dist_validation_cli(args):
    """
    Строит аналоги фиг. (a) и (b):
    гистограммы нормированного размера зерна x для
    - uniform seeds
    - optimized seeds
    поверх логнормали σ=0.35.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    out_dir = pathlib.Path("wire_validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    domain = Domain(width=float(args.width), height=float(args.height))
    n_seeds = int(args.grain_count)

    rng_uniform = np.random.default_rng(args.grain_seed)
    rng_opt = np.random.default_rng(args.grain_seed + 12345)

    # сиды
    pts_uniform = _generate_voronoi_seeds(domain, n_seeds, rng_uniform, "uniform")
    pts_opt = _generate_voronoi_seeds(domain, n_seeds, rng_opt, "optimized")

    # эквивалентные диаметры -> x
    x_uniform = _estimate_voronoi_equiv_diameters(
        domain, pts_uniform,
        grid_nx=args.voro_grid, grid_ny=args.voro_grid
    )
    x_opt = _estimate_voronoi_equiv_diameters(
        domain, pts_opt,
        grid_nx=args.voro_grid, grid_ny=args.voro_grid
    )

    log_sigma_uniform = np.log(x_uniform).std()
    log_sigma_opt = np.log(x_opt).std()
    if args.verbose:
        print(f"[voronoi-dist] std(log x) uniform   ≈ {log_sigma_uniform:.3f}")
        print(f"[voronoi-dist] std(log x) optimized ≈ {log_sigma_opt:.3f}")
    # параметры логнормали с mean=1 и σ=0.35
    sigma = 0.35
    mu = -0.5 * sigma * sigma

    bins = np.linspace(0.0, 4.0, 60)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)

    for ax, x_data, title in zip(
        axes,
        [x_uniform, x_opt],
        ["Voronoi Dist. (uniform seeds)", "Voronoi Dist. (optimized seeds)"],
    ):
        counts, bin_edges = np.histogram(x_data, bins=bins)
        bin_width = bin_edges[1] - bin_edges[0]
        total = counts.sum()

        # прямоугольные столбики как в статье
        ax.bar(
            bin_edges[:-1],  # левая граница каждого бина
            counts,
            width=bin_width,
            align="edge",
            edgecolor="black",
            linewidth=0.8,
            facecolor="#f2e2a0",  # мягкий «бежевый» как в статье
            label="Voronoi Dist."
        )

        xs = np.linspace(bins[0] + 1e-3, bins[-1], 400)
        pdf = (1.0 / (xs * sigma * math.sqrt(2.0 * math.pi))) * np.exp(
            - (np.log(xs) - mu) ** 2 / (2.0 * sigma * sigma)
        )
        pdf[xs <= 0.0] = 0.0
        scale = total * bin_width
        ax.plot(xs, pdf * scale, label=r"Log Normal Dist. ($\sigma=0.35$)")

        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel("x")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylabel("Frequency (a.u.)")
    fig.tight_layout()

    out_png = out_dir / "voronoi_grain_size_dist_uniform_vs_optimized.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    if args.verbose:
        print(f"[voronoi-dist] saved figure: {out_png}")

def _rectangle_edges_arrays_from_domain(domain: Domain):
    W = float(domain.width)
    H = float(domain.height)

    # 4 ребра: LEFT, RIGHT, BOTTOM, TOP
    edges_xy = np.array([
        [0.0, 0.0], [0.0, H],   # LEFT
        [W,   0.0], [W,   H],   # RIGHT
        [0.0, 0.0], [W,   0.0], # BOTTOM
        [0.0, H],   [W,   H],   # TOP
    ], dtype=np.float64)

    edges_kind = np.array(
        [EDGE_LEFT, EDGE_RIGHT, EDGE_BOTTOM, EDGE_TOP],
        dtype=np.int32
    )
    return edges_xy, edges_kind

def simulate_lambda_bdy_2d(L_over_D: float,
                           n_rays: int = 20000,
                           seed: int = 0) -> float:
    """
    Оценка Λ_bdy(L) в 2D прямоугольном проводе.

    Геометрия:
        0 <= x <= L, 0 <= y <= D, причём D=1, L = L_over_D * D.

    Алгоритм:
        - Лучи стартуют с левого торца x=0, y ~ U(0, D).
        - Угол θ к оси x берётся из косинусного закона в полупространство +x.
        - Трассируем до:
            * первого удара о боковую стенку (y=0 или y=D), либо
            * выхода через торец (x=0 или x=L),
          что случится раньше.
        - Λ_bdy = средняя длина пути до этого события.
    """
    import random, math, statistics

    random.seed(seed)
    D = 1.0
    L = L_over_D * D

    vals = []

    for _ in range(n_rays):
        # старт: левый торец
        x = 0.0
        y = random.random() * D

        # косинусный закон в полупространство +x:
        u = random.random()
        theta = math.acos(math.sqrt(u))     # cos(theta) >= 0
        if random.random() < 0.5:
            theta = -theta                  # вверх / вниз симметрично

        vx = math.cos(theta)
        vy = math.sin(theta)

        path = 0.0

        while True:
            t_candidates = []

            # правый торец
            if vx > 0.0:
                t = (L - x) / vx
                if t > 1e-12:
                    t_candidates.append((t, "R"))
            # левый торец (можем вернуться назад)
            if vx < 0.0:
                t = (0.0 - x) / vx
                if t > 1e-12:
                    t_candidates.append((t, "L"))
            # верхняя стенка
            if vy > 0.0:
                t = (D - y) / vy
                if t > 1e-12:
                    t_candidates.append((t, "T"))
            # нижняя стенка
            if vy < 0.0:
                t = (0.0 - y) / vy
                if t > 1e-12:
                    t_candidates.append((t, "B"))

            if not t_candidates:
                # численно-неожиданная ситуация — считаем, что вышли
                vals.append(path)
                break

            t, wall = min(t_candidates, key=lambda z: z[0])

            # дошли до ближайшей стены
            path += t
            x += vx * t
            y += vy * t

            # если это первая боковая стенка или торец — фиксируем Λ для этого луча
            vals.append(path)
            break

    return float(statistics.mean(vals))

def run_wire_validation_cli(args):
    """
    Запуск режима валидации nanowire:
    строит Λ_bdy / D_wire vs L / D_wire в 2D.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    WIRE_VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    # Точки по оси L/D — логарифмическая сетка 0.1 .. 1000, как в статье
    L_over_D_grid = np.logspace(-1, 3, 13)

    lambda_vals = []
    for i, LD in enumerate(L_over_D_grid):
        lam = simulate_lambda_bdy_2d(
            L_over_D=float(LD),
            n_rays=args.wire_rays,
            seed=args.ray_seed + i
        )
        lambda_vals.append(lam)
        if args.verbose:
            print(f"[wire] L/D={LD:7.3f}  Λ_bdy/D={lam:8.4f}")

    lambda_vals = np.array(lambda_vals, dtype=float)
    lambda_over_D = lambda_vals  # D=1 в нашей нормировке

    # Оценим насыщение по хвосту (большие L/D)
    mask_tail = L_over_D_grid >= 20.0
    if np.any(mask_tail):
        lambda_sat = float(lambda_over_D[mask_tail].mean())
    else:
        lambda_sat = float(lambda_over_D[-1])

    # --- рисуем график ---
    fig, ax = plt.subplots()

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Точки симуляции (красные кружки)
    ax.plot(
        L_over_D_grid,
        lambda_over_D,
        linestyle="none",
        marker="o",
        markersize=6,
        markerfacecolor="none",
        markeredgewidth=1.5,
        markeredgecolor="red",
        label="Simulation (2D)"
    )

    # Горизонтальная линия насыщения
    ax.axhline(
        lambda_sat,
        linewidth=2.0,
        label=fr"$\Lambda_{{\mathrm{{bdy}}}} \approx {lambda_sat:.2f} D_{{\mathrm{{wire}}}}$"
    )

    # Точечная линия Λ_bdy = 3L/4, как в статье (референсная 3D формула)
    L_line = np.logspace(-1, 1.5, 200)
    y_line = 0.75 * L_line
    ax.plot(
        L_line,
        y_line,
        linestyle="dotted",
        linewidth=2.0,
        label=r"$\Lambda_{\mathrm{bdy}} = 3L/4$"
    )

    ax.set_xlabel(r"$L / D_{\mathrm{wire}}$")
    ax.set_ylabel(r"$\Lambda_{\mathrm{bdy}} / D_{\mathrm{wire}}$")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_png = WIRE_VALIDATION_DIR / "lambda_bdy_vs_LoverD_2D.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    # Сохраним и сырые данные (CSV)
    out_csv = WIRE_VALIDATION_DIR / "lambda_bdy_vs_LoverD_2D.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["L_over_D", "Lambda_bdy_over_D"])
        for LD, val in zip(L_over_D_grid, lambda_over_D):
            w.writerow([float(LD), float(val)])

    if args.verbose:
        print(f"[wire] saturation ≈ {lambda_sat:.3f} D_wire")
        print(f"[wire] saved figure: {out_png}")
        print(f"[wire] saved data:   {out_csv}")

def simulate_lambda_bdy_poly_2d(
    N: int,
    t_trans: float,
    n_rays: int = 20000,
    seed: int = 0,
    max_steps: int = 10000,
) -> float:
    """
    2D-модель поликристалла с периодическими ГУ.

    Квадрат [0,N]×[0,N], разбитый на N×N ячеек (D_ave = 1).
    ВСЕ линии x = целое и y = целое (включая 0 и N) считаются
    зернограничными интерфейсами. Внешних поглощающих стенок нет:
    координаты x,y берутся по модулю N (periodic BC).

    t_trans: вероятность пройти через ГРАНИЦУ без рассеяния.
             С вероятностью (1 - t_trans) на пересечении границы
             происходит граничное рассеяние, и свободный пробег
             Λ_bdy для данного луча = длина пути от старта до этого события.

    Функция возвращает <Λ_bdy> / D_ave, при D_ave = 1 это просто
    средняя длина пути до первого grain-boundary scattering.
    """
    import random, math, statistics

    if not (0.0 <= t_trans <= 1.0):
        raise ValueError("t_trans must be in [0, 1].")
    # чтобы t_trans = 1 не приводил к бесконечному MFP
    if t_trans == 1.0:
        t_eff = 1.0 - 1e-6
    else:
        t_eff = t_trans

    random.seed(seed)
    L = float(N)        # D_ave = 1 => L = N
    eps = 1e-12

    samples = []

    for _ in range(n_rays):
        # случайная стартовая точка
        x = random.random() * L
        y = random.random() * L

        # изотропное направление в 2D
        theta = 2.0 * math.pi * random.random()
        vx = math.cos(theta)
        vy = math.sin(theta)
        # избежим совсем нулевых скоростей
        if abs(vx) < 1e-15:
            vx = math.copysign(1e-15, vx if vx != 0.0 else 1.0)
        if abs(vy) < 1e-15:
            vy = math.copysign(1e-15, vy if vy != 0.0 else 1.0)

        path = 0.0

        for _step in range(max_steps):
            t_candidates = []

            # расстояние до ближайшей вертикальной границы (x = целое)
            if vx > 0.0:
                # следующий integer-слой справа
                x_plane = math.floor(x + eps) + 1.0
                tx = (x_plane - x) / vx
                if tx > eps:
                    t_candidates.append(tx)
            else:  # vx < 0
                x_plane = math.floor(x - eps) * 1.0
                tx = (x_plane - x) / vx
                if tx > eps:
                    t_candidates.append(tx)

            # расстояние до ближайшей горизонтальной границы (y = целое)
            if vy > 0.0:
                y_plane = math.floor(y + eps) + 1.0
                ty = (y_plane - y) / vy
                if ty > eps:
                    t_candidates.append(ty)
            else:  # vy < 0
                y_plane = math.floor(y - eps) * 1.0
                ty = (y_plane - y) / vy
                if ty > eps:
                    t_candidates.append(ty)

            if not t_candidates:
                # численно странная ситуация — спасаемся тем, что считаем текущий путь
                samples.append(path)
                break

            tmin = min(t_candidates)

            # шаг до ближайшей границы
            path += tmin
            x += vx * tmin
            y += vy * tmin

            # периодические ГУ
            x = x % L
            y = y % L

            # на ЭТОЙ границе решаем: рассеяние или проход
            if random.random() < (1.0 - t_eff):
                # произошло grain-boundary scattering -> фиксируем MFP
                samples.append(path)
                break
            # иначе: передача через границу, продолжаем луч

        else:
            # достигнут max_steps без события: добавим усечённый путь
            samples.append(path)

    return float(statistics.mean(samples))

def simulate_lambda_bdy_poly_2d_nonperiodic(
    N: int,
    t_trans: float,
    n_rays: int = 20000,
    seed: int = 0,
) -> float:
    """
    Старая непериодическая версия:
    квадрат [0,N]×[0,N], D_ave=1.
    Внешние стены x=0,N, y=0,N - тоже "убивающие" границы.
    При пересечении внутренней границы:
      - с вер-тью 1-t_trans происходит рассеяние -> конец пробега,
      - с вер-тью t_trans луч проходит через границу.
    При выходе за внешний квадрат луч прекращается (граница образца).
    Возвращает <Λ> / D_ave.
    """
    import random, math, statistics

    random.seed(seed)
    L = float(N)
    eps = 1e-12

    vals = []

    for _ in range(n_rays):
        x = random.random() * L
        y = random.random() * L

        theta = 2.0 * math.pi * random.random()
        vx = math.cos(theta)
        vy = math.sin(theta)
        if abs(vx) < 1e-15:
            vx = math.copysign(1e-15, vx if vx != 0.0 else 1.0)
        if abs(vy) < 1e-15:
            vy = math.copysign(1e-15, vy if vy != 0.0 else 1.0)

        path = 0.0

        while True:
            t_candidates = []

            # расстояние до вертикальной плоскости (x = целое)
            if vx > 0.0:
                i_next = math.floor(x + eps) + 1
                if i_next > N:
                    i_next = N
                tx = (i_next - x) / vx
                if tx > eps:
                    t_candidates.append((tx, "V", i_next))
            else:
                i_next = math.ceil(x - eps) - 1
                if i_next < 0:
                    i_next = 0
                tx = (i_next - x) / vx
                if tx > eps:
                    t_candidates.append((tx, "V", i_next))

            # расстояние до горизонтальной плоскости (y = целое)
            if vy > 0.0:
                j_next = math.floor(y + eps) + 1
                if j_next > N:
                    j_next = N
                ty = (j_next - y) / vy
                if ty > eps:
                    t_candidates.append((ty, "H", j_next))
            else:
                j_next = math.ceil(y - eps) - 1
                if j_next < 0:
                    j_next = 0
                ty = (j_next - y) / vy
                if ty > eps:
                    t_candidates.append((ty, "H", j_next))

            if not t_candidates:
                vals.append(path)
                break

            tmin, kind, idx = min(t_candidates, key=lambda z: z[0])

            path += tmin
            x += vx * tmin
            y += vy * tmin

            x = min(max(x, 0.0), L)
            y = min(max(y, 0.0), L)

            # внешняя стена?
            is_outer = (
                (kind == "V" and (idx == 0 or idx == N)) or
                (kind == "H" and (idx == 0 or idx == N))
            )
            if is_outer:
                vals.append(path)
                break

            # внутренняя граница
            if random.random() < (1.0 - t_trans):
                # граничное рассеяние
                vals.append(path)
                break
            # иначе — прошли, продолжаем

    return float(statistics.mean(vals))

def simulate_lambda_bdy_poly_2d_wrapper(
    N: int,
    t_trans: float,
    n_rays: int,
    seed: int,
    periodic_for_t_lt_1: bool = True,
) -> float:
    """
    Обёртка над двумя моделями:
      - для 0 <= t < 1: периодический bulk (только внутренние границы),
      - для t == 1: конечный куб с внешними стенками.
    """
    if periodic_for_t_lt_1 and t_trans < 1.0:
        return simulate_lambda_bdy_poly_2d(
            N=N,
            t_trans=t_trans,
            n_rays=n_rays,
            seed=seed,
        )
    else:
        # t == 1 или periodic выключен -> непериодическая модель
        return simulate_lambda_bdy_poly_2d_nonperiodic(
            N=N,
            t_trans=t_trans,
            n_rays=n_rays,
            seed=seed,
        )

def run_bulk_validation_cli(args):
    """
    Строит два графика (аналог рисунка из статьи):

    (a) Λ_bdy / D_ave vs N для t = 0.1, 0.5, 0.8 (логарифмическая ось N).
        Здесь Λ_bdy = Λ_total(t) - Λ_total(t=0).
    (b) Λ_bdy / D_ave vs t при фиксированном большом N (аналог правой панели).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    WIRE_VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- (a) Λ_bdy / D_ave vs N ----------
    Ns = np.array([3, 10, 30, 100, 300, 1000], dtype=int)
    ts = [0.1, 0.5, 0.8]
    markers = ["o", "s", "D"]
    labels = [r"$t=0.1$", r"$t=0.5$", r"$t=0.8$"]

    # baseline: Λ_total при t=0 (только внешняя геометрия)
    lambda0_by_N = []
    for i, N in enumerate(Ns):
        lam0 = simulate_lambda_bdy_poly_2d_wrapper(
            N=int(N),
            t_trans=0.0,
            n_rays=args.bulk_rays,
            seed=args.ray_seed + 1000 + i,
        )
        lambda0_by_N.append(lam0)
        if args.verbose:
            print(f"[bulk-a] baseline t=0, N={N:4d} -> Λ0/D_ave={lam0:.4f}")
    lambda0_by_N = np.array(lambda0_by_N, dtype=float)

    # значения Λ_total и Λ_bdy = Λ_total - Λ0 для разных t
    lambda_total_a = {t_val: [] for t_val in ts}
    lambda_bdy_a   = {t_val: [] for t_val in ts}

    for t_idx, t_val in enumerate(ts):
        for i, N in enumerate(Ns):
            lam_tot = simulate_lambda_bdy_poly_2d_wrapper(
                N=int(N),
                t_trans=float(t_val),
                n_rays=args.bulk_rays,
                seed=args.ray_seed + 2000 * (t_idx + 1) + i,
            )
            lambda_total_a[t_val].append(lam_tot)

            # вычитаем baseline; на всякий случай клипуем к нулю
            lam_bdy = max(lam_tot - lambda0_by_N[i], 0.0)
            lambda_bdy_a[t_val].append(lam_bdy)

            if args.verbose:
                print(f"[bulk-a] t={t_val:.2f}, N={N:4d} "
                      f"-> Λ_total={lam_tot:.4f}, Λ_bdy={lam_bdy:.4f}")

    # График (a): рисуем ИМЕННО Λ_bdy / D_ave
    fig, ax = plt.subplots()
    ax.set_xscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel(r"$\Lambda_{\mathrm{bdy}} / D_{\mathrm{ave}}$")

    for t_idx, t_val in enumerate(ts):
        ax.plot(
            Ns,
            lambda_bdy_a[t_val],
            marker=markers[t_idx],
            linestyle="-",
            label=labels[t_idx],
        )

    ax.set_ylim(0.0, 5.0)
    ax.legend(loc="upper left")
    fig.tight_layout()

    out_png_a = WIRE_VALIDATION_DIR / "bulk_lambda_bdy_vs_N_2D.png"
    fig.savefig(out_png_a, dpi=300)
    plt.close(fig)

    # CSV для (a): и baseline, и total, и bdy
    out_csv_a = WIRE_VALIDATION_DIR / "bulk_lambda_bdy_vs_N_2D.csv"
    with open(out_csv_a, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["N", "Lambda0_total"] \
                 + [f"Lambda_total_t_{t_val:g}" for t_val in ts] \
                 + [f"Lambda_bdy_t_{t_val:g}" for t_val in ts]
        w.writerow(header)
        for idx, N in enumerate(Ns):
            row = [int(N), float(lambda0_by_N[idx])]
            row += [float(lambda_total_a[t_val][idx]) for t_val in ts]
            row += [float(lambda_bdy_a[t_val][idx])   for t_val in ts]
            w.writerow(row)

    # ---------- (b) Λ_bdy / D_ave vs t при фиксированном N ----------
    N_fixed = int(args.bulk_N_fixed)
    t_values = np.linspace(0.0, 1.0, 11)  # 0, 0.1, ..., 1.0

    # baseline для этого N
    lambda0_fixed = simulate_lambda_bdy_poly_2d_wrapper(
        N=N_fixed,
        t_trans=0.0,
        n_rays=args.bulk_rays,
        seed=args.ray_seed + 5000,
    )
    if args.verbose:
        print(f"[bulk-b] baseline t=0, N={N_fixed} -> Λ0/D_ave={lambda0_fixed:.4f}")

    lambda_total_b = []
    lambda_bdy_b   = []

    for j, t_val in enumerate(t_values):
        lam_tot = simulate_lambda_bdy_poly_2d_wrapper(
            N=N_fixed,
            t_trans=float(t_val),
            n_rays=args.bulk_rays,
            seed=args.ray_seed + 6000 + j,
        )
        lambda_total_b.append(lam_tot)
        lam_bdy = max(lam_tot - lambda0_fixed, 0.0)
        lambda_bdy_b.append(lam_bdy)

        if args.verbose:
            print(f"[bulk-b] N={N_fixed}, t={t_val:.2f} "
                  f"-> Λ_total={lam_tot:.4f}, Λ_bdy={lam_bdy:.4f}")

    # График (b): рисуем Λ_bdy / D_ave как функцию t
    fig, ax = plt.subplots()
    ax.plot(
        t_values,
        lambda_bdy_b,
        marker="o",
        linestyle="-",
    )
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\Lambda_{\mathrm{bdy}} / D_{\mathrm{ave}}$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()

    out_png_b = WIRE_VALIDATION_DIR / "bulk_lambda_bdy_vs_t_2D.png"
    fig.savefig(out_png_b, dpi=300)
    plt.close(fig)

    # CSV для (b): total и bdy
    out_csv_b = WIRE_VALIDATION_DIR / "bulk_lambda_bdy_vs_t_2D.csv"
    with open(out_csv_b, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "Lambda_total", "Lambda_bdy"])
        for t_val, lam_tot, lam_bdy in zip(t_values, lambda_total_b, lambda_bdy_b):
            w.writerow([float(t_val), float(lam_tot), float(lam_bdy)])

    if args.verbose:
        print(f"[bulk] saved (a): {out_png_a}")
        print(f"[bulk] saved (b): {out_png_b}")
        print(f"[bulk] CSV (a):  {out_csv_a}")
        print(f"[bulk] CSV (b):  {out_csv_b}")



def _ray_seg_intersection(p: np.ndarray, d: np.ndarray, a: np.ndarray, b: np.ndarray):
    M = np.column_stack((d, -(b-a)))
    try:
        uv = np.linalg.solve(M, a-p)
    except np.linalg.LinAlgError:
        return None, None
    u, v = float(uv[0]), float(uv[1])
    if u > 1e-12 and 0.0 <= v <= 1.0:
        return u, v
    return None, None

def _diffuse_halfspace(rng: np.random.Generator, axis_dir: np.ndarray) -> np.ndarray:
    phi0 = math.atan2(axis_dir[1], axis_dir[0])
    delta = rng.uniform(-math.pi/2, math.pi/2)
    return _unit(np.array([math.cos(phi0+delta), math.sin(phi0+delta)]))

@dataclass
class RayResult:
    outcome: str
    length: float
    x_advance: float
    n_hits: int
    free_paths: List[float]

def trace_single_ray(edges: List[Segment], domain: Domain,
                     ray_cfg: RayConfig, gb: GBScattering,
                     omega: Optional[float]=None) -> RayResult:
    rng = np.random.default_rng(ray_cfg.rng_seed)
    W, H = domain.width, domain.height
    borders: List[Segment] = [((0,0),(W,0)),((W,0),(W,H)),((W,H),(0,H)),((0,H),(0,0))]
    all_segments = edges + borders
    normals = [ _edge_normal(np.array(s[0]), np.array(s[1])) for s in all_segments ]

    p = np.array([1e-12, ray_cfg.start_y], float)
    theta = math.radians(ray_cfg.theta_deg)
    d = _unit(np.array([math.cos(theta), math.sin(theta)], float))

    length = 0.0; x0 = p[0]; free_paths: List[float] = []
    for _ in range(ray_cfg.max_bounces):
        best = None
        for i, seg in enumerate(all_segments):
            a = np.array(seg[0], float); b = np.array(seg[1], float)
            u, v = _ray_seg_intersection(p, d, a, b)
            if u is None: continue
            if best is None or u < best[0]: best = (u, i)
        if best is None:
            return RayResult('no_intersection', length, p[0]-x0, len(free_paths), free_paths)

        u, idx = best
        step = float(u); length += step; free_paths.append(step)
        p_next = p + step*d

        a, b = np.array(all_segments[idx][0]), np.array(all_segments[idx][1])
        if abs(a[0]-b[0])<1e-12 and abs(a[0]-W)<1e-12:
            return RayResult('transmitted', length, p_next[0]-x0, len(free_paths), free_paths)
        if abs(a[0]-b[0])<1e-12 and abs(a[0]-0.0)<1e-12:
            return RayResult('reflected',   length, p_next[0]-x0, len(free_paths), free_paths)

        if abs(a[1]-b[1])<1e-12 and (abs(a[1]-0.0)<1e-12 or abs(a[1]-H)<1e-12):
            n = normals[idx]
            d = _diffuse_halfspace(rng, n if np.dot(d,n)<0 else -n)
            p = p_next + 1e-9*d
            continue

        n = normals[idx]; n_use = n if np.dot(d,n)<0 else -n
        if rng.random() < 0.5:
            d = _diffuse_halfspace(rng, -n_use)
        else:
            d = _diffuse_halfspace(rng, n_use)
        p = p_next + 1e-9*d

    return RayResult('max_bounces', length, p[0]-x0, len(free_paths), free_paths)

def trace_many_rays_batch_cpp(
    W, H,
    edges_xy: np.ndarray,
    edges_kind: np.ndarray,
    n_rays: int,
    inj_min_rad, inj_max_rad,
    start_y_min, start_y_max,
    max_bounces: int,
    periodic: int,
    specular_p: float,
    omega: float, omega_max: float,
    t_gamma: float,
    seed_base: int,
    rough_cfg: Optional[RoughnessConfig] = None,
    teff_cfg: Optional[TeffAnisoConfig] = None,   # NEW
):

    p = rtcore.RTParams()
    p.W, p.H = float(W), float(H)
    p.inj_min_rad, p.inj_max_rad = float(inj_min_rad), float(inj_max_rad)
    p.start_y_min, p.start_y_max = float(start_y_min), float(start_y_max)
    p.max_bounces = int(max_bounces)
    p.periodic    = int(periodic)
    p.specular_p  = float(specular_p)
    p.omega, p.omega_max = float(omega), float(omega_max)
    p.t_gamma = float(t_gamma)
    p.seed_base = int(seed_base)

    p.chord_first_hit = 0
    p.teff_analytic   = 0

    # --- NEW: anisotropic roughness parameters ---
    if (rough_cfg is not None) and rough_cfg.enabled:
        p.rough_enabled = 1
        if rough_cfg.stretch_axis.lower() == "x":
            p.rough_axis_x, p.rough_axis_y = 1.0, 0.0
        else:
            p.rough_axis_x, p.rough_axis_y = 0.0, 1.0
        p.rough_p_smooth  = float(rough_cfg.p_smooth)
        p.rough_p_rough   = float(rough_cfg.p_rough)
        p.rough_theta_deg = float(rough_cfg.theta_tol_deg)
    else:
        p.rough_enabled   = 0
        p.rough_axis_x    = 1.0
        p.rough_axis_y    = 0.0
        p.rough_p_smooth  = float(specular_p)
        p.rough_p_rough   = float(specular_p)
        p.rough_theta_deg = 0.0

    # --- NEW: anisotropic T_eff parameters ---
    if (teff_cfg is not None) and teff_cfg.enabled:
        p.teff_aniso_enabled = 1
        if teff_cfg.axis.lower() == "x":
            p.teff_axis_x, p.teff_axis_y = 1.0, 0.0
        else:
            p.teff_axis_x, p.teff_axis_y = 0.0, 1.0
        p.teff_theta_deg  = float(teff_cfg.theta_deg)
        p.teff_k_parallel = float(teff_cfg.k_parallel)
        p.teff_k_perp     = float(teff_cfg.k_perp)
    else:
        p.teff_aniso_enabled = 0
        p.teff_axis_x, p.teff_axis_y = 1.0, 0.0
        p.teff_theta_deg  = 0.0
        p.teff_k_parallel = 1.0
        p.teff_k_perp     = 1.0

    # --- END NEW ---

    return rtcore.trace_many_rays_batch(
        edges_xy.astype(np.float64, copy=False),
        edges_kind.astype(np.int32,  copy=False),
        int(n_rays),
        p
    )


def _as_scalar(x):
    try:
        import numpy as _np
        a = _np.asarray(x)
        return float(a.sum()) if a.ndim > 0 else float(a)
    except Exception:
        return float(x)

def _pick(res: dict, names, default=0.0):
    """Взять res[name] по любому из синонимов; вернуть default если нет."""
    for n in names:
        if n in res:
            return res[n]
    return default

def chord_from_cpp(domain: Domain, edges_xy, edges_kind,
                   n_rays, inj_min, inj_max, seed, periodic) -> float:
    # omega<0  => tprob=1 (только геометрия)
    res = trace_many_rays_batch_cpp(
        domain.width, domain.height,
        edges_xy, edges_kind,
        n_rays,
        inj_min, inj_max,
        0.0, domain.height,
        1000,
        1 if periodic else 0,
        0.0,
        -1.0, 0.0, 1.0,
        seed_base=seed,
        rough_cfg=None,
        teff_cfg=None
    )
    sum_ch = _as_scalar(_pick(res, ["sum_chord", "sumChord"]))
    cnt_ch = _as_scalar(_pick(res, ["count_chord", "cntChord", "n_chord"]))
    return sum_ch / cnt_ch if cnt_ch > 0 else float("nan")

def run_cpp_batch(domain: Domain, edges_xy, edges_kind,
                  n_rays, inj_min, inj_max, seed, periodic, specular_p,
                  omega, omega_max, t_gamma,
                  rough_cfg: Optional[RoughnessConfig] = None,
                  teff_cfg: Optional[TeffAnisoConfig] = None):   # NEW
    res = trace_many_rays_batch_cpp(
        domain.width, domain.height,
        edges_xy, edges_kind,
        n_rays,
        inj_min, inj_max,
        0.0, domain.height,
        1000,
        1 if periodic else 0,
        float(specular_p),
        float(omega) if omega is not None else -1.0,
        float(omega_max),
        float(t_gamma),
        seed,
        rough_cfg=rough_cfg,
        teff_cfg=teff_cfg  # NEW
    )

    # --- временный вывод, поможет сразу увидеть реальные имена ключей
    # print("[dbg] rtcore keys:", sorted(res.keys()))

    sum_ch = _as_scalar(_pick(res, ["sum_chord", "sumChord"]))
    cnt_ch = _as_scalar(_pick(res, ["count_chord", "cntChord", "n_chord"]))
    chord  = sum_ch / max(1.0, cnt_ch)

    mean_x = _as_scalar(_pick(res, ["sum_xadv", "sumXAdvance"])) / max(1.0, float(n_rays))

    hits_total  = int(_as_scalar(_pick(res, ["hits_internal", "internal_hits", "n_hits_internal"])))
    trans_total = int(_as_scalar(_pick(res, ["trans_internal", "internal_trans", "n_trans_internal"])))
    hits_pore = int(_as_scalar(_pick(res, ["hits_pore"]))) if "hits_pore" in res else 0

    tr = int(_as_scalar(_pick(res, ["transmitted", "n_transmitted", "right_exits"])))
    rf = int(_as_scalar(_pick(res, ["reflected", "n_reflected", "left_exits"])))

    return chord, mean_x, tr, rf, hits_total, trans_total, hits_pore


def estimate_chord_geometry(domain, edges_xy, edges_kind,
                            n_rays, inj_min, inj_max, seed,
                            periodic) -> float:
    return chord_from_cpp(domain, edges_xy, edges_kind, n_rays, inj_min, inj_max, seed, periodic)


def run_numba_batch(domain, edges_xy, edges_kind, n_rays,
                    inj_min, inj_max, seed, periodic, specular_p,
                    omega, omega_max, t_gamma):
    return run_cpp_batch(domain, edges_xy, edges_kind, n_rays,
                         inj_min, inj_max, seed, periodic, specular_p,
                         omega, omega_max, t_gamma,
                         rough_cfg=None, teff_cfg=None)



def _kappa_comp_from_diag(xx, yy, zz, comp: str):
    """Return selected component from diagonal terms (arrays of same shape)."""
    comp = (comp or "inplane").lower()
    if comp == "xx":
        return xx
    if comp == "yy":
        return yy
    if comp == "zz":
        return zz
    if comp == "inplane":
        return 0.5 * (xx + yy)
    if comp == "iso":
        return (xx + yy + zz) / 3.0
    raise ValueError(f"Unknown kappa component: {comp!r}. Choose from: xx, yy, zz, inplane, iso.")

def _load_spectral_from_hdf5(path: str, T: float, kappa_comp: str = "inplane"):
    import h5py
    with h5py.File(path, "r") as f:
        temps = np.array(f["temperature"][:], float)
        it = int(np.argmin(np.abs(temps - float(T))))
        freq = np.array(f["frequency"][:], float)
        if freq.ndim == 2:
            nq, nb = freq.shape
        else:
            nq, nb = 1, freq.shape[0]
        def _as2d_like(a):
            a = np.asarray(a)
            if a.shape==(nq,nb): return a
            if a.shape==(nb,):   return np.tile(a[None,:], (nq,1))
            if a.shape==(nq,):   return np.tile(a[:,None], (1,nb))
            if a.shape==(nb,nq): return a.T
            if a.size==nq*nb:    return a.reshape(nq,nb)
            raise ValueError(f"cannot align {a.shape} to {(nq,nb)}")
        freq_2d = _as2d_like(freq)
        omega_max_THz = float(np.nanmax(freq_2d[np.isfinite(freq_2d)])) if np.isfinite(freq_2d).any() else 0.0

        if "weight" in f:
            wq_raw = np.array(f["weight"][:], float)
        elif "weights" in f:
            wq_raw = np.array(f["weights"][:], float)
        else:
            wq_raw = np.ones(nq, float)
        weight_sum = float(np.nansum(wq_raw))

        cp_all = np.array(f["heat_capacity"][:], float)
        cp_T   = cp_all[it] if cp_all.ndim==3 else _as2d_like(cp_all)
        gamma_all = np.array(f["gamma"][:], float)
        gamma_T   = gamma_all[it] if gamma_all.ndim==3 else _as2d_like(gamma_all)

        gv_all = np.array(f["group_velocity"][:], float)
        gv_T = gv_all[it] if gv_all.ndim==4 else gv_all
        gv_norm = np.linalg.norm(gv_T, axis=-1)
        gv_norm[~np.isfinite(gv_norm)] = np.nan

        kuc = float(f["kappa_unit_conversion"][()]) if "kappa_unit_conversion" in f else None

        gv_by_gv_comp = None
        if "gv_by_gv" in f:
            gvg = np.array(f["gv_by_gv"][:], float)
            if gvg.ndim == 5 and gvg.shape[1:3] == (3,3):
                gvg_t = gvg[it]
                gv_by_gv_comp = _kappa_comp_from_diag(gvg_t[0,0], gvg_t[1,1], gvg_t[2,2], kappa_comp)
            elif gvg.ndim == 4 and gvg.shape[0:2] == (3,3):
                gv_by_gv_comp = _kappa_comp_from_diag(gvg[0,0], gvg[1,1], gvg[2,2], kappa_comp)

        mode_kappa_comp = None
        if "mode_kappa" in f:
            mk = np.array(f["mode_kappa"][:], float)
            mk_T = mk[it] if mk.ndim==4 else mk
            if mk_T.ndim == 3 and mk_T.shape[-1] == 6:
                mode_kappa_comp = _kappa_comp_from_diag(mk_T[...,0], mk_T[...,1], mk_T[...,2], kappa_comp)

        return {
            "freq_THz": freq_2d,
            "gamma_THz": gamma_T,
            "cp_eV_perK": cp_T,
            "gv_norm_THzA": gv_norm,
            "wq": wq_raw / weight_sum,
            "weight_sum": weight_sum,
            "omega_max_THz": omega_max_THz,
            "kappa_unit_conversion": kuc,
            "gv_by_gv_comp": gv_by_gv_comp,
            "mode_kappa_comp_WmK": mode_kappa_comp,
        }

def compute_bulk_kappa_from_hdf5(h5path: str, T: float, kappa_comp: str = "inplane") -> float:
    data = _load_spectral_from_hdf5(h5path, T, kappa_comp)
    mk = data.get("mode_kappa_comp_WmK", None)
    if mk is not None:
        weight_sum = float(data["weight_sum"])
        return float(np.nansum(mk) / weight_sum)
    gvg = data.get("gv_by_gv_comp", None)
    kuc = data.get("kappa_unit_conversion", None)
    if (gvg is None) or (kuc is None):
        raise RuntimeError("Neither mode_kappa nor (gv_by_gv + kappa_unit_conversion) found in HDF5.")
    cp = data["cp_eV_perK"]; gamma = data["gamma_THz"]
    wq = data["wq"]
    with np.errstate(divide='ignore', invalid='ignore'):
        term_qb = (cp * gvg) / (2.0 * gamma)
    term_q  = np.nansum(term_qb, axis=1)
    return float(kuc * np.nansum((wq/np.nansum(wq)) * term_q))

def compute_kappa_spectral_from_hdf5(domain: Domain, edges: List[Segment],
                                     h5path: str, T: float, nbins: int,
                                     kappa_comp: str,
                                     n_rays_per_bin: int, grain_seed: int,
                                     t_gamma: float, inj_deg: float,
                                     periodic: bool, specular_p: float,
                                     lambda_3d_correct: bool,
                                     verbose: bool=False,
                                     geom: str = "voronoi",
                                     rough_cfg: Optional[RoughnessConfig] = None,
                                     teff_cfg: Optional[TeffAnisoConfig] = None,
                                     pore_edges: Optional[List[Segment]] = None):
    data = _load_spectral_from_hdf5(h5path, T, kappa_comp)
    freq = data["freq_THz"]
    gamma= data["gamma_THz"]
    cp   = data["cp_eV_perK"]
    gvN  = data["gv_norm_THzA"]
    wq   = data["wq"]
    omgM = data["omega_max_THz"]
    kuc  = data["kappa_unit_conversion"]
    mk   = data.get("mode_kappa_comp_WmK", None)
    gvg  = data.get("gv_by_gv_comp", None)
    weight_sum = float(data.get("weight_sum", np.nansum(wq)))
    nq, nb = freq.shape

    f_flat = freq.reshape(-1)
    wmin, wmax = float(np.nanmin(f_flat)), float(np.nanmax(f_flat))
    edges_b = np.linspace(wmin, wmax, nbins+1, endpoint=True)
    centers = 0.5*(edges_b[:-1] + edges_b[1:])

    # Подготовим входы для C++ ядра (всегда)
    if geom == "rectangle":
        edges_xy, edges_kind = _rectangle_edges_arrays_from_domain(domain)
    else:
        edges_xy, edges_kind = _edges_to_arrays_for_cpp(domain, edges, pore_edges)

    # Общая геометрическая хорда (не зависит от частоты)
    inj_min = -abs(inj_deg) * math.pi / 180.0
    inj_max = abs(inj_deg) * math.pi / 180.0

    ch_geom, _, _, _, hits_gb_geom, _, hits_pore_geom = run_cpp_batch(
        domain, edges_xy, edges_kind, n_rays_per_bin,
        inj_min, inj_max, grain_seed, periodic, specular_p,
        omega=None, omega_max=float(omgM), t_gamma=float(t_gamma),
        rough_cfg=rough_cfg, teff_cfg=teff_cfg
    )
    Lambda_chord_geom = float(ch_geom)
    p_abs_pore = hits_pore_geom / float(n_rays_per_bin)  # n_rays_per_bin = rays/bin, в твоём случае 20000
    print(
        f"[debug] p_abs_pore_geom={p_abs_pore:.4f} (hits_pore={hits_pore_geom} / rays={n_rays_per_bin}), hits_gb={hits_gb_geom}")

    k_sum = 0.0
    report = []
    if verbose:
        print(f"[spectral] bins={nbins}, rays/bin={n_rays_per_bin}")
        print("bin  omega(THz)  modes  Lambda_chord(m)  T_eff   k_bin(W/mK)   partial_k(W/mK)")

    for i in range(nbins):
        lo, hi = edges_b[i], edges_b[i+1]
        msk_qb = (freq >= lo) & (freq <= (hi if i==nbins-1 else (hi - 1e-12)))
        cnt = int(np.count_nonzero(msk_qb))
        omega_bin = centers[i]

        if cnt == 0:
            report.append({"bin": i, "omega_THz": float(omega_bin),
                           "Lambda_chord": float("nan"),
                           "T_eff": float("nan"), "k_bin": 0.0, "count": 0})
            if verbose:
                print(f"{i:3d}  {omega_bin:9.3f}  {0:5d}        NaN     NaN     0.0            {k_sum:12.4e}")
            continue

        # хорда — одна на всю геометрию/инжекцию
        Lambda_chord = float(Lambda_chord_geom)

        _, _, _, _, hits_total, trans_total, _ = run_cpp_batch(
            domain, edges_xy, edges_kind, n_rays_per_bin,
            inj_min, inj_max, grain_seed + i, periodic, specular_p,
            omega=float(omega_bin), omega_max=float(omgM), t_gamma=float(t_gamma),
            rough_cfg=rough_cfg,
            teff_cfg=teff_cfg,# NEW
        )
        Teff_gb = (float(trans_total) / float(hits_total)) if hits_total > 0 else 1.0
        Teff = Teff_gb * (1.0 - p_abs_pore)  # NEW: поры “съедают” Teff

        if lambda_3d_correct and np.isfinite(Lambda_chord):
            Lambda_chord *= (4.0 / math.pi)

        if not np.isfinite(Lambda_chord) or Lambda_chord <= 0.0:
            # геометрический сбой/редкий случай без внутренних попаданий — пропускаем вклад этого бина
            report.append({"bin": i, "omega_THz": float(omega_bin),
                           "Lambda_chord": float(Lambda_chord),
                           "T_eff": float(Teff), "k_bin": 0.0, "count": int(cnt)})
            if verbose:
                print(f"{i:3d}  {omega_bin:9.3f}  {cnt:5d}        NaN   {Teff:6.3f}  {0.0:12.4e}  {k_sum:12.4e}")
            continue

        v_SI = gvN * 1.0e2  # m/s
        with np.errstate(divide='ignore', invalid='ignore'):
            dgamma_bdy = np.zeros_like(freq)  # THz
            if (Lambda_chord > 0.0) and np.isfinite(Lambda_chord):
                add = (1.0 - Teff) * v_SI / (2.0 * np.pi * Lambda_chord * 1.0e12)  # THz
                dgamma_bdy = np.where(msk_qb, add, 0.0)
        gamma_eff = gamma + dgamma_bdy

        if mk is not None:
            with np.errstate(divide='ignore', invalid='ignore'):
                red = np.zeros_like(gamma_eff)
                mpos = np.isfinite(gamma_eff) & (gamma_eff > 0) & np.isfinite(gamma) & (gamma > 0)
                red[mpos] = gamma[mpos] / gamma_eff[mpos]
            mk_eff = np.where(msk_qb, mk * red, 0.0)
            k_bin = float(np.nansum(mk_eff) / weight_sum)
        else:
            if (gvg is None) or (kuc is None):
                k_bin = 0.0
            else:
                with np.errstate(divide='ignore', invalid='ignore'):
                    term_qb = np.where(msk_qb, (cp * gvg) / (2.0 * gamma_eff), 0.0)
                term_q  = np.nansum(term_qb, axis=1)
                k_bin = float(kuc * np.nansum((wq/np.nansum(wq)) * term_q))

        k_sum += k_bin
        report.append({"bin": i, "omega_THz": float(omega_bin),
                       "Lambda_chord": float(Lambda_chord), "T_eff": float(Teff),
                       "k_bin": float(k_bin), "count": int(cnt)})
        if verbose:
            print(f"{i:3d}  {omega_bin:9.3f}  {cnt:5d}  {Lambda_chord:12.4e}  {Teff:6.3f}  {k_bin:12.4e}  {k_sum:12.4e}", flush=True)

    return k_sum, report

def plot_single_ray(edges: List[Segment], domain: Domain,
                    ray_cfg: RayConfig, gb: GBScattering, out_path: str,
                    edge_color: str = "#777777"):
    rr, path = trace_single_ray_with_path(edges, domain, ray_cfg, gb, omega=None)
    path = np.asarray(path); W, H = domain.width, domain.height
    fig, ax = plt.subplots(figsize=(7,7))
    for seg in edges:
        (x1,y1),(x2,y2) = seg; ax.plot([x1,x2],[y1,y2], lw=0.8, color=edge_color)
    for (x1,y1),(x2,y2) in [((0,0),(W,0)),((W,0),(W,H)),((W,H),(0,H)),((0,H),(0,0))]:
        ax.plot([x1,x2],[y1,y2], lw=2, color=edge_color)
    if path.size>0:
        ax.plot(path[:,0], path[:,1], '-o', ms=3)
        ax.plot([path[0,0]],[path[0,1]], 's', ms=6)
        ax.plot([path[-1,0]],[path[-1,1]], 'D', ms=6)
    ax.set_aspect('equal'); ax.set_xlim(-0.02,W+0.02); ax.set_ylim(-0.02,H+0.02)
    ax.set_title(f'Grains + one ray (outcome: {rr.outcome})')
    ax.set_xlabel('x'); ax.set_ylabel('y'); plt.tight_layout(); fig.savefig(out_path, dpi=160)

def trace_single_ray_with_path(edges: List[Segment], domain: Domain,
                               ray_cfg: RayConfig, gb: GBScattering,
                               omega: Optional[float]=None):
    rng = np.random.default_rng(ray_cfg.rng_seed)
    W, H = domain.width, domain.height
    borders: List[Segment] = [((0,0),(W,0)),((W,0),(W,H)),((W,H),(0,H)),((0,H),(0,0))]
    all_segments = edges + borders
    normals = [ _edge_normal(np.array(s[0]), np.array(s[1])) for s in all_segments ]

    p = np.array([0.0, ray_cfg.start_y], float)
    theta = math.radians(ray_cfg.theta_deg)
    d = _unit(np.array([math.cos(theta), math.sin(theta)], float))

    length = 0.0; x0 = p[0]; free_paths: List[float] = []; path=[p.copy()]
    outcome = 'max_bounces'
    for _ in range(ray_cfg.max_bounces):
        best = None
        for i, seg in enumerate(all_segments):
            a = np.array(seg[0], float); b = np.array(seg[1], float)
            u, v = _ray_seg_intersection(p, d, a, b)
            if u is None: continue
            if best is None or u < best[0]: best = (u, i)
        if best is None:
            outcome = 'no_intersection'; break

        u, idx = best
        step = float(u); length += step; free_paths.append(step)
        p_next = p + step*d; path.append(p_next.copy())

        a, b = np.array(all_segments[idx][0]), np.array(all_segments[idx][1])
        if abs(a[0]-b[0])<1e-12 and abs(a[0]-W)<1e-12: outcome = 'transmitted'; break
        if abs(a[0]-b[0])<1e-12 and abs(a[0]-0.0)<1e-12: outcome = 'reflected';   break
        if abs(a[1]-b[1])<1e-12 and (abs(a[1]-0.0)<1e-12 or abs(a[1]-H)<1e-12):
            n = normals[idx]; d = _diffuse_halfspace(rng, n if np.dot(d,n)<0 else -n); p = p_next + 1e-9*d; continue

        n = normals[idx]; n_use = n if np.dot(d,n)<0 else -n
        if rng.random() < 0.5: d = _diffuse_halfspace(rng, -n_use)
        else: d = _diffuse_halfspace(rng, n_use)
        p = p_next + 1e-9*d

    rr = RayResult(outcome, length, p_next[0]-x0 if len(path)>0 else 0.0, len(free_paths), free_paths)
    return rr, np.array(path)

def build_edges_arrays(domain, internal_segments):
    """
    domain: dict/tuple с рамкой {xmin,xmax,ymin,ymax} или (xmin,xmax,ymin,ymax)
    internal_segments: iterable of (x1,y1,x2,y2) для всех межзеренных границ
    """
    if isinstance(domain, dict):
        xmin, xmax = domain["xmin"], domain["xmax"]
        ymin, ymax = domain["ymin"], domain["ymax"]
    else:
        xmin, xmax, ymin, ymax = domain

    # 4 стенки (порядок важен только для правильного kind)
    walls = [
        (xmin, ymin, xmax, ymin, EDGE_BOTTOM),
        (xmax, ymin, xmax, ymax, EDGE_RIGHT),
        (xmax, ymax, xmin, ymax, EDGE_TOP),
        (xmin, ymax, xmin, ymin, EDGE_LEFT),
    ]

    segs = []
    kinds = []

    # внутренние (поддерживаем 4-тупл или 5-тупл: (x1,y1,x2,y2,kind))
    for seg in internal_segments:
        if len(seg) == 4:
            x1, y1, x2, y2 = seg
            kind = EDGE_INTERNAL
        else:
            x1, y1, x2, y2, kind = seg

        segs.append([x1, y1]);
        segs.append([x2, y2])
        kinds.append(int(kind))
    # стенки
    for (x1, y1, x2, y2, kind) in walls:
        segs.append([x1, y1]); segs.append([x2, y2])
        kinds.append(kind)

    edges_xy  = np.asarray(segs,  dtype=np.float64).reshape(-1, 2)
    edges_kind = np.asarray(kinds, dtype=np.int32)
    return edges_xy, edges_kind

def _edges_to_arrays_for_cpp(domain: Domain,
                            grain_edges: List[Segment],
                            pore_edges: Optional[List[Segment]] = None):
    xmin, xmax, ymin, ymax = 0.0, domain.width, 0.0, domain.height

    internal_segments = []
    for ((x1, y1), (x2, y2)) in grain_edges:
        internal_segments.append((x1, y1, x2, y2, EDGE_INTERNAL))

    if pore_edges:
        for ((x1, y1), (x2, y2)) in pore_edges:
            internal_segments.append((x1, y1, x2, y2, EDGE_PORE))

    return build_edges_arrays((xmin, xmax, ymin, ymax), internal_segments)


def main():
    p = argparse.ArgumentParser(description="2D phonon ray tracing with chord-MFP + Teff")
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--height", type=float, default=1.0)
    p.add_argument("--scale-nm", type=float, default=None)

    p.add_argument("--grain-count", type=int, default=None)
    p.add_argument("--grain-diam-nm", type=float, default=None)
    p.add_argument("--shape-factor", type=float, default=None,
                   help="Коэффициент удлинения зёрен AR (1.0 = почти круги, >1 = вытянуты).")
    p.add_argument("--grain-seed", type=int, default=42)

    p.add_argument("--ray-seed", type=int, default=7)
    p.add_argument("--start-y", type=float, default=0.5)
    p.add_argument("--theta", type=float, default=20.0)
    p.add_argument("--single-ray", action="store_true")
    p.add_argument("--plot-single-ray", action="store_true")
    p.add_argument("--out", type=str, default="single_ray.png")
    p.add_argument("--edge-color", type=str, default="#777777")

    p.add_argument("--spectral-hdf5", type=str, default=None)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--kappa-comp", choices=["inplane","iso","xx","yy","zz"], default="inplane",
                   help="Какая компонента κ использовать из HDF5: inplane=(xx+yy)/2, iso=(xx+yy+zz)/3, или xx/yy/zz.")
    p.add_argument("--freq-bins", type=int, default=40)
    p.add_argument("--n-rays-spectral", type=int, default=5000)
    p.add_argument("--t-gamma", type=float, default=1.0)
    p.add_argument("--dump-spectral", type=str, default=None)

    p.add_argument("--bulk-only", action="store_true")
    p.add_argument("--verbose", action="store_true")

    p.add_argument("--geom", choices=["voronoi", "grid", "rectangle"], default="voronoi",
                   help="Microstructure geometry: 'voronoi' or 'grid' (square tessellation).")
    p.add_argument("--grid-jitter-nm", type=float, default=0.0,
                   help="Random jitter (nm) for grid line positions.")

    p.add_argument("--periodic", action="store_true",
                   help="Periodic boundary in x and y (no domain exit).")
    p.add_argument("--inj-deg", type=float, default=60.0,
                   help="Half-angle of injection cone in degrees (2D). Use 180 for isotropic.")
    p.add_argument("--specular-p", type=float, default=0.0,
                   help="Specular fraction at reflection (0..1).")
    p.add_argument("--lambda-3d-correct", action="store_true",
                   help="Multiply Λ_chord by 4/π as a 3D correction.")
    p.add_argument("--wire-validation", action="store_true",
                   help="Построить 2D график Λ_bdy / D_wire vs L / D_wire (nanowire validation).")
    p.add_argument("--wire-rays", type=int, default=20000,
                   help="Число лучей на одну точку L/D для --wire-validation.")
    p.add_argument("--bulk-validation", action="store_true",
                   help="Построить 2D-графики Λ_bdy/D_ave для поликристалла: (a) vs N, (b) vs t.")
    p.add_argument("--bulk-rays", type=int, default=20000,
                   help="Число лучей на одну точку (N,t) для --bulk-validation.")
    p.add_argument("--bulk-N-fixed", type=int, default=1000,
                   help="Значение N для графика Λ_bdy/D_ave(t) в режиме --bulk-validation.")
    p.add_argument("--voronoi-dist-validation", action="store_true",
                   help="Построить гистограммы размера зерна для uniform/optimized seeds.")
    p.add_argument("--voro-grid", type=int, default=200,
                   help="Размер сетки для оценки Voronoi площадей в --voronoi-dist-validation.")
    p.add_argument("--seed-mode", type=str, default="uniform",
                   choices=["uniform", "optimized"],
                   help="Режим генерации сидов для реальных расчётов Voronoi.")
    p.add_argument("--density", type=float, default=None,
                   help="Плотность графитовой фольги, г/см^3 (0.7–1.75).")
    # NEW: угол поворота структуры
    p.add_argument("--geom-rotate-deg", type=float, default=0.0,
                   help="Повернуть уже растянутую структуру на этот угол (deg) вокруг центра.")

    # NEW: визуализация геометрии
    p.add_argument("--plot-geom", action="store_true",
                   help="Только нарисовать геометрию зёрен и выйти.")
    p.add_argument("--geom-out", type=str, default="geom.png",
                   help="PNG для --plot-geom.")
    # NEW: показывать ли шероховатость на геометрии
    p.add_argument(
        "--geom-show-roughness",
        action="store_true",
        help="При --plot-geom раскрасить границы по p_spec (если roughness включён).",
    )
    # --- пористость ---
    p.add_argument("--porosity", type=float, default=None,
                   help="Целевая пористость по площади (0..1) для Voronoi.")
    p.add_argument("--pore-fraction", type=float, default=None,
                   help="Доля зерен (сидов), которые становятся порами (0..1).")
    # --- NEW: шероховатость / анизотропная спекулярность ---
    p.add_argument("--rough-enabled", action="store_true",
                   help="Включить анизотропную шероховатость границ.")
    p.add_argument("--rough-stretch-axis", type=str, default="y",
                   choices=["x", "y"],
                   help="Ось растяжения/текстуры для roughness (x или y).")
    p.add_argument("--rough-theta-deg", type=float, default=20.0,
                   help="Допуск по углу (deg): какие границы считать 'вдоль' оси.")
    p.add_argument("--rough-p-smooth", type=float, default=0.9,
                   help="Спекулярность границ, идущих вдоль оси растяжения.")
    p.add_argument("--rough-p-rough", type=float, default=0.1,
                   help="Спекулярность поперечных, более шероховатых границ.")

    # параметры размера и непересечения пор
    p.add_argument("--pore-radius-mean-nm", type=float, default=None,
                   help="Средний радиус пор (nm). Если не задан, берём из общей пористости.")
    p.add_argument("--pore-radius-sigma-rel", type=float, default=0.30,
                   help="Относительный разброс радиуса (std/mean, по умолчанию 0.3).")
    p.add_argument("--pore-min-gap-factor", type=float, default=0.10,
                   help="Минимальный зазор между порами как доля min(R_i,R_j).")
    p.add_argument("--pore-nsides", type=int, default=32,
                   help="Число сторон у многоугольника, аппроксимирующего пору.")

    # --- анизотропия T_eff (передача через границы) ---
    p.add_argument(
        "--teff-aniso-enabled",
        action="store_true",
        help="Включить угловую анизотропию эффективной прозрачности T_eff."
    )
    p.add_argument(
        "--teff-axis",
        type=str,
        default=None,
        choices=["x", "y"],
        help="Ось текстуры для T_eff (по умолчанию такая же, как --rough-stretch-axis)."
    )
    p.add_argument(
        "--teff-theta-deg",
        type=float,
        default=None,
        help="Полуугол окна (deg) для 'параллельных' границ (по умолчанию как --rough-theta-deg)."
    )
    p.add_argument(
        "--teff-k-parallel",
        type=float,
        default=1.0,
        help="Множитель для (1 - T_eff) на границах вдоль оси (k<1 делает их более прозрачными)."
    )
    p.add_argument(
        "--teff-k-perp",
        type=float,
        default=1.0,
        help="Множитель для (1 - T_eff) на поперечных границах."
    )
    p.add_argument("--geom-highlight-pores", action="store_true",
                   help="При --plot-geom дополнительно подсветить поровые рёбра.")

    args = p.parse_args()

    rough_cfg = RoughnessConfig(
        enabled=args.rough_enabled,
        stretch_axis=args.rough_stretch_axis,
        sigma_nm=1.0,  # пока не используем в ядре
        corr_length_nm=10.0,  # пока не используем
        p_smooth=float(args.rough_p_smooth),
        p_rough=float(args.rough_p_rough),
        theta_tol_deg=float(args.rough_theta_deg),
    )

    # --- конфиг для анизотропного T_eff ---
    teff_axis = args.teff_axis or args.rough_stretch_axis  # по умолчанию та же ось, что и roughness
    teff_theta = args.teff_theta_deg if args.teff_theta_deg is not None else args.rough_theta_deg

    teff_cfg = TeffAnisoConfig(
        enabled=args.teff_aniso_enabled,
        axis=teff_axis,
        theta_deg=float(teff_theta),
        k_parallel=float(args.teff_k_parallel),
        k_perp=float(args.teff_k_perp),
    )

    # NEW: теперь shape_factor = AR, а не π/4
    if args.shape_factor is None:
        args.shape_factor = 1.0  # изотропные зерна по умолчанию

    Wm = args.width;
    Hm = args.height
    if args.scale_nm is not None:
        s = float(args.scale_nm) * 1e-9
        Wm *= s;
        Hm *= s
    domain = Domain(Wm, Hm)

    area = Wm * Hm
    SHAPE_AREA = math.pi / 4.0  # площадь круга через экв. диаметр D

    if (args.grain_diam_nm is not None) and (args.grain_diam_nm > 0):
        dg_m = float(args.grain_diam_nm) * 1e-9
        est = area / (SHAPE_AREA * dg_m * dg_m)
        grain_count = max(1, int(round(est)))
        A_cell = area / grain_count
        d_eff = math.sqrt(A_cell / SHAPE_AREA)
        mode = "by_diam";
        target = f"{args.grain_diam_nm:.1f} nm"
    else:
        grain_count = int(args.grain_count) if args.grain_count is not None else 80
        A_cell = area / max(1, grain_count)
        d_eff = math.sqrt(A_cell / SHAPE_AREA)
        mode = "by_count";
        target = "—"

    if args.verbose:
        print(f"[domain] W={Wm*1e9:.1f} nm, H={Hm*1e9:.1f} nm")
        print(f"[grains] mode={mode}; seeds={grain_count}; target d={target}; achieved d≈{d_eff*1e9:.1f} nm")

    # --- специальный режим: валидация nanowire (прямоугольник) ---
    if args.wire_validation:
        run_wire_validation_cli(args)
        return

    # Специальный режим: валидация поликристалла (bulk)
    if args.bulk_validation:
        run_bulk_validation_cli(args)
        return

    if args.voronoi_dist_validation:
        run_voronoi_dist_validation_cli(args)
        return

    # <-- новый блок: плотность -> размер зерна
    if (args.density is not None) and (args.grain_diam_nm is None):
        rho = float(args.density)
        rho_min, rho_max = 0.7, 1.75
        rho_cl = min(max(rho, rho_min), rho_max)
        d_min, d_max = 20.0, 50.0  # нм, грубый диапазон 20–50 нм
        frac = (rho_cl - rho_min) / (rho_max - rho_min)
        args.grain_diam_nm = d_min + frac * (d_max - d_min)

    if args.geom == "grid":
        if args.grain_diam_nm is None:
            raise SystemExit("For --geom grid you must pass --grain-diam-nm <value in nm>.")
        edges = build_geometry_grid(domain,
                                    target_d_nm=float(args.grain_diam_nm),
                                    jitter_nm=float(args.grid_jitter_nm),
                                    rng_seed=int(args.grain_seed))
        if args.verbose:
            print("[geom] using GRID (square tessellation)")


    elif args.geom == "voronoi":
        # Конфиг шероховатости уже собран выше в rough_cfg
        # Конфиг пористости из CLI
        por_cfg = PorosityConfig(
            enabled=(args.porosity is not None and args.porosity > 0.0),
            target_phi=float(args.porosity if args.porosity is not None else 0.0),
            seed_fraction=float(args.pore_fraction if args.pore_fraction is not None else 0.05),
            pore_material_id=2,
            variable_radii=True,
            radius_mean_nm=args.pore_radius_mean_nm,
            radius_sigma_rel = float(args.pore_radius_sigma_rel),
            min_gap_factor = float(args.pore_min_gap_factor),

        )

        sim_cfg = SimConfig(
            domain=domain,
            n_grain_seeds=grain_count,
            rng_seed=args.grain_seed,
            seed_mode=args.seed_mode,
            aspect_ratio=float(args.shape_factor),
            rotate_deg=float(args.geom_rotate_deg),
            porosity=por_cfg,
            roughness=rough_cfg,
        )

        # --- 1. Генерим seeds Вороного
        rng_seeds = np.random.default_rng(sim_cfg.rng_seed)
        grain_seeds = _generate_voronoi_seeds(
            sim_cfg.domain,
            sim_cfg.n_grain_seeds,
            rng_seeds,
            seed_mode=sim_cfg.seed_mode,
        )

        # запомним для отрисовки
        sim_cfg.grain_seeds_for_plot = grain_seeds

        # --- 2. Строим границы Вороного с анизотропной метрикой
        # (это почти твой build_geometry, только используем уже готовые grain_seeds)
        W, H = sim_cfg.domain.width, sim_cfg.domain.height
        ar = max(float(sim_cfg.aspect_ratio), 1.0)
        S = np.array([[1.0 / ar, 0.0], [0.0, ar]], dtype=float)
        M = S
        Minv = np.linalg.inv(M)
        cx, cy = 0.5 * W, 0.5 * H
        center = np.array([cx, cy], float)
        pts0 = grain_seeds - center
        pts_m = (M @ pts0.T).T + center
        vor = Voronoi(pts_m)
        edges: List[Segment] = []

        for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
            if v1 >= 0 and v2 >= 0:
                A_m = vor.vertices[v1]
                B_m = vor.vertices[v2]
                A0 = A_m - center
                B0 = B_m - center
                A = (Minv @ A0) + center
                B = (Minv @ B0) + center
                seg = _cohen_sutherland_clip(
                    (float(A[0]), float(A[1])),
                    (float(B[0]), float(B[1])),
                    0.0, W, 0.0, H
                )

                if seg:
                    edges.append(seg)

            else:
                v_m = vor.vertices[v2] if v1 == -1 else vor.vertices[v1]
                q1 = vor.points[p1]
                q2 = vor.points[p2]
                d_m = q2 - q1
                d_m = np.array([d_m[1], -d_m[0]], float)
                d_m = _unit(d_m)

                if np.dot(v_m - center, d_m) < 0.0:
                    d_m = -d_m

                far = 10 * max(W, H)
                A_m = v_m - far * d_m
                B_m = v_m + far * d_m
                A0 = A_m - center
                B0 = B_m - center
                A = (Minv @ A0) + center
                B = (Minv @ B0) + center
                seg = _cohen_sutherland_clip(
                    (float(A[0]), float(A[1])),
                    (float(B[0]), float(B[1])),
                    0.0, W, 0.0, H
                )

                if seg:
                    edges.append(seg)

        # --- 3. Поворот всей структуры (без дополнительного растяжения)

        if abs(sim_cfg.rotate_deg) > 1e-6:
            edges, domain = _transform_edges_aniso_rotate(
                edges,
                domain,
                aspect_ratio=1.0,  # ВАЖНО: второй раз не тянем
                rotate_deg=sim_cfg.rotate_deg,
            )

        # --- 4. Добавляем непересекающиеся поры как дополнительные рёбра

        pore_edges = None
        sim_cfg.pores_for_plot = None
        sim_cfg.pore_edges_for_plot = None  # добавим поле для визуализации

        if sim_cfg.porosity.enabled:
            rng_pores = np.random.default_rng(sim_cfg.rng_seed + 10000)
            pore_edges, pores = build_pores_non_overlapping(
                domain=domain,
                rng=rng_pores,
                porosity=sim_cfg.porosity,
                grain_seeds=grain_seeds,
                n_sides=int(args.pore_nsides),
            )

            sim_cfg.pores_for_plot = pores
            sim_cfg.pore_edges_for_plot = pore_edges

            if args.verbose:
                print(f"[porosity] phi={sim_cfg.porosity.target_phi:.3f}, "
                      f"pores={len(pores)}, segments={len(pore_edges)}")

        if args.verbose:
            print(f"[geom] using VORONOI (seed_mode={args.seed_mode}, "
                  f"AR={sim_cfg.aspect_ratio:.2f}, rot={sim_cfg.rotate_deg:.1f}°)")

    '''if args.verbose:
        exy_dbg, ek_dbg = _edges_to_arrays_for_cpp(domain, edges)
        import numpy as _np
        vals, cnts = _np.unique(ek_dbg, return_counts=True)
        print("[dbg] edges_kind histogram:", dict(zip(vals.tolist(), cnts.tolist())))'''

    if args.plot_geom:
        # Для Voronoi можем передать sim_cfg (нужен для пористости и roughness),
        # для других геометрий roughness/pore пока не используется.
        sim_for_plot = sim_cfg if (args.geom == "voronoi") else None

        plot_geometry_only(
            edges,
            domain,
            out_path=args.geom_out,
            edge_color=args.edge_color,
            sim_cfg=sim_for_plot,
            show_roughness=args.geom_show_roughness,
            pore_edges=(sim_cfg.pore_edges_for_plot if sim_cfg else None),
            highlight_pores=bool(args.geom_highlight_pores)
        )
        if args.verbose:
            print(f"[geom] saved geometry plot to {args.geom_out}")
        return

    if args.single_ray or args.plot_single_ray:
        gb = GBScattering(transmissivity=lambda th,om: 1.0, diffuse_on_reflection=True, diffuse_on_transmission=True)
        rr = trace_single_ray(edges, domain, RayConfig(start_y=args.start_y, theta_deg=args.theta, max_bounces=1000, rng_seed=args.ray_seed), gb, omega=None)
        print(json.dumps(asdict(rr), indent=2))
    if args.plot_single_ray:
        gb = GBScattering(transmissivity=lambda th,om: 1.0, diffuse_on_reflection=True, diffuse_on_transmission=True)
        plot_single_ray(edges, domain, RayConfig(start_y=args.start_y, theta_deg=args.theta, max_bounces=1000, rng_seed=args.ray_seed), gb, args.out, edge_color=args.edge_color)
        print(f"Saved: {args.out}")

    if args.bulk_only:
        if not args.spectral_hdf5:
            raise SystemExit("--bulk-only requires --spectral-hdf5 <kappa-m*.hdf5>")
        kb = compute_bulk_kappa_from_hdf5(args.spectral_hdf5, args.temperature, args.kappa_comp)
        print(json.dumps({"kappa_bulk_W_mK": kb}, indent=2))
        return

    if args.spectral_hdf5:
        k_tot, report = compute_kappa_spectral_from_hdf5(
            domain=domain,
            edges=edges,
            h5path=args.spectral_hdf5,
            T=args.temperature,
            nbins=args.freq_bins,
            kappa_comp=args.kappa_comp,
            n_rays_per_bin=args.n_rays_spectral,
            grain_seed=args.grain_seed,
            t_gamma=args.t_gamma,
            inj_deg=args.inj_deg,
            periodic=args.periodic,
            specular_p=args.specular_p,
            lambda_3d_correct=args.lambda_3d_correct,
            verbose=args.verbose,
            geom=args.geom,
            rough_cfg=rough_cfg,
            teff_cfg=teff_cfg,
            pore_edges=sim_cfg.pore_edges_for_plot
        )

        print(json.dumps({"kappa_total_W_mK": k_tot}, indent=2))
        if args.dump_spectral and len(report)>0:
            with open(args.dump_spectral, "w", newline="", encoding="utf-8") as g:
                w = csv.DictWriter(g, fieldnames=report[0].keys()); w.writeheader(); w.writerows(report)
            print(f"Saved spectral report: {args.dump_spectral}")


if __name__ == "__main__":
    main()
