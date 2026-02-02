#pragma once
#include <cstddef>
#include <cstdint>

struct RTParams {
    double W, H;
    double inj_min_rad, inj_max_rad;
    double start_y_min, start_y_max;
    int    max_bounces;
    int    periodic;
    double specular_p;
    double omega, omega_max;
    double t_gamma;
    std::uint64_t seed_base;

    // NEW:
    int chord_first_hit;   // 1 = геометрическая хорда до стенки; 0 = между внутренними
    int teff_analytic;     // 1 = использовать аналитический T_eff; 0 = MC через Bernoulli

     // --- NEW: anisotropic roughness / specularity ---
    int    rough_enabled;     // 0 – выкл, 1 – включить анизотропную шероховатость
    double rough_axis_x;      // направление оси растяжения (не обязательно норм.)
    double rough_axis_y;
    double rough_p_smooth;    // p_spec для границ вдоль оси (гладкие)
    double rough_p_rough;     // p_spec для поперечных границ (шероховатые)
    double rough_theta_deg;   // допуск по углу (в градусах) для перехода rough→smooth

    // --- NEW: anisotropic T_eff ---
    int    teff_aniso_enabled;
    double teff_axis_x, teff_axis_y;
    double teff_theta_deg;      // degrees
    double teff_k_parallel;     // multiplier for (1 - Teff) on parallel GBs
    double teff_k_perp;         // multiplier on perpendicular GBs
};


struct RTStats {
    double       sum_chord;
    std::int64_t count_chord;
    double       sum_xadv;
    std::int64_t transmitted;
    std::int64_t reflected;
    std::int64_t hits_internal;
    std::int64_t trans_internal;
    std::int64_t hits_pore;       // NEW
};

// тип ребра: 0 = внутренняя граница зерна; 1..4 = стенки домена
enum EdgeKind : int32_t  {
    EDGE_INTERNAL = 0,
    EDGE_LEFT     = 1,
    EDGE_RIGHT    = 2,
    EDGE_BOTTOM   = 3,
    EDGE_TOP      = 4,
    EDGE_PORE     = 5   // NEW: граница поры (void)
};

struct Edge {
    double x1, y1;
    double x2, y2;
    int    kind;   // EdgeKind
};

// Основное ядро трассировки
void trace_many_rays_batch(
    const RTParams& p,
    const Edge* edges,
    std::size_t n_edges,
    std::size_t n_rays,
    RTStats& out_stats
);
