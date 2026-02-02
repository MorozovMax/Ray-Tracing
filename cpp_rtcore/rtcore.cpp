#include "rtcore.hpp"
#include <cmath>
#include <cstdint>
#include <algorithm>

#ifdef _OPENMP
  #include <omp.h>
#endif

#ifndef M_PI
  #define M_PI 3.14159265358979323846
#endif

// -------------------- helpers --------------------
static inline double dot(double ax, double ay, double bx, double by) {
    return ax*bx + ay*by;
}
static inline double len(double x, double y) {
    return std::sqrt(x*x + y*y);
}
static inline void norm2(double& x, double& y) {
    const double L = len(x,y);
    if (L > 0.0) { x/=L; y/=L; }
}

// xorshift64* RNG
struct RNG {
    std::uint64_t state;
    explicit RNG(std::uint64_t seed) : state(seed ? seed : 1ull) {}
    inline std::uint64_t next() {
        std::uint64_t x = state;
        x ^= x >> 12;
        x ^= x >> 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ull;
    }
    inline double uniform() {
        // [0,1)
        return (next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Диффузный полупространственный выброс вокруг оси (ax,ay)
static inline void diffuse_halfspace(RNG& rng, double ax, double ay, double& vx, double& vy) {
    norm2(ax, ay);
    const double phi0 = std::atan2(ay, ax);
    const double delta = (rng.uniform() - 0.5) * M_PI; // [-pi/2, +pi/2]
    const double phi = phi0 + delta;
    vx = std::cos(phi);
    vy = std::sin(phi);
}

// Пересечение луча (x,y)+(vx,vy)*t с отрезком edge; возвращает t (вдоль луча) и s (вдоль ребра)
static inline bool ray_segment_hit(
    double x, double y, double vx, double vy,
    const struct Edge& e, double& out_t, double& out_s
) {
    const double ex = e.x2 - e.x1;
    const double ey = e.y2 - e.y1;

    const double denom = (vx * ey - vy * ex);
    if (std::fabs(denom) < 1e-14) return false;

    const double dx = e.x1 - x;
    const double dy = e.y1 - y;

    const double t = (dx * ey - dy * ex) / denom;
    if (t <= 1e-12) return false;

    const double s = (dx * vy - dy * vx) / denom; // параметр вдоль ребра
    if (s < -1e-12 || s > 1.0 + 1e-12) return false;

    out_t = t; out_s = s;
    return true;
}

// -------------------- main kernel --------------------
void trace_many_rays_batch(
    const RTParams& p,
    const Edge* edges,
    std::size_t n_edges,
    std::size_t n_rays,
    RTStats& out_stats
) {
    const double W = p.W;
    const double H = p.H;

    double       sum_chord_global      = 0.0;
    std::int64_t count_chord_global    = 0;
    double       sum_xadv_global       = 0.0;
    std::int64_t transmitted_global    = 0;
    std::int64_t reflected_global      = 0;
    std::int64_t hits_internal_global  = 0;
    std::int64_t trans_internal_global = 0;
    std::int64_t hits_pore_global      = 0;

    #pragma omp parallel reduction(+:sum_chord_global, count_chord_global, \
                                      sum_xadv_global, transmitted_global, \
                                      reflected_global, hits_internal_global, \
                                      trans_internal_global, hits_pore_global)
    {
        #ifdef _OPENMP
        const int tid = omp_get_thread_num();
        #else
        const int tid = 0;
        #endif

        // один RNG на поток
        RNG rng(p.seed_base + 0x9E3779B97F4A7C15ull * (std::uint64_t)(tid + 1));

        // динамический scheduling помогает, когда часть лучей
        // сильно дольше из-за множества попаданий/пор
        #pragma omp for schedule(dynamic,64)
        for (std::int64_t ir = 0; ir < (std::int64_t)n_rays; ++ir) {

            double x = 0.0;
            double y = p.start_y_min + (p.start_y_max - p.start_y_min) * rng.uniform();

            // --- выбор направления ---
            double phi;
            if (p.omega < 0.0 && p.chord_first_hit != 0) {
                // геометрическая хорда: всегда внутрь (x>0)
                phi = (-M_PI/2.0) + (M_PI) * rng.uniform(); // [-pi/2, +pi/2]
            } else {
                // произвольный инжекционный конус
                const double minr = p.inj_min_rad;
                const double maxr = p.inj_max_rad;
                phi = minr + (maxr - minr) * rng.uniform();
            }

            double vx = std::cos(phi);
            double vy = std::sin(phi);

            if (p.omega < 0.0 && p.chord_first_hit != 0 && vx <= 1e-15) {
                vx = std::fabs(vx);
                const double nrm = std::sqrt(vx*vx + vy*vy);
                if (nrm > 0.0) { vx /= nrm; vy /= nrm; }
            }

            double last_x = x;
            double last_y = y;

            double dist_since_internal = 0.0;
            bool alive = true;

            for (int b = 0; b < p.max_bounces && alive; ++b) {
                double best_t  = 1e30;
                int    best_ix = -1;

                // поиск ближайшего пересечения
                for (std::size_t ie = 0; ie < n_edges; ++ie) {
                    // GEOM first-hit: игнорируем только внутренние границы (поры НЕ игнорируем)
                    if (p.omega < 0.0 && p.chord_first_hit != 0) {
                        if (edges[ie].kind == EDGE_INTERNAL)
                            continue;
                    }


                    double t, s;
                    if (!ray_segment_hit(x, y, vx, vy, edges[ie], t, s)) continue;
                    if (t < best_t) { best_t = t; best_ix = (int)ie; }
                }

                if (best_ix < 0 || best_t > 1e20) {
                    // вышли из домена / численная деградация
                    alive = false;
                    break;
                }

                const double nxp = x + vx * best_t;
                const double nyp = y + vy * best_t;

                const double dl = len(nxp - x, nyp - y);
                dist_since_internal += dl;

                sum_xadv_global += (nxp - last_x);
                last_x = nxp;
                last_y = nyp;

                const Edge& hit = edges[best_ix];

                // -------- GEOMETRY ONLY (omega < 0) --------
                if (p.omega < 0.0) {
                    if (p.chord_first_hit != 0) {
                        // хорда до первой стенки
                        sum_chord_global   += dist_since_internal;
                        count_chord_global += 1;

                         // если это стенка образца — можно вести transmitted/reflected как раньше
                        if (hit.kind != EDGE_PORE) {
                            if (hit.kind == EDGE_RIGHT) ++transmitted_global;
                            else                         ++reflected_global;
                        }
                        alive = false;
                        break;
                    } else {
                        // между внутренними границами
                        if (hit.kind == EDGE_INTERNAL) {
                            ++hits_internal_global;
                            sum_chord_global   += dist_since_internal;
                            count_chord_global += 1;
                            dist_since_internal = 0.0;

                            double ex = hit.x2 - hit.x1;
                            double ey = hit.y2 - hit.y1;
                            double nx = -ey;
                            double ny =  ex;
                            norm2(nx, ny);
                            const double sgn = (dot(vx, vy, nx, ny) < 0.0 ? -1.0 : 1.0);
                            diffuse_halfspace(rng, sgn*nx, sgn*ny, vx, vy);

                            x = nxp + 1e-9 * vx;
                            y = nyp + 1e-9 * vy;
                            continue;

                        } else if (hit.kind == EDGE_PORE) {
                            // ПОРА = окончание хорды + смерть луча
                            ++hits_pore_global;
                            sum_chord_global   += dist_since_internal;
                            count_chord_global += 1;
                            alive = false;
                            break;

                        } else {
                            // стенка — выход
                            if (hit.kind == EDGE_RIGHT) ++transmitted_global;
                            else                         ++reflected_global;
                            alive = false;
                            break;
                        }
                    }
                }
                // ------------- END geometry only -------------

                // -------- PHYSICS (omega >= 0): граница зерна --------
                if (hit.kind == EDGE_INTERNAL) {
                    ++hits_internal_global;

                    // базовая вероятность прохождения через границу (как было)
                    double tprob = 1.0;
                    if (p.omega_max > 0.0) {
                        const double r = std::max(0.0, 1.0 - p.omega / p.omega_max);
                        tprob = std::pow(r, std::max(0.0, p.t_gamma));
                    }

                    // ориентация границы (tangent)
                    double ex = hit.x2 - hit.x1;
                    double ey = hit.y2 - hit.y1;
                    double el = std::sqrt(ex*ex + ey*ey);
                    double tx = 0.0, ty = 0.0;
                    if (el > 0.0) {
                        tx = ex / el;
                        ty = ey / el;
                    }

                    // --- НОВОЕ: анизотропный Teff ---
                    if (p.teff_aniso_enabled) {
                        // ось текстуры
                        double ax = p.teff_axis_x;
                        double ay = p.teff_axis_y;
                        double al = std::sqrt(ax*ax + ay*ay);
                        if (al > 0.0) {
                            ax /= al;
                            ay /= al;
                        }

                        // cos(угол между касательной и осью)
                        double cosA = std::fabs(tx*ax + ty*ay);

                        double cosTol;
                        if (p.teff_theta_deg <= 0.0) {
                            cosTol = 1.0;
                        } else {
                            const double rad = p.teff_theta_deg * M_PI / 180.0;
                            cosTol = std::cos(rad);
                        }

                        // множитель для (1 - Teff)
                        double k = p.teff_k_perp; // по умолчанию "поперечная" граница
                        if (cosA > cosTol) {
                            // плавный переход от parallel -> perp
                            const double denom = (1.0 - cosTol);
                            double w = (denom > 0.0) ? (cosA - cosTol) / denom : 1.0;
                            if (w < 0.0) w = 0.0;
                            if (w > 1.0) w = 1.0;
                            k = p.teff_k_parallel * w + p.teff_k_perp * (1.0 - w);
                        }

                        if (k < 0.0) k = 0.0;

                        // масштабируем вероятность "убийства" луча
                        double pkill0 = 1.0 - tprob;
                        if (pkill0 < 0.0) pkill0 = 0.0;
                        if (pkill0 > 1.0) pkill0 = 1.0;

                        double pkill = pkill0 * k;
                        if (pkill < 0.0) pkill = 0.0;
                        if (pkill > 1.0) pkill = 1.0;

                        tprob = 1.0 - pkill; // новая вероятность прохождения
                    }

                    // --- дальше логика как была, но уже с модифицированным tprob ---
                    if (p.teff_analytic) {
                        // только статистика по Teff, направление не меняем
                        if (tprob >= 1.0) {
                            ++trans_internal_global;
                        } else if (tprob > 0.0) {
                            if (rng.uniform() < tprob) ++trans_internal_global;
                        }
                        x = nxp + 1e-9 * vx;
                        y = nyp + 1e-9 * vy;
                    } else {
                        const bool do_transmit = (rng.uniform() < tprob);
                        if (do_transmit) {
                            ++trans_internal_global;
                            x = nxp + 1e-9 * vx;
                            y = nyp + 1e-9 * vy;
                        } else {
                            // анизотропная спекулярность (как было)
                            double pspec = p.specular_p;

                            if (p.rough_enabled) {
                                // используем уже посчитанный ex, ey, el, tx, ty
                                double ax = p.rough_axis_x;
                                double ay = p.rough_axis_y;
                                double al = std::sqrt(ax*ax + ay*ay);
                                if (al > 0.0) {
                                    ax /= al;
                                    ay /= al;
                                }

                                double cosA = std::fabs(tx*ax + ty*ay);

                                double cosTol;
                                if (p.rough_theta_deg <= 0.0) {
                                    cosTol = 1.0;
                                } else {
                                    const double rad = p.rough_theta_deg * M_PI / 180.0;
                                    cosTol = std::cos(rad);
                                }

                                double w = 0.0;
                                if (cosA > cosTol) {
                                    const double denom = (1.0 - cosTol);
                                    w = (denom > 0.0) ? (cosA - cosTol) / denom : 1.0;
                                    if (w < 0.0) w = 0.0;
                                    if (w > 1.0) w = 1.0;
                                }

                                pspec = p.rough_p_rough +
                                        (p.rough_p_smooth - p.rough_p_rough) * w;

                                if (pspec < 0.0) pspec = 0.0;
                                if (pspec > 1.0) pspec = 1.0;
                            }

                            if (rng.uniform() < pspec) {
                                // зеркальное отражение
                                double nx = -ey;
                                double ny =  ex;
                                norm2(nx, ny);
                                if (vx*nx + vy*ny > 0.0) {
                                    nx = -nx;
                                    ny = -ny;
                                }
                                const double vdotn = (vx*nx + vy*ny);
                                vx = vx - 2.0 * vdotn * nx;
                                vy = vy - 2.0 * vdotn * ny;
                            } else {
                                // диффузное переизлучение
                                double nx = -ey;
                                double ny =  ex;
                                norm2(nx, ny);
                                const double sgn = (vx*nx + vy*ny) < 0.0 ? 1.0 : -1.0;
                                diffuse_halfspace(rng, sgn*nx, sgn*ny, vx, vy);
                            }

                            x = nxp + 1e-9 * vx;
                            y = nyp + 1e-9 * vy;
                        }
                    }
                    continue;
                } else if (hit.kind == EDGE_PORE) {
                        // ПОРА = поглощение: хорда до поры тоже должна учитываться
                        ++hits_pore_global;
                        alive = false;
                        break;
                } else {
                    // стенка образца
                    if (hit.kind == EDGE_RIGHT) ++transmitted_global;
                    else                         ++reflected_global;
                    alive = false;
                    break;
                }
            } // bounces
        } // rays
    } // parallel

    out_stats.sum_chord      = sum_chord_global;
    out_stats.count_chord    = count_chord_global;
    out_stats.sum_xadv       = sum_xadv_global;
    out_stats.transmitted    = transmitted_global;
    out_stats.reflected      = reflected_global;
    out_stats.hits_internal  = hits_internal_global;
    out_stats.trans_internal = trans_internal_global;
    out_stats.hits_pore      = hits_pore_global;
}

