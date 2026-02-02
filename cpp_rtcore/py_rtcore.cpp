#include "rtcore.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

PYBIND11_MODULE(rtcore, m) {
    py::class_<RTParams>(m, "RTParams")
        .def(py::init<>())
        .def_readwrite("W", &RTParams::W)
        .def_readwrite("H", &RTParams::H)
        .def_readwrite("inj_min_rad", &RTParams::inj_min_rad)
        .def_readwrite("inj_max_rad", &RTParams::inj_max_rad)
        .def_readwrite("start_y_min", &RTParams::start_y_min)
        .def_readwrite("start_y_max", &RTParams::start_y_max)
        .def_readwrite("max_bounces", &RTParams::max_bounces)
        .def_readwrite("periodic", &RTParams::periodic)
        .def_readwrite("specular_p", &RTParams::specular_p)
        .def_readwrite("omega", &RTParams::omega)
        .def_readwrite("omega_max", &RTParams::omega_max)
        .def_readwrite("t_gamma", &RTParams::t_gamma)
        .def_readwrite("seed_base", &RTParams::seed_base)
        .def_readwrite("chord_first_hit", &RTParams::chord_first_hit)
        .def_readwrite("teff_analytic", &RTParams::teff_analytic)
        // --- NEW ---
        .def_readwrite("rough_enabled",   &RTParams::rough_enabled)
        .def_readwrite("rough_axis_x",    &RTParams::rough_axis_x)
        .def_readwrite("rough_axis_y",    &RTParams::rough_axis_y)
        .def_readwrite("rough_p_smooth",  &RTParams::rough_p_smooth)
        .def_readwrite("rough_p_rough",   &RTParams::rough_p_rough)
        .def_readwrite("rough_theta_deg", &RTParams::rough_theta_deg)
        // --- NEW ---
        .def_readwrite("teff_aniso_enabled",    &RTParams::teff_aniso_enabled)
        .def_readwrite("teff_axis_x",           &RTParams::teff_axis_x)
        .def_readwrite("teff_axis_y",           &RTParams::teff_axis_y)
        .def_readwrite("teff_theta_deg",        &RTParams::teff_theta_deg)
        .def_readwrite("teff_k_parallel",       &RTParams::teff_k_parallel)
        .def_readwrite("teff_k_perp",           &RTParams::teff_k_perp)
    ;

    py::class_<RTStats>(m, "RTStats")
        .def(py::init<>())
        .def_readwrite("sum_chord", &RTStats::sum_chord)
        .def_readwrite("count_chord", &RTStats::count_chord)
        .def_readwrite("sum_xadv", &RTStats::sum_xadv)
        .def_readwrite("transmitted", &RTStats::transmitted)
        .def_readwrite("reflected", &RTStats::reflected)
        .def_readwrite("hits_internal", &RTStats::hits_internal)
        .def_readwrite("trans_internal", &RTStats::trans_internal)
        .def_readwrite("hits_pore", &RTStats::hits_pore)
    ;

    // Обёртка для функции ядра с входом NumPy
    m.def("trace_many_rays_batch",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> edges_xy,
           py::array_t<int,    py::array::c_style | py::array::forcecast> edges_kind,
           std::size_t n_rays,
           const RTParams& p) {
            // edges_xy: (2*M, 2), edges_kind: (M,)
            py::buffer_info xy = edges_xy.request();
            py::buffer_info kd = edges_kind.request();

            if (xy.ndim != 2 || xy.shape[1] != 2)
                throw std::runtime_error("edges_xy must have shape (2*M, 2)");
            if (kd.ndim != 1)
                throw std::runtime_error("edges_kind must have shape (M,)");

            const std::size_t twoM = (std::size_t)xy.shape[0];
            if (twoM % 2 != 0)
                throw std::runtime_error("edges_xy rows must be even (2*M)");
            const std::size_t M = twoM / 2;
            if ((std::size_t)kd.shape[0] != M)
                throw std::runtime_error("edges_kind length must be M");

            // собрать массив Edge
            const double* xy_ptr = static_cast<const double*>(xy.ptr);
            const int*    k_ptr  = static_cast<const int*>(kd.ptr);

            std::vector<Edge> edges;
            edges.reserve(M);
            for (std::size_t i = 0; i < M; ++i) {
                const double x1 = xy_ptr[(2*i + 0)*2 + 0];
                const double y1 = xy_ptr[(2*i + 0)*2 + 1];
                const double x2 = xy_ptr[(2*i + 1)*2 + 0];
                const double y2 = xy_ptr[(2*i + 1)*2 + 1];
                const int kind  = k_ptr[i];
                edges.push_back(Edge{ x1, y1, x2, y2, kind });
            }

            RTStats out{};
            trace_many_rays_batch(p, edges.data(), edges.size(), n_rays, out);

            // вернём dict, как ожидает твой Python
            py::dict d;
            d["sum_chord"]      = out.sum_chord;
            d["count_chord"]    = out.count_chord;
            d["sum_xadv"]       = out.sum_xadv;
            d["transmitted"]    = out.transmitted;
            d["reflected"]      = out.reflected;
            d["hits_internal"]  = out.hits_internal;
            d["trans_internal"] = out.trans_internal;
            d["hits_pore"] = out.hits_pore;
            return d;
        }
    );
}
