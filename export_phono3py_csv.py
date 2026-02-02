import h5py, numpy as np, csv, sys
h5 = sys.argv[1] if len(sys.argv)>1 else "kappa-m191919_old.hdf5"
T_target = 300.0   # К
with h5py.File(h5, "r") as f:
    temps = f["temperature"][:]           # (nT,)
    it = int(np.argmin(np.abs(temps - T_target)))
    freq = f["frequency"][:]              # (nq, nb) in THz
    gv   = f["group_velocity"][:]         # (nT, nq, nb, 3) in m/s
    cp   = f["heat_capacity"][:]          # (nT, nq, nb) (см. примечание об единицах ниже)
    # gamma может быть в kappa-m*.hdf5; формула tau из оф. гайда:
    # lifetime = 1 / (2 * 2 * pi * gamma) (gamma в THz)
    gamma = f["gamma"][:]                 # (nT, nq, nb) in THz
    gv_norm = np.linalg.norm(gv[it], axis=-1)         # (nq, nb)
    tau = np.where(gamma[it] > 0, 1.0/(2*2*np.pi*gamma[it]), 0.0)  # s
    Lambda_bulk = gv_norm * tau                              # m
    rows = []
    nq, nb = freq.shape
    for iq in range(nq):
        for ib in range(nb):
            rows.append({
                "q_index": iq,
                "branch": ib,
                "frequency_THz": float(freq[iq, ib]),
                "vg_m_per_s": float(gv_norm[iq, ib]),
                "gamma_THz": float(gamma[it, iq, ib]),
                "tau_s": float(tau[iq, ib]),
                "Lambda_bulk_m": float(Lambda_bulk[iq, ib]),
                "C_J_per_m3K": float(cp[it, iq, ib]),
            })
with open("si_300K_spectral.csv", "w", newline="") as g:
    w = csv.DictWriter(g, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)
print("Wrote si_300K_spectral.csv with", len(rows), "modes")