import numpy as np
import h5py
import csv

H5 = "kappa-graphite-alma_30x30x10_fullBTE_300K.hdf5"
ALMA_FULLBTE_CSV = r"results/graphite_kappa_30x30x10_fullBTE.csv"  # путь поправь под себя
NBINS = 40

def read_target_kappa_xx(csv_path: str) -> float:
    with open(csv_path, "r", newline="") as f:
        r = list(csv.reader(f))
    # header: Temp[K],kappaRTA<1,0,0>[W/m-K],kappaBTE<1,0,0>[W/m-K]
    vals = r[1]
    return float(vals[2])  # kappaBTE along <1,0,0>

def replace_dataset(f, name, data, dtype=None):
    if name in f:
        del f[name]
    f.create_dataset(name, data=data if dtype is None else np.asarray(data, dtype=dtype))

def main():
    target = read_target_kappa_xx(ALMA_FULLBTE_CSV)
    with h5py.File(H5, "r+") as f:
        k = np.array(f["kappa"][0], dtype=float)  # [xx,yy,zz,xy,xz,yz]
        kxx = float(k[0])

        # масштаб, чтобы bulk совпал с ALMA fullBTE
        scale = target / kxx if kxx != 0 else 1.0
        print("target kxx:", target, "current kxx:", kxx, "scale:", scale)

        # 1) масштабируем kappa и mode_kappa одинаково
        k_new = k * scale
        f["kappa"][0] = k_new

        mk = f["mode_kappa"][0]
        f["mode_kappa"][0] = mk * scale

        # 2) делаем mesh соответствующим Nq=NBINS (иначе спектр ломается)
        replace_dataset(f, "mesh", np.array([NBINS, 1, 1], dtype=np.int64))

        # 3) веса (если нужны где-то дальше) — int, сумма = meshprod
        #    Тут meshprod = NBINS, значит все веса = 1
        replace_dataset(f, "weight", np.ones((NBINS,), dtype=np.int64))

        # 4) sanity print
        meshprod = int(np.prod(f["mesh"][:]))
        mk2 = f["mode_kappa"][0]
        print("mesh:", f["mesh"][:], "meshprod:", meshprod)
        print("kappa now:", f["kappa"][0])
        print("k_from_mode:", float(mk2.sum()/meshprod))

if __name__ == "__main__":
    main()
