"""
Analisis korelasi Kendall tau-b: waktu belajar mingguan (studytime) dan nilai akhir (G3)
Data: UCI Student Performance, berkas student-por.csv (mata pelajaran Bahasa Portugis, n = 649)
Sumber data: https://archive.ics.uci.edu/dataset/320/student+performance (CC BY 4.0)

Cara pakai (dari folder utama repositori):
    pip install -r requirements.txt
    python python/analisis_kendall_tau_b.py
    python python/analisis_kendall_tau_b.py --data data/student-por.csv --out output

Keluaran (folder output/): tabel CSV dan tiga gambar yang dipakai pada artikel.
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEED = 2026          # seed bootstrap (dipakai pada artikel)
N_BOOT = 5000        # banyaknya resampel bootstrap
ALPHA = 0.05


# ---------------------------------------------------------------- fungsi inti
def baca_data(path):
    # sep=None: pemisah (koma atau titik koma) dideteksi otomatis
    return pd.read_csv(path, sep=None, engine="python")


def hitung_pasangan(x, y):
    """Hitung pasangan konkordan (C), diskordan (D), dan seri untuk seluruh pasangan i<j."""
    n = len(x)
    C = D = Tx = Ty = Txy = 0
    for i in range(n - 1):
        sx = np.sign(x[i + 1:] - x[i])
        sy = np.sign(y[i + 1:] - y[i])
        prod = sx * sy
        C += int((prod > 0).sum())
        D += int((prod < 0).sum())
        Tx += int(((sx == 0) & (sy != 0)).sum())    # seri hanya pada x
        Ty += int(((sx != 0) & (sy == 0)).sum())    # seri hanya pada y
        Txy += int(((sx == 0) & (sy == 0)).sum())   # seri pada keduanya
    return dict(C=C, D=D, seri_x=Tx, seri_y=Ty, seri_xy=Txy)


def uji_kendall_tau_b(x, y):
    """Kendall tau-b dengan statistik z yang dikoreksi untuk seri (Persamaan 1 dan 5-6 pada artikel)."""
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    p = hitung_pasangan(x, y)
    n0 = n * (n - 1) // 2
    n1 = p["seri_x"] + p["seri_xy"]
    n2 = p["seri_y"] + p["seri_xy"]
    S = p["C"] - p["D"]
    tau_b = S / np.sqrt((n0 - n1) * (n0 - n2))

    t = np.array(list(Counter(x).values()))
    u = np.array(list(Counter(y).values()))
    v0 = n * (n - 1) * (2 * n + 5)
    vt = (t * (t - 1) * (2 * t + 5)).sum()
    vu = (u * (u - 1) * (2 * u + 5)).sum()
    At, Au = (t * (t - 1)).sum(), (u * (u - 1)).sum()
    Bt, Bu = (t * (t - 1) * (t - 2)).sum(), (u * (u - 1) * (u - 2)).sum()
    var_S = (v0 - vt - vu) / 18 + At * Au / (2 * n * (n - 1)) + Bt * Bu / (9 * n * (n - 1) * (n - 2))
    z = S / np.sqrt(var_S)
    p_dua_arah = 2 * stats.norm.sf(abs(z))

    # pembanding: implementasi SciPy (varian b, hampiran asimtotik)
    ref = stats.kendalltau(x, y, variant="b")
    assert abs(ref.statistic - tau_b) < 1e-12, "tau-b tidak cocok dengan SciPy"

    return dict(n=n, n0=n0, n1=n1, n2=n2, **p, S=S, tau_b=tau_b, sd_S=np.sqrt(var_S),
                z=z, p_dua_arah=p_dua_arah, p_scipy=ref.pvalue)


def bootstrap_tau_b(x, y, rng, B=N_BOOT):
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    out = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        out[b] = stats.kendalltau(x[i], y[i], variant="b").statistic
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- gambar
def buat_gambar(df, hasil, out):
    plt.rcParams.update({"font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    biru, merah = "#2F5D8A", "#B5473A"

    # Gambar 1: sebaran studytime dan histogram G3
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw={"width_ratios": [1, 1.5]})
    vc = df["studytime"].value_counts().sort_index()
    ax[0].bar(vc.index, vc.values, color=biru, width=0.65)
    for k, v in zip(vc.index, vc.values):
        ax[0].text(k, v + 5, str(v), ha="center", fontsize=9)
    ax[0].set_xticks([1, 2, 3, 4])
    ax[0].set_xticklabels(["1\n<2 jam", "2\n2-5 jam", "3\n5-10 jam", "4\n>10 jam"], fontsize=8.5)
    ax[0].set_xlabel("studytime"); ax[0].set_ylabel("Banyak siswa"); ax[0].set_ylim(0, 350)
    ax[0].set_title("(a)", loc="left", fontsize=10)
    c = df["G3"].value_counts().sort_index()
    ax[1].bar(c.index, c.values, color=[merah if g == 0 else biru for g in c.index], width=0.8)
    ax[1].set_xlabel("G3 (nilai akhir)"); ax[1].set_ylabel("Banyak siswa")
    ax[1].set_title("(b)", loc="left", fontsize=10); ax[1].set_xticks(range(0, 20, 2))
    ax[1].annotate("siswa ber-G3 nol", xy=(0, c.get(0, 0)), xytext=(2.2, 48), fontsize=8.5, color=merah,
                   arrowprops=dict(arrowstyle="-", color=merah, lw=0.8))
    plt.tight_layout(); plt.savefig(out / "gambar1_sebaran.png", dpi=220); plt.close()

    # Gambar 2: boxplot G3 per kategori studytime
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    kat = [1, 2, 3, 4]
    data = [df.loc[df.studytime == k, "G3"].values for k in kat]
    bp = ax.boxplot(data, positions=kat, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#111", lw=1.6))
    for b in bp["boxes"]:
        b.set_facecolor("#D5E1EE")
    rng = np.random.default_rng(3)
    for k, d in zip(kat, data):
        ax.scatter(k + rng.uniform(-0.16, 0.16, len(d)), d + rng.uniform(-0.25, 0.25, len(d)),
                   s=6, color=biru, alpha=0.35, linewidths=0)
        ax.scatter([k], [d.mean()], marker="D", s=26, color=merah, zorder=5)
    ax.set_xticks(kat)
    ax.set_xticklabels([f"{k}\nn = {len(d)}" for k, d in zip(kat, data)], fontsize=9)
    ax.set_xlabel("studytime"); ax.set_ylabel("G3 (nilai akhir)"); ax.set_ylim(-0.8, 20.5)
    plt.tight_layout(); plt.savefig(out / "gambar2_boxplot.png", dpi=220); plt.close()

    # Gambar 3: tau-b dengan selang kepercayaan bootstrap
    fig, ax = plt.subplots(figsize=(5.4, 1.9))
    for i, (nama, h) in enumerate(hasil.items()):
        y0 = 1 - i
        ax.plot([h["ci_bawah"], h["ci_atas"]], [y0, y0], color=biru, lw=2)
        ax.scatter([h["tau_b"]], [y0], color=biru, s=40, zorder=3)
        ax.text(h["tau_b"], y0 + 0.2, f"{h['tau_b']:.4f}", ha="center", fontsize=9)
    ax.axvline(0, color="#777", lw=0.8, ls="--")
    ax.set_yticks([1, 0]); ax.set_yticklabels([f"{k} (n = {v['n']})" for k, v in hasil.items()], fontsize=9)
    ax.set_ylim(-0.6, 1.6); ax.set_xlim(-0.05, 0.35)
    ax.set_xlabel("Kendall tau-b (garis = selang kepercayaan bootstrap 95%)")
    plt.tight_layout(); plt.savefig(out / "gambar3_tau_b.png", dpi=220); plt.close()


# ---------------------------------------------------------------- program utama
def main():
    akar = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(akar / "data" / "student-por.csv"))
    ap.add_argument("--out", default=str(akar / "output"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # Tahap 1. Persiapan dan pemeriksaan data
    df = baca_data(a.data)
    print(f"Dimensi data       : {df.shape}")
    print(f"Data hilang        : {df[['studytime', 'G3']].isna().sum().to_dict()}")
    print(f"Baris duplikat     : {df.duplicated().sum()}")

    # Tahap 2. Statistika deskriptif
    g = df.groupby("studytime")["G3"]
    desk = pd.DataFrame({"n": g.size(), "persen": (g.size() / len(df) * 100).round(1),
                         "rata_rata": g.mean().round(2), "sd": g.std().round(2),
                         "median": g.median(), "q1": g.quantile(.25), "q3": g.quantile(.75),
                         "min": g.min(), "maks": g.max()})
    desk.to_csv(out / "tabel_deskriptif.csv")
    print("\nDeskriptif G3 menurut studytime:\n", desk)
    nol = df[df["G3"] == 0]
    print(f"\nSiswa ber-G3 nol   : {len(nol)} (absences maks = {nol['absences'].max()}; "
          f"sebaran studytime = {nol['studytime'].value_counts().sort_index().to_dict()})")
    print(f"Skewness G3        : {df['G3'].skew():.2f}")

    # Tahap 3-4. Pasangan, uji Kendall tau-b, bootstrap (satu generator acak, urutan tetap)
    rng = np.random.default_rng(SEED)
    analisis = {"Seluruh siswa": df, "Tanpa G3 = 0": df[df["G3"] > 0]}   # Tahap 5: analisis kepekaan
    hasil = {}
    for nama, d in analisis.items():
        h = uji_kendall_tau_b(d["studytime"].values, d["G3"].values)
        h["ci_bawah"], h["ci_atas"] = bootstrap_tau_b(d["studytime"].values, d["G3"].values, rng)
        h["spearman"] = stats.spearmanr(d["studytime"], d["G3"]).statistic
        hasil[nama] = h
        print(f"\n== {nama} ==")
        print(f"n = {h['n']}, n0 = {h['n0']}, C = {h['C']}, D = {h['D']}, S = {h['S']}")
        print(f"seri hanya studytime = {h['seri_x']}, seri hanya G3 = {h['seri_y']}, seri keduanya = {h['seri_xy']}")
        print(f"tau-b = {h['tau_b']:.4f}, z = {h['z']:.2f}, p (dua arah) = {h['p_dua_arah']:.2e}")
        print(f"CI bootstrap 95% = [{h['ci_bawah']:.4f}, {h['ci_atas']:.4f}], Spearman = {h['spearman']:.4f}")
        print(f"Keputusan (alpha = {ALPHA}): {'tolak H0' if h['p_dua_arah'] < ALPHA else 'gagal tolak H0'}")
    pd.DataFrame(hasil).T.to_csv(out / "hasil_uji_kendall.csv")

    h0 = hasil["Seluruh siswa"]
    pair = pd.DataFrame({"jenis": ["Konkordan (C)", "Diskordan (D)", "Seri hanya studytime",
                                    "Seri hanya G3", "Seri keduanya", "Seluruh pasangan (n0)"],
                         "banyak": [h0["C"], h0["D"], h0["seri_x"], h0["seri_y"], h0["seri_xy"], h0["n0"]]})
    pair["persen"] = (pair["banyak"] / h0["n0"] * 100).round(1)
    pair.to_csv(out / "tabel_pasangan.csv", index=False)
    print(f"\nKonkordan di antara pasangan tak seri: {h0['C'] / (h0['C'] + h0['D']) * 100:.1f}%")

    buat_gambar(df, hasil, out)
    print(f"\nSelesai. Tabel dan gambar tersimpan di: {out}")


if __name__ == "__main__":
    main()
