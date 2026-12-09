# Hubungan Waktu Belajar Mingguan dan Nilai Akhir Siswa: Uji Korelasi Kendall Tau-b

Kode dan keluaran analisis untuk artikel Proyek NONPAR (Statistika Nonparametrik).

**Pertanyaan penelitian:** apakah siswa yang belajar lebih lama per minggu cenderung memiliki nilai akhir lebih tinggi?
**Metode:** korelasi Kendall tau-b (uji dua arah, alpha = 0,05) antara `studytime` (ordinal, 4 kategori) dan `G3` (nilai akhir, 0-20), n = 649.

## Isi repositori

```
data/      student-por.csv            (data UCI, mata pelajaran Bahasa Portugis)
python/    analisis_kendall_tau_b.py  (analisis lengkap, tabel, dan gambar)
R/         analisis_kendall_tau_b.R   (analisis yang setara dalam R)
output/    tabel CSV dan gambar hasil jalankan skrip
requirements.txt
```

## Cara menjalankan

Python (3.9 atau lebih baru):

```bash
pip install -r requirements.txt
python python/analisis_kendall_tau_b.py
```

R (hanya paket bawaan):

```bash
Rscript R/analisis_kendall_tau_b.R
```

Jalankan dari folder utama repositori. Skrip mendeteksi pemisah kolom (koma atau titik koma) secara otomatis.

## Hasil utama

| Analisis | n | tau-b | z | p (dua arah) | Selang kepercayaan bootstrap 95% |
|---|---|---|---|---|---|
| Seluruh siswa | 649 | 0,2216 | 7,00 | 2,5 x 10^-12 | 0,1628 sampai 0,2785 |
| Tanpa siswa ber-G3 nol | 634 | 0,2132 | 6,65 | 2,9 x 10^-11 | 0,1537 sampai 0,2716 |

Selang bootstrap memakai `seed = 2026` dan 5.000 resampel. Angka di atas berasal dari skrip Python. Skrip R memakai generator acak berbeda, sehingga batas selangnya dapat berbeda tipis, sedangkan tau-b, z, dan p sama.

## Data dan sitasi

Data: Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T (lisensi CC BY 4.0).
Dataset ini diperkenalkan oleh Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. *Proceedings of FUBUTEC 2008*, hlm. 5-12.

Berkas `student-mat.csv` tidak dipakai karena 382 siswa muncul di kedua berkas, sehingga menggabungkannya akan melanggar asumsi independensi.

## Catatan

Data bersifat observasional, sehingga hasil hanya menunjukkan keterkaitan dan bukan sebab-akibat.

