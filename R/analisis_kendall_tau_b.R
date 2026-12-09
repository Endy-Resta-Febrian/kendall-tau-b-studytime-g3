# Analisis korelasi Kendall tau-b: studytime dan G3
# Data: UCI Student Performance, berkas student-por.csv (n = 649)
# Cara pakai (dari folder utama repositori):  Rscript R/analisis_kendall_tau_b.R
# Hanya memakai paket bawaan R.

set.seed(2026)
berkas <- "data/student-por.csv"
dir.create("output", showWarnings = FALSE)

# Tahap 1. Persiapan dan pemeriksaan data (pemisah dideteksi: koma atau titik koma)
baris1 <- readLines(berkas, n = 1)
pemisah <- if (grepl(";", baris1)) ";" else ","
df <- read.csv(berkas, sep = pemisah)
cat("Dimensi data   :", dim(df), "\n")
cat("Data hilang    :", colSums(is.na(df[, c("studytime", "G3")])), "\n")
cat("Baris duplikat :", sum(duplicated(df)), "\n")

# Tahap 2. Statistika deskriptif
desk <- do.call(rbind, lapply(split(df$G3, df$studytime), function(v)
  data.frame(n = length(v), rata_rata = round(mean(v), 2), sd = round(sd(v), 2),
             median = median(v), q1 = unname(quantile(v, .25)), q3 = unname(quantile(v, .75)),
             min = min(v), maks = max(v))))
print(desk)
write.csv(desk, "output/tabel_deskriptif_R.csv")
cat("Siswa ber-G3 nol:", sum(df$G3 == 0), "| absences maks:", max(df$absences[df$G3 == 0]), "\n")

# Tahap 3. Pemeriksaan asumsi (boxplot monoton)
png("output/gambar2_boxplot_R.png", width = 1200, height = 800, res = 200)
boxplot(G3 ~ studytime, data = df, xlab = "studytime", ylab = "G3", main = "G3 menurut studytime")
dev.off()

# Fungsi: pasangan konkordan/diskordan/seri, tau-b, z (ragam dikoreksi seri), p dua arah
uji_tau_b <- function(x, y) {
  n <- length(x)
  C <- D <- 0
  for (i in 1:(n - 1)) {
    sx <- sign(x[(i + 1):n] - x[i]); sy <- sign(y[(i + 1):n] - y[i])
    C <- C + sum(sx * sy > 0); D <- D + sum(sx * sy < 0)
  }
  t <- as.numeric(table(x)); u <- as.numeric(table(y))
  n0 <- n * (n - 1) / 2; n1 <- sum(t * (t - 1) / 2); n2 <- sum(u * (u - 1) / 2)
  S <- C - D
  tau_b <- S / sqrt((n0 - n1) * (n0 - n2))
  v0 <- n * (n - 1) * (2 * n + 5)
  vt <- sum(t * (t - 1) * (2 * t + 5)); vu <- sum(u * (u - 1) * (2 * u + 5))
  var_S <- (v0 - vt - vu) / 18 +
    sum(t * (t - 1)) * sum(u * (u - 1)) / (2 * n * (n - 1)) +
    sum(t * (t - 1) * (t - 2)) * sum(u * (u - 1) * (u - 2)) / (9 * n * (n - 1) * (n - 2))
  z <- S / sqrt(var_S)
  c(n = n, n0 = n0, C = C, D = D, S = S, tau_b = tau_b, z = z, p = 2 * pnorm(-abs(z)))
}

# Tahap 4. Uji Kendall tau-b
h1 <- uji_tau_b(df$studytime, df$G3)
r1 <- cor.test(df$studytime, df$G3, method = "kendall", exact = FALSE)   # pembanding bawaan R
print(round(h1, 4)); print(r1)
stopifnot(abs(unname(r1$estimate) - h1["tau_b"]) < 1e-10)

# Tahap 5. Analisis kepekaan tanpa G3 = 0
df2 <- subset(df, G3 > 0)
h2 <- uji_tau_b(df2$studytime, df2$G3)
r2 <- cor.test(df2$studytime, df2$G3, method = "kendall", exact = FALSE)
print(round(h2, 4)); print(r2)

# Selang kepercayaan bootstrap persentil 95% (5.000 resampel).
# Catatan: generator acak R berbeda dengan Python, jadi batas selang dapat sedikit berbeda.
boot_tau <- function(d, B = 5000) {
  b <- replicate(B, { i <- sample(nrow(d), replace = TRUE)
    cor(d$studytime[i], d$G3[i], method = "kendall") })
  quantile(b, c(.025, .975))
}
ci1 <- boot_tau(df); ci2 <- boot_tau(df2)
cat("CI bootstrap seluruh siswa :", round(ci1, 4), "\n")
cat("CI bootstrap tanpa G3 = 0  :", round(ci2, 4), "\n")

hasil <- data.frame(analisis = c("Seluruh siswa", "Tanpa G3 = 0"), rbind(h1, h2),
                    ci_bawah = c(ci1[1], ci2[1]), ci_atas = c(ci1[2], ci2[2]), row.names = NULL)
write.csv(hasil, "output/hasil_uji_kendall_R.csv", row.names = FALSE)
cat("Keputusan (alpha = 0,05):", ifelse(h1["p"] < 0.05, "tolak H0", "gagal tolak H0"), "\n")
