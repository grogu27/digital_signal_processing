import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import freqz

# ------------------------- Параметры варианта 14 -------------------------
FILTER_TYPE = "highpass"   # ФВЧ
A_stop      = 44.0         # дБ, подавление в полосе задерживания
delta_f     = 1200.0       # Гц, ширина переходной полосы
fs          = 7200.0       # Гц, частота дискретизации
F1          = 860.0        # Гц, частота среза (F1)
F2          = None         # Гц, не задана в варианте

# Нормированная частота среза (рад/отсчёт)
Omega_c = 2.0 * np.pi * F1 / fs
# Нормированная ширина переходной полосы
df_norm = delta_f / fs

print(f"Вариант 14: ФВЧ")
print(f"fд = {fs} Гц, F1 = {F1} Гц, Δf = {delta_f} Гц, A = {A_stop} дБ")
print(f"Ωc = {Omega_c:.6f} рад/отсчёт = {Omega_c/np.pi:.4f}π")
print(f"Δf норм. = {df_norm:.6f}")

# ------------------------- Выбор окна и длины ИХ -------------------------
# Выбираем окно с запасом по подавлению:
# Hanning ~44 дБ, Hamming ~53 дБ, Blackman ~74 дБ
# Для A_stop = 44 дБ берём Хэмминг (53 дБ) с запасом ~9 дБ
if A_stop <= 40:
    window_name = "hanning"
    N_est = 3.1 / df_norm
elif A_stop <= 53:
    window_name = "hamming"
    N_est = 3.3 / df_norm
else:
    window_name = "blackman"
    N_est = 5.5 / df_norm

# N = 2M + 1 (нечётное)
M = int(np.ceil((N_est - 1) / 2))
N = 2 * M + 1

print(f"Окно: {window_name}, оценка N = {N_est:.1f}, выбрано N = {N} (M = {M})")

# ------------------------- Расчёт ИХ идеального ФВЧ -------------------------
# h(n) для -M <= n <= M
n_sym = np.arange(-M, M + 1)

h_ideal = np.zeros_like(n_sym, dtype=float)
for i, n in enumerate(n_sym):
    if n == 0:
        h_ideal[i] = (np.pi - Omega_c) / np.pi
    else:
        h_ideal[i] = -np.sin(Omega_c * n) / (np.pi * n)

# Сдвиг вправо на M: h(n) = h(n - M), 0 <= n <= 2M
h = h_ideal.copy()
n = np.arange(0, N)

# ------------------------- Оконная функция -------------------------
# Окно задано для -M <= n <= M, затем сдвигается
if window_name == "hanning":
    w_sym = 0.5 + 0.5 * np.cos(n_sym * np.pi / M)
elif window_name == "hamming":
    w_sym = 0.54 + 0.46 * np.cos(n_sym * np.pi / M)
else:  # blackman
    w_sym = 0.42 + 0.5 * np.cos(n_sym * np.pi / M) + 0.08 * np.cos(2 * n_sym * np.pi / M)

w = w_sym.copy()
h_win = h * w

# ------------------------- Частотные характеристики -------------------------
# freqz возвращает H(e^{jω}) для нормированной частоты 0..π
w_norm, H = freqz(h, worN=4096, fs=2.0)          # нормированная частота (0..1 = 0..π)
w_norm_w, H_w = freqz(h_win, worN=4096, fs=2.0)

# Частота в Гц и в долях π
freqs_hz = w_norm * fs / 2.0
freqs_pi = w_norm / np.pi

# АЧХ в дБ
mag_db = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
mag_db_w = 20 * np.log10(np.maximum(np.abs(H_w), 1e-12))

# ФЧХ (рад)
phase = np.unwrap(np.angle(H))
phase_w = np.unwrap(np.angle(H_w))

# Частота среза -3 дБ от максимума
max_mag = np.max(np.abs(H))
idx_3db = np.argmin(np.abs(np.abs(H) - max_mag / np.sqrt(2)))
fc_3db_hz = freqs_hz[idx_3db]
print(f"Частота среза по -3 дБ: {fc_3db_hz:.2f} Гц (задано F1 = {F1} Гц)")

f1 = 2000.0   # Гц — полоса пропускания ФВЧ (выше F1 + Δf/2)
f2 = 300.0    # Гц — полоса задерживания ФВЧ (ниже F1 - Δf/2)

T = 0.05      # длительность сигнала, с
t = np.arange(0, T, 1.0 / fs)
s = np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t)

# Фильтрация свёрткой
y = np.convolve(s, h, mode="same")
y_win = np.convolve(s, h_win, mode="same")

# ------------------------- Спектры (ДПФ) -------------------------
def spectrum(x):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), d=1.0 / fs)
    return f, np.abs(X) / len(x)

f_s, S = spectrum(s)
f_y, Y = spectrum(y)
f_yw, Y_w = spectrum(y_win)

# ------------------------- Графики -------------------------
os.makedirs("./plots", exist_ok=True)

# 1. Импульсная характеристика (идеальная и усечённая/сдвинутая)
plt.figure(figsize=(10, 4))
plt.stem(n, h, basefmt=" ", label="h(n) (без окна)")
plt.title("Импульсная характеристика ФВЧ (вариант 14)")
plt.xlabel("n"); plt.ylabel("h(n)"); plt.grid(True); plt.legend()
plt.tight_layout(); plt.savefig("./plots/01_impulse_response.png", dpi=150); plt.close()

# 2. АЧХ и ФЧХ (нормированная полоса частот)
fig, ax = plt.subplots(2, 1, figsize=(10, 7))
ax[0].plot(freqs_pi, mag_db, label="|H|, дБ")
ax[0].axvline(F1 / (fs / 2), color="r", ls="--", label=f"F1={F1} Гц")
ax[0].axvline(fc_3db_hz / (fs / 2), color="g", ls=":", label=f"-3 дБ: {fc_3db_hz:.1f} Гц")
ax[0].set_title("АЧХ ФВЧ"); ax[0].set_xlabel("ω/π"); ax[0].set_ylabel("дБ")
ax[0].set_ylim(-100, 10); ax[0].grid(True); ax[0].legend()
ax[1].plot(freqs_pi, phase, label="φ(ω)")
ax[1].set_title("ФЧХ ФВЧ"); ax[1].set_xlabel("ω/π"); ax[1].set_ylabel("рад")
ax[1].grid(True); ax[1].legend()
plt.tight_layout(); plt.savefig("./plots/02_freq_response.png", dpi=150); plt.close()

# 3. Спектр входного сигнала
plt.figure(figsize=(10, 4))
plt.plot(f_s, S)
plt.title("Спектр входного сигнала s(n)")
plt.xlabel("f, Гц"); plt.ylabel("|S|"); plt.grid(True)
plt.tight_layout(); plt.savefig("./plots/03_input_spectrum.png", dpi=150); plt.close()

# 4. Спектр выходного сигнала (без окна)
plt.figure(figsize=(10, 4))
plt.plot(f_y, Y)
plt.title("Спектр сигнала на выходе фильтра (без окна)")
plt.xlabel("f, Гц"); plt.ylabel("|Y|"); plt.grid(True)
plt.tight_layout(); plt.savefig("./plots/04_output_spectrum_no_window.png", dpi=150); plt.close()

# 5. Окно и произведение h(n)·w(n)
plt.figure(figsize=(10, 4))
plt.stem(n, h, basefmt=" ", label="h(n)")
plt.stem(n, w, basefmt=" ", linefmt="C1-", markerfmt="C1o", label="w(n)")
plt.stem(n, h_win, basefmt=" ", linefmt="C2-", markerfmt="C2o", label="h(n)·w(n)")
plt.title(f"ИХ и весовое окно ({window_name})")
plt.xlabel("n"); plt.ylabel("значение"); plt.grid(True); plt.legend()
plt.tight_layout(); plt.savefig("./plots/05_window_product.png", dpi=150); plt.close()

# 6. ЧХ до и после окна
plt.figure(figsize=(10, 4))
plt.plot(freqs_pi, mag_db, label="без окна")
plt.plot(freqs_pi, mag_db_w, label=f"с окном {window_name}")
plt.axvline(F1 / (fs / 2), color="r", ls="--", label=f"F1={F1} Гц")
plt.title("АЧХ до и после применения весового окна")
plt.xlabel("ω/π"); plt.ylabel("дБ"); plt.ylim(-120, 10)
plt.grid(True); plt.legend()
plt.tight_layout(); plt.savefig("./plots/06_freq_response_windowed.png", dpi=150); plt.close()

# 7. Спектр выходного сигнала (с окном)
plt.figure(figsize=(10, 4))
plt.plot(f_yw, Y_w)
plt.title("Спектр сигнала на выходе фильтра (с окном)")
plt.xlabel("f, Гц"); plt.ylabel("|Y|"); plt.grid(True)
plt.tight_layout(); plt.savefig("./plots/07_output_spectrum_windowed.png", dpi=150); plt.close()

print("\nГрафики сохранены в ./plots/:")
for f in sorted(os.listdir("./plots")):
    print("  ", f)

# 1. Подавление в полосе задерживания (для ФВЧ: f <= F1 - Δf/2)
f_stop_edge = F1 - delta_f / 2.0   # 260 Гц
mask_stop = freqs_hz <= f_stop_edge
atten_stop = -np.max(mag_db_w[mask_stop]) if np.any(mask_stop) else np.nan

# 2. Неравномерность в полосе пропускания (f >= F1 + Δf/2 = 1460 Гц)
f_pass_edge = F1 + delta_f / 2.0   # 1460 Гц
mask_pass = freqs_hz >= f_pass_edge
ripple_pass = np.max(mag_db_w[mask_pass]) - np.min(mag_db_w[mask_pass])

print("\n===== Контрольные проверки =====")
print(f"Полоса задерживания: f <= {f_stop_edge:.0f} Гц")
print(f"  Подавление (с окном): {atten_stop:.1f} дБ (требуется >= {A_stop} дБ)"
      f"  {'✓' if atten_stop >= A_stop else '✗'}")
print(f"Полоса пропускания: f >= {f_pass_edge:.0f} Гц")
print(f"  Неравномерность (с окном): {ripple_pass:.2f} дБ")
print(f"Частота среза -3 дБ: {fc_3db_hz:.1f} Гц (F1 = {F1} Гц, Δf/2 = {delta_f/2:.0f} Гц)")
print(f"  Отклонение от F1: {fc_3db_hz - F1:.1f} Гц "
      f"({'в пределах' if abs(fc_3db_hz - F1) <= delta_f/2 else 'ВНЕ'} Δf/2)")
print("\nГотово.")