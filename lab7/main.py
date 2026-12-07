import numpy as np
import matplotlib
matplotlib.use("Agg")          # без интерактивного окна
import matplotlib.pyplot as plt
import os

OUT = "plots"
os.makedirs(OUT, exist_ok=True)

def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)

# =====================================================================
# 1.1  Импульсная характеристика идеального ФНЧ
# =====================================================================
def h_lpf(t, fc, t0, H0=1.0):
    wc = 2*np.pi*fc
    x = wc*(t - t0)
    # sin(x)/x с пределом 1 при x->0
    return np.where(np.abs(x) < 1e-12, H0*2*fc, H0*2*fc*np.sin(x)/x)

def first_zero_length(fc, t0, fs=1e4):
    """Длина ИХ до первого пересечения с нулём (после t0)."""
    t = np.arange(0, 2*t0, 1/fs)
    h = h_lpf(t, fc, t0)
    # ищем первое изменение знака при t > t0
    idx = np.where(t > t0)[0]
    for i in idx[1:]:
        if h[i-1]*h[i] < 0:
            return t[i] - 0.0, t[i] - t0   # абсолютное время и от t0
    return None, None

fs_h = 1e4
t0 = 0.02
t_h = np.arange(0, 2*t0, 1/fs_h)

fig, ax = plt.subplots(figsize=(10,4))
for fc, c in [(100,"tab:green"),(200,"tab:blue"),(400,"tab:red")]:
    ax.plot(t_h*1e3, h_lpf(t_h, fc, t0), color=c, label=f"$f_c={fc}$ Гц")
ax.set_xlabel("t, мс"); ax.set_ylabel("h(t)")
ax.set_title("Импульсная характеристика идеального ФНЧ ($t_0=0.02$ с)")
ax.grid(True); ax.legend()
save(fig, "1_1_impulse_response.png")

print("\n--- 1.1 Длина ИХ до первого нуля ---")
for fc in (100, 200, 400):
    tabs, trel = first_zero_length(fc, t0)
    print(f"fc={fc:4d} Гц : t_первого_нуля={tabs*1e3:7.3f} мс, "
          f"от t0 = {trel*1e3:7.3f} мс  (~1/(2fc)={1/(2*fc)*1e3:.3f} мс)")

# =====================================================================
# 1.2  Частотная характеристика (численное интегрирование)
# =====================================================================
def H_num(w, fc, t0, fs=1e4):
    """H(jw) = ∫_0^{2t0} h(t) e^{-jwt} dt  (метод трапеций)."""
    t = np.arange(0, 2*t0, 1/fs)
    h = h_lpf(t, fc, t0)
    # интегрируем для массива частот
    w = np.atleast_1d(w)
    E = np.exp(-1j*np.outer(w, t))
    return np.trapezoid(E*h[None,:], t, axis=1)

def plot_freq(fc, t0, name):
    w = np.linspace(-20000, 20000, 4001)
    H = H_num(w, fc, t0)
    fig, (a1, a2) = plt.subplots(2,1, figsize=(10,6), sharex=True)
    a1.plot(w, np.abs(H), "tab:blue")
    a1.axvline( 2*np.pi*fc, color="r", ls="--", lw=0.8)
    a1.axvline(-2*np.pi*fc, color="r", ls="--", lw=0.8)
    a1.set_ylabel("|H(jω)|"); a1.grid(True)
    a1.set_title(f"АЧХ и ФЧХ усечённого ФНЧ: $f_c={fc}$ Гц, $t_0={t0}$ с")
    a2.plot(w, np.unwrap(np.angle(H)), "tab:orange")
    a2.set_xlabel("ω, рад/с"); a2.set_ylabel("φ(ω), рад"); a2.grid(True)
    save(fig, name)

# задержка 0.02
plot_freq(200, 0.02, "1_2_freq_fc200_t002.png")

# наклон ФЧХ при разных задержках
print("\n--- 1.2 Наклон ФЧХ ---")
for t0v in (0.01, 0.02, 0.03):
    w = np.linspace(-20000, 20000, 4001)
    H = H_num(w, 200, t0v)
    ph = np.unwrap(np.angle(H))
    # линейная аппроксимация в полосе пропускания
    mask = np.abs(w) <= 2*np.pi*200
    k = np.polyfit(w[mask], ph[mask], 1)[0]
    print(f"t0={t0v:.2f} c : наклон dφ/dω ≈ {k:.5f} с  (-t0 = {-t0v:.5f})")

# разные fc
for fc in (100, 400):
    plot_freq(fc, 0.02, f"1_2_freq_fc{fc}.png")

# =====================================================================
# 1.3  Дискретизация и восстановление, подмена сигнала
# =====================================================================
def restore_kotelnikov(t, samples, Ts, fs_cut=None):
    """Восстановление рядом Котельникова (конечная сумма)."""
    if fs_cut is None:
        fs_cut = 1/Ts
    s = np.zeros_like(t)
    for n, xn in enumerate(samples):
        x = np.pi*fs_cut*(t - n*Ts)
        s += xn*np.where(np.abs(x) < 1e-12, 1.0, np.sin(x)/x)
    return s

def experiment_13(Ts, tag):
    f = 2.0
    t = np.linspace(0, 4, 4001)
    s = np.cos(2*np.pi*f*t)
    n = np.arange(0, int(4/Ts)+1)
    ts = n*Ts
    ss = np.cos(2*np.pi*f*ts)
    sr = restore_kotelnikov(t, ss, Ts)

    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(t, s, "k", lw=2, label="исходный $s(t)$")
    ax.stem(ts, ss, linefmt="C0-", markerfmt="C0o", basefmt=" ",
            label=f"отсчёты, $T_s={Ts}$ с")
    ax.plot(t, sr, "r--", lw=1.5, label="восстановленный")
    ax.set_xlabel("t, с"); ax.set_ylabel("s(t)")
    ax.set_title(f"$f=2$ Гц, $T_s={Ts}$ с ($f_s={1/Ts:.2f}$ Гц)")
    ax.grid(True); ax.legend(loc="upper right")
    save(fig, f"1_3_time_{tag}.png")

    # спектр отсчётов (амплитудный, модуль ДПФ с доп. нулями)
    N = 4096
    S = np.abs(np.fft.fftshift(np.fft.fft(ss, N)))/len(ss)
    freqs = np.fft.fftshift(np.fft.fftfreq(N, d=Ts))
    fig, ax = plt.subplots(figsize=(10,4))
    ax.stem(freqs, S, linefmt="C2-", markerfmt="C2o", basefmt=" ")
    ax.axvline( 1/(2*Ts), color="r", ls="--", lw=0.8, label="$f_s/2$ (ФНЧ)")
    ax.axvline(-1/(2*Ts), color="r", ls="--", lw=0.8)
    ax.set_xlim(-1.5/Ts, 1.5/Ts)
    ax.set_xlabel("f, Гц"); ax.set_ylabel("|S(f)|")
    ax.set_title(f"Спектр отсчётов, $T_s={Ts}$ с")
    ax.grid(True); ax.legend()
    save(fig, f"1_3_spectrum_{tag}.png")

experiment_13(0.4, "Ts04")   # fs = 2.5 Гц  -> нарушение Котельникова (aliasing)
experiment_13(0.2, "Ts02")   # fs = 5 Гц    -> условие выполнено

print("\nГотово. Все графики в папке:", os.path.abspath(OUT))