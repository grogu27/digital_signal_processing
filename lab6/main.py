
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Параметры
# ============================================================
RC = 0.005                      # постоянная времени, с
f1 = 1500.0                     # частота входного сигнала, Гц (800...2000)
w1 = 2*np.pi*f1
A1 = 1.0

fs = 200_000
dt = 1/fs
T_total = 5*RC
t = np.arange(0, T_total, dt)

# ============================================================
# 1.1 Импульсная характеристика и свертка
# ============================================================
h = (1/RC) * np.exp(-t/RC)
s1 = A1 * np.cos(w1 * t)

y_conv = np.convolve(s1, h, mode='full') * dt
t_conv = np.arange(len(y_conv)) * dt
mask = t_conv <= T_total
t_conv_cut = t_conv[mask]
y_conv_cut = y_conv[mask]

plt.figure(figsize=(10, 4))
plt.plot(t*1e3, s1, label='s1(t) — вход', lw=1)
plt.plot(t_conv_cut*1e3, y_conv_cut, label='s2(t) — выход (свертка)', lw=1.5)
plt.xlabel('t, мс'); plt.ylabel('Амплитуда')
plt.title('1.1 Свертка гармонического сигнала с h(t) RC-цепи')
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig('1_1_convolution.png', dpi=150)
plt.close()

# ============================================================
# 1.2 АЧХ и ФЧХ
# ============================================================
f = np.linspace(0, 3/RC, 5000)
w = 2*np.pi*f
H = 1 / (1 + 1j*w*RC)
H_mag = np.abs(H)
H_phase = np.angle(H)

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
ax[0].plot(f, H_mag)
ax[0].set_ylabel('|H(jω)|')
ax[0].set_title('1.2 АЧХ RC-цепи')
ax[0].set_xlabel('f, Гц')
ax[0].grid(True)

ax[1].plot(f, H_phase)
ax[1].set_xlabel('f, Гц'); ax[1].set_ylabel('φ(ω), рад')
ax[1].set_title('ФЧХ RC-цепи')
ax[1].grid(True)
plt.tight_layout()
plt.savefig('1_2_afch_ffch.png', dpi=150)
plt.close()

# ============================================================
# 1.3 Выходной сигнал по КЧХ
# ============================================================
H_f1 = 1 / (1 + 1j*w1*RC)
K = np.abs(H_f1)
phi = np.angle(H_f1)

print(f"RC = {RC} с")
print(f"f1 = {f1} Гц, ω1 = {w1:.2f} рад/с")
print(f"|H(jω1)| = {K:.4f}")
print(f"φ(ω1) = {phi:.4f} рад = {np.degrees(phi):.2f}°")

s1_t = A1 * np.cos(w1 * t)
s2_t = A1 * K * np.cos(w1 * t + phi)

plt.figure(figsize=(10, 4))
plt.plot(t*1e3, s1_t, label='s1(t) — вход', lw=1)
plt.plot(t*1e3, s2_t, label=f's2(t) — выход (|H|={K:.3f}, φ={np.degrees(phi):.1f}°)', lw=2)
plt.xlabel('t, мс'); plt.ylabel('Амплитуда')
plt.title('1.3 Входной и выходной сигналы по КЧХ на частоте f1')
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig('1_3_kchh.png', dpi=150)
plt.close()

# ============================================================
# Сравнение: свертка vs КЧХ
# ============================================================
shift = int(2*RC/dt)
tt = t[shift:]
yy_conv = y_conv[shift:shift+len(tt)]

plt.figure(figsize=(10, 4))
plt.plot(tt*1e3, yy_conv, '--', label='Выход свертки', lw=1.5)
plt.plot(tt*1e3, s2_t[shift:], label='Выход по КЧХ', lw=1)
plt.xlabel('t, мс'); plt.ylabel('Амплитуда')
plt.title('Сравнение выхода свертки и выхода через КЧХ (установившийся режим)')
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig('1_4_compare.png', dpi=150)
plt.close()
