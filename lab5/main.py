import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate



# ============================================================
# 1.1 Аналитическое вычисление интеграла свёртки
# ============================================================
print("=" * 60)
print("1.1 Аналитическое вычисление интеграла свёртки")
print("=" * 60)

def conv_analytic(t):
    """Аналитическая свёртка прямоугольных импульсов длительностью 1 и 2 с."""
    if t < 0:
        return 0.0
    elif t < 1:
        return t
    elif t <= 2:
        return 1.0
    elif t <= 3:
        return 3.0 - t
    else:
        return 0.0

# Вычисление для отдельных значений времени
print("\nПошаговое вычисление интеграла:")

test_times = [-1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4]

for t in test_times:
    if t <= 0 or t >= 3:
        lower = max(0, t - 1)
        upper = min(2, t)
        result = 0.0
        print(f"t = {t:4.1f}: пересечения нет или оно нулевое, y(t) = {result:.2f}")

    elif t < 1:
        lower = 0
        upper = t
        result = upper - lower
        print(f"t = {t:4.1f}: интеграл от 0 до {t:.2f} = {result:.2f}")

    elif t <= 2:
        lower = t - 1
        upper = t
        result = upper - lower
        print(f"t = {t:4.1f}: интеграл от {lower:.2f} до {upper:.2f} = {result:.2f}")

    else:
        lower = t - 1
        upper = 2
        result = upper - lower
        print(f"t = {t:4.1f}: интеграл от {lower:.2f} до 2 = {result:.2f}")

# Построение аналитической свёртки
t_analytic = np.linspace(-1, 4, 1000)
y_analytic = np.array([conv_analytic(t) for t in t_analytic])

plt.figure()
plt.plot(t_analytic, y_analytic, 'b', lw=2,
         label='Аналитическая свёртка')
plt.grid(True)
plt.xlabel('t, с')
plt.ylabel('y(t)')
plt.title('Аналитическое вычисление интеграла свёртки')
plt.legend()
plt.tight_layout()
plt.savefig('1_1_conv_analytic.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nАналитическое вычисление завершено.")
print("График сохранён в файл 1_1_conv_analytic.png")

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

# ============================================================
# Вспомогательные функции
# ============================================================
def rect(t, t0=0.0, duration=1.0):
    """Прямоугольный импульс единичной амплитуды."""
    return np.where((t >= t0) & (t <= t0 + duration), 1.0, 0.0)

def s1(t):
    """Прямоугольный импульс длительности 1 с (t in [0,1])."""
    return rect(t, 0.0, 1.0)

def s2_rect(t):
    """Прямоугольный импульс длительности 2 с (t in [0,2])."""
    return rect(t, 0.0, 2.0)

def s2_harm(t):
    """Гармоническое колебание длительностью 4 с."""
    return np.where((t >= 0) & (t <= 4), np.cos(2 * np.pi * t), 0.0)

# ============================================================
# 1.2 Численное вычисление интеграла свёртки
# ============================================================
print("=" * 60)
print("1.2 Численное вычисление свёртки двух прямоугольников")
print("=" * 60)

# Графики s1(-tau) и s1(t - tau) для t = -1, 0, 2
tau = np.linspace(-5, 5, 2001)

plt.figure()
plt.plot(tau, s1(-tau), 'b', lw=2, label=r'$s_1(-\tau)$')
for t_val, color in zip([-1, 0, 2], ['r', 'g', 'm']):
    plt.plot(tau, s1(t_val - tau), color=color, lw=2,
             label=rf'$s_1(t-\tau)$, t={t_val}')
plt.grid(True)
plt.xlabel(r'$\tau$')
plt.ylabel('Амплитуда')
plt.title(r'Функции $s_1(-\tau)$ и $s_1(t-\tau)$')
plt.legend()
plt.tight_layout()
plt.savefig('1_2_s1_shifted.png', dpi=150, bbox_inches='tight')
plt.close()

# Произведение s2(tau)*s1(t-tau) для t = -1, 0, 2
plt.figure()
for t_val, color in zip([-1, 0, 2], ['r', 'g', 'm']):
    prod = s2_rect(tau) * s1(t_val - tau)
    plt.plot(tau, prod, color=color, lw=2,
             label=rf'$s_2(\tau)s_1(t-\tau)$, t={t_val}')
plt.grid(True)
plt.xlabel(r'$\tau$')
plt.ylabel('Произведение')
plt.title('Произведение подынтегральных функций')
plt.legend()
plt.tight_layout()
plt.savefig('1_2_product.png', dpi=150, bbox_inches='tight')
plt.close()

# Интеграл свёртки для конкретных t
"""
def conv_numeric(t, f1, f2, a=-5, b=5):
    #(f2 * f1)(t) = int f2(tau) f1(t-tau) dtau.   
    integrand = lambda x: f2(x) * f1(t - x)
    val, _ = integrate.quad(integrand, a, b, limit=200)
    return val
"""
def conv_numeric(t, f1, f2, a=-5, b=5):
    """Численное вычисление (f2 * f1)(t) с разбиением в точках разрыва."""
    integrand = lambda x: f2(x) * f1(t - x)
    pts = sorted({p for p in [0, 1, 2, 4, t, t-1, t-2, t-4]
                  if a < p < b})
    val, _ = integrate.quad(integrand, a, b, points=pts, limit=200)
    return val

print("\nЗначения интеграла свёртки для отдельных t:")
for t_val in [0, 0.2, 1]:
    print(f"  t = {t_val:4.1f}:  {conv_numeric(t_val, s1, s2_rect):.4f}")

# Свёртка на интервале (-1, 4) с шагом 0.05
t_vals = np.arange(-1, 4 + 1e-9, 0.05)
conv_rect = np.array([conv_numeric(t, s1, s2_rect) for t in t_vals])

plt.figure()
plt.plot(t_vals, conv_rect, 'b', lw=2)
plt.grid(True)
plt.xlabel('t, с')
plt.ylabel('Свёртка')
plt.title('Свёртка двух прямоугольных импульсов (численно)')
plt.tight_layout()
plt.savefig('1_2_conv_rect.png', dpi=150, bbox_inches='tight')
plt.close()

# Аналитическая проверка: свёртка прямоугольников 1 и 2 -> трапеция
def conv_rect_analytic(t):
    """Аналитическая свёртка rect[0,1] * rect[0,2] -> трапеция."""
    return np.where((t >= 0) & (t < 1), t,
           np.where((t >= 1) & (t <= 2), 1.0,
           np.where((t > 2) & (t <= 3), 3.0 - t, 0.0)))

plt.figure()
plt.plot(t_vals, conv_rect, 'b--', lw=2, label='численно')
plt.plot(t_vals, conv_rect_analytic(t_vals), 'r:', lw=2, label='аналитически')
plt.grid(True)
plt.xlabel('t, с')
plt.ylabel('Свёртка')
plt.title('Сравнение численной и аналитической свёртки')
plt.legend()
plt.tight_layout()
plt.savefig('1_2_conv_compare.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# 1.3 Свёртка прямоугольного сигнала и гармонического колебания
# ============================================================
print("\n" + "=" * 60)
print("1.3 Свёртка прямоугольника и гармонического колебания")
print("=" * 60)

t_vals_13 = np.arange(-1, 8 + 1e-9, 0.05)
conv_harm = np.array([conv_numeric(t, s1, s2_harm) for t in t_vals_13])
print("\nЗначения свёртки s1 * s2_harm для отдельных t:")
for t_val in [0.5, 1.0, 2.0, 4.0]:
    print(f"  t = {t_val:4.1f}:  {conv_numeric(t_val, s1, s2_harm):+.4f}")
plt.figure()
plt.plot(t_vals_13, conv_harm, 'b', lw=2)
plt.grid(True)
plt.xlabel('t, с')
plt.ylabel('Свёртка')
plt.title('Свёртка прямоугольного импульса и гармонического колебания')
plt.tight_layout()
plt.savefig('1_3_conv_harm.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# 1.4 Связь свёртки и преобразования Фурье
# ============================================================
print("\n" + "=" * 60)
print("1.4 Связь свёртки и преобразования Фурье")
print("=" * 60)

def fourier_numeric(f, omega, t_min=-5, t_max=10):
    """Численное вычисление преобразования Фурье F(jw) = int f(t) e^{-j w t} dt."""
    re = integrate.quad(lambda t: f(t) * np.cos(omega * t), t_min, t_max, limit=200)[0]
    im = integrate.quad(lambda t: -f(t) * np.sin(omega * t), t_min, t_max, limit=200)[0]
    return re + 1j * im

omegas = np.linspace(-20, 20, 201)

S1 = np.array([fourier_numeric(s1, w) for w in omegas])
S2 = np.array([fourier_numeric(s2_rect, w) for w in omegas])

# Преобразование Фурье свёртки
conv_rect_f = lambda t: conv_rect_analytic(t)  # используем аналитику для скорости
S_conv = np.array([fourier_numeric(conv_rect_f, w, -5, 10) for w in omegas])

# Сравнение: ПФ(свёртка) vs S1*S2
plt.figure()
plt.plot(omegas, np.abs(S_conv), 'b', lw=2, label=r'$|F\{s_1*s_2\}(j\omega)|$')
plt.plot(omegas, np.abs(S1 * S2), 'r--', lw=2, label=r'$|S_1(j\omega)S_2(j\omega)|$')
plt.grid(True)
plt.xlabel(r'$\omega$, рад/с')
plt.ylabel('Модуль')
plt.title('Теорема о свёртке: ПФ(свёртки) = произведение ПФ')
plt.legend()
plt.tight_layout()
plt.savefig('1_4_conv_theorem_mag.png', dpi=150, bbox_inches='tight')
plt.close()

plt.figure()
plt.plot(omegas, np.angle(S_conv), 'b', lw=2, label=r'$\arg F\{s_1*s_2\}$')
plt.plot(omegas, np.angle(S1 * S2), 'r--', lw=2, label=r'$\arg[S_1 S_2]$')
plt.grid(True)
plt.xlabel(r'$\omega$, рад/с')
plt.ylabel('Фаза, рад')
plt.title('Фазовые характеристики: ПФ свёртки и произведение ПФ')
plt.legend()
plt.tight_layout()
plt.savefig('1_4_conv_theorem_phase.png', dpi=150, bbox_inches='tight')
plt.close()

# Количественная оценка расхождения
mask = np.abs(S1 * S2) > 1e-3
err = np.max(np.abs(S_conv[mask] - (S1 * S2)[mask]) / np.abs((S1 * S2)[mask]))
print(f"\nМаксимальная относительная ошибка |F{{s1*s2}} - S1*S2| / |S1*S2|: {err:.2e}")
print("Теорема о свёртке подтверждена численно.")