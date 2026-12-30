"""

          (Shooting method and finite difference method for two-point BVP).

Example BVP: y'' = y, y(0) = 0, y(1) = 1. Exact solution: y(x) = sinh(x)/sinh(1).
"""

import math


def rk4_step(x, y, h, deriv):
    """One RK4 step for the 2-variable IVP state y = [y, y']."""
    k1 = deriv(x, y)
    k2 = deriv(x + h / 2, [y[i] + h * k1[i] / 2 for i in range(2)])
    k3 = deriv(x + h / 2, [y[i] + h * k2[i] / 2 for i in range(2)])
    k4 = deriv(x + h, [y[i] + h * k3[i] for i in range(2)])
    return [y[i] + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(2)]


def shoot(slope, h=0.01):
    """Solve y''=y, y(0)=0, y'(0)=slope and return y(1)."""
    deriv = lambda x, y: [y[1], y[0]]
    y = [0.0, slope]
    x = 0.0
    for _ in range(int(round(1.0 / h))):
        y = rk4_step(x, y, h, deriv)
        x += h
    return y[0]


def shooting_method(target=1.0, tol=1e-8):
    """Secant iteration on the unknown initial slope so that y(1) = target."""
    m0, m1 = 0.0, 2.0
    f0, f1 = shoot(m0) - target, shoot(m1) - target
    for _ in range(30):
        m2 = m1 - f1 * (m1 - m0) / (f1 - f0)
        if abs(m2 - m1) < tol:
            return m2
        m0, f0 = m1, f1
        m1, f1 = m2, shoot(m2) - target
    return m1


def thomas(a, b, c, d):
    """Thomas algorithm for a tridiagonal linear system (pure Python)."""
    n = len(d)
    cp, dp = [0.0] * n, [0.0] * n
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def finite_difference_bvp(n=10):
    """Central difference for y''=y: (y[i-1] - 2y[i] + y[i+1])/h^2 = y[i]."""
    h = 1.0 / n
    size = n - 1  # interior points x_1 ... x_{n-1}; y_0=0, y_n=1
    a = [-1.0 / h**2] * size
    b = [2.0 / h**2 + 1.0] * size
    c = [-1.0 / h**2] * size
    d = [0.0] * size
    d[-1] += 1.0 / h**2  # contribution of boundary value y(1)=1
    interior = thomas(a, b, c, d)
    return [0.0] + interior + [1.0]


if __name__ == "__main__":
    exact = lambda x: math.sinh(x) / math.sinh(1.0)
    slope = shooting_method()
    n = 10
    h = 1.0 / n
    deriv = lambda x, y: [y[1], y[0]]
    y = [0.0, slope]
    shooting_values = [0.0]
    for i in range(n):
        y = rk4_step(i * h, y, h, deriv)
        shooting_values.append(y[0])
    fd_values = finite_difference_bvp(n)

    print(f"BVP y'' = y, y(0)=0, y(1)=1 | shooting slope y'(0) = {slope:.10f}")
    print(f"{'x':>6} {'Shooting':>12} {'Finite diff':>12} {'Exact':>12} {'FD error':>12}")
    for i in range(n + 1):
        x = i * h
        ex = exact(x)
        print(
            f"{x:>6.2f} {shooting_values[i]:>12.8f} {fd_values[i]:>12.8f} "
            f"{ex:>12.8f} {abs(fd_values[i] - ex):>12.3e}"
        )
