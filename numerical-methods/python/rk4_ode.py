"""

          (RK4 for first-order ODE and RK4 for a system / second-order ODE).
"""

import math
import sys


def rk4_system(derivatives, x0, y0, h, x_end):
    """

    Classical fourth-order Runge-Kutta for a system of first-order ODEs.
    y0 is a list/tuple of initial values; derivatives(x, y) returns a list of dy/dx.
    """

    x, y = x0, list(y0)
    rows = [(x, list(y))]
    steps = int(round((x_end - x0) / h))
    for _ in range(steps):
        k1 = derivatives(x, y)
        k2 = derivatives(x + h / 2, [y[i] + h * k1[i] / 2 for i in range(len(y))])
        k3 = derivatives(x + h / 2, [y[i] + h * k2[i] / 2 for i in range(len(y))])
        k4 = derivatives(x + h, [y[i] + h * k3[i] for i in range(len(y))])
        y = [y[i] + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(len(y))]
        x += h
        rows.append((x, list(y)))
    return rows


if __name__ == "__main__":
    # 1) First-order ODE: dy/dx = x + y, y(0) = 1, exact y = 2e^x - x - 1
    rows = rk4_system(lambda x, y: [x + y[0]], 0.0, [1.0], 0.1, 1.0)
    print("RK4 for dy/dx = x + y, y(0) = 1")
    print(f"{'x':>6} {'y(RK4)':>12} {'y(exact)':>12} {'|error|':>12}")
    for x, y in rows:
        exact = 2 * math.exp(x) - x - 1
        print(f"{x:>6.2f} {y[0]:>12.8f} {exact:>12.8f} {abs(y[0] - exact):>12.3e}")

    # 2) Second-order ODE: y'' = -y, y(0)=0, y'(0)=1 -> y1=y, y2=y'
    def harmonic(x, y):
        return [y[1], -y[0]]

    rows2 = rk4_system(harmonic, 0.0, [0.0, 1.0], 0.1, 1.0)
    print("\nRK4 for y'' = -y (as a system), y(0)=0, y'(0)=1")
    print(f"{'x':>6} {'y(RK4)':>12} {'sin(x)':>12} {'|error|':>12}")
    for x, y in rows2:
        print(f"{x:>6.2f} {y[0]:>12.8f} {math.sin(x):>12.8f} {abs(y[0] - math.sin(x)):>12.3e}")

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        xs = [r[0] for r in rows]
        ys = [r[1][0] for r in rows]
        plt.plot(xs, ys, "o-", label="RK4")
        plt.plot(xs, [2 * math.exp(x) - x - 1 for x in xs], "--", label="Exact")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("RK4 for dy/dx = x + y")
        plt.legend()
        plt.grid(True)
        plt.show()
