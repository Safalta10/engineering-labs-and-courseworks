"""

Run with --plot to show a graph (requires matplotlib).
"""

import sys


def f(x):
    """Example non-linear equation: x^3 - x - 2 = 0 (root near 1.521)."""
    return x**3 - x - 2


def bisection(func, a, b, tol=1e-6, max_iter=50):
    """Bisection method: repeatedly halve a bracket [a, b] where f(a)*f(b) < 0."""
    fa, fb = func(a), func(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")

    rows = []
    for i in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = func(c)
        rows.append((i, a, b, c, fc, (b - a) / 2.0))
        if abs(fc) < tol or (b - a) / 2.0 < tol:
            return c, rows
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return (a + b) / 2.0, rows


if __name__ == "__main__":
    root, table = bisection(f, 1.0, 2.0)
    print("Bisection method for f(x) = x^3 - x - 2 on [1, 2]")
    print(f"{'Iter':>4} {'a':>12} {'b':>12} {'c':>12} {'f(c)':>14} {'Error bound':>13}")
    for i, a, b, c, fc, err in table:
        print(f"{i:>4} {a:>12.6f} {b:>12.6f} {c:>12.6f} {fc:>14.6e} {err:>13.6e}")
    print(f"\nApproximate root = {root:.8f}, f(root) = {f(root):.2e}, iterations = {len(table)}")

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        import numpy as np
        xs = np.linspace(1, 2, 200)
        plt.plot(xs, f(xs), label="f(x) = x^3 - x - 2")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.axvline(root, color="red", linestyle="--", label=f"root ~ {root:.6f}")
        plt.xlabel("x")
        plt.ylabel("f(x)")
        plt.title("Bisection method")
        plt.legend()
        plt.grid(True)
        plt.show()
