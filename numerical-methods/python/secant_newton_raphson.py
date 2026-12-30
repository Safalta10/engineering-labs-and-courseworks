"""

          (Secant method and Newton-Raphson method).
"""

def f(x):
    return x**3 - x - 2


def df(x):
    return 3 * x**2 - 1


def newton_raphson(func, dfunc, x0, tol=1e-6, max_iter=30):
    """Open-ended method: x_new = x - f(x)/f'(x)."""
    rows = []
    x = x0
    for i in range(1, max_iter + 1):
        fx = func(x)
        dx = dfunc(x)
        if dx == 0:
            raise ZeroDivisionError("Derivative became zero.")
        x_new = x - fx / dx
        rows.append((i, x, fx, x_new, abs(x_new - x)))
        if abs(x_new - x) < tol:
            return x_new, rows
        x = x_new
    return x, rows


def secant(func, x0, x1, tol=1e-6, max_iter=30):
    """Open-ended method using two estimates instead of a derivative."""
    rows = []
    for i in range(1, max_iter + 1):
        f0, f1 = func(x0), func(x1)
        if f1 == f0:
            raise ZeroDivisionError("Denominator became zero.")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        rows.append((i, x0, x1, x2, abs(x2 - x1)))
        if abs(x2 - x1) < tol:
            return x2, rows
        x0, x1 = x1, x2
    return x1, rows


if __name__ == "__main__":
    print("Newton-Raphson for f(x) = x^3 - x - 2, x0 = 1.5")
    nr_root, nr_rows = newton_raphson(f, df, 1.5)
    print(f"{'Iter':>4} {'x':>12} {'f(x)':>14} {'x_new':>12} {'|dx|':>12}")
    for i, x, fx, x_new, dx in nr_rows:
        print(f"{i:>4} {x:>12.6f} {fx:>14.6e} {x_new:>12.6f} {dx:>12.6e}")
    print(f"Root = {nr_root:.8f} in {len(nr_rows)} iterations\n")

    print("Secant method for f(x) = x^3 - x - 2, x0 = 1, x1 = 2")
    sec_root, sec_rows = secant(f, 1.0, 2.0)
    print(f"{'Iter':>4} {'x0':>12} {'x1':>12} {'x2':>12} {'|dx|':>12}")
    for i, x0, x1, x2, dx in sec_rows:
        print(f"{i:>4} {x0:>12.6f} {x1:>12.6f} {x2:>12.6f} {dx:>12.6e}")
    print(f"Root = {sec_root:.8f} in {len(sec_rows)} iterations")
