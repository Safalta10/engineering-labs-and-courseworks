"""

          (Newton's forward difference, Lagrange interpolation, cubic spline interpolation).
"""

import numpy as np


def forward_difference_table(y):
    """Build the forward difference table; row k holds the k-th differences."""
    table = [list(map(float, y))]
    while len(table[-1]) > 1:
        prev = table[-1]
        table.append([prev[i + 1] - prev[i] for i in range(len(prev) - 1)])
    return table


def newton_forward(x, y, xp):
    """Newton's forward difference interpolation for equally spaced x."""
    h = x[1] - x[0]
    u = (xp - x[0]) / h
    table = forward_difference_table(y)
    result = table[0][0]
    coefficient = 1.0
    for k in range(1, len(x)):
        coefficient *= (u - (k - 1)) / k  # binomial coefficient C(u, k)
        result += coefficient * table[k][0]
    return result


def lagrange(x, y, xp):
    """Lagrange interpolation for equally or unequally spaced x."""
    total = 0.0
    for i in range(len(x)):
        term = y[i]
        for j in range(len(x)):
            if i != j:
                term *= (xp - x[j]) / (x[i] - x[j])
        total += term
    return total


def natural_cubic_spline(x, y, xp):
    """Natural cubic spline (M_0 = M_n = 0) evaluated at xp."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x) - 1
    h = np.diff(x)
    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[0, 0] = 1.0   # natural spline: M_0 = 0
    A[n, n] = 1.0   # natural spline: M_n = 0
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, rhs)  # second derivatives at knots

    i = np.searchsorted(x, xp) - 1
    i = min(max(i, 0), n - 1)
    hi = h[i]
    return (
        M[i] * (x[i + 1] - xp) ** 3 / (6 * hi)
        + M[i + 1] * (xp - x[i]) ** 3 / (6 * hi)
        + (y[i] - M[i] * hi**2 / 6) * (x[i + 1] - xp) / hi
        + (y[i + 1] - M[i + 1] * hi**2 / 6) * (xp - x[i]) / hi
    )


if __name__ == "__main__":
    # Sample equally spaced data from y = sin(x)
    x = np.linspace(0, np.pi / 2, 5)
    y = np.sin(x)
    xp = 0.7
    exact = np.sin(xp)

    print("Forward difference table for sin(x):")
    for row in forward_difference_table(y):
        print(" ", np.round(row, 6))
    print(f"\nInterpolate sin({xp}) from 5 equally spaced points (exact = {exact:.8f}):")
    print(f"  Newton forward : {newton_forward(x, y, xp):.8f}  (error {abs(newton_forward(x, y, xp) - exact):.2e})")
    print(f"  Lagrange       : {lagrange(x, y, xp):.8f}  (error {abs(lagrange(x, y, xp) - exact):.2e})")
    print(f"  Cubic spline   : {natural_cubic_spline(x, y, xp):.8f}  (error {abs(natural_cubic_spline(x, y, xp) - exact):.2e})")
