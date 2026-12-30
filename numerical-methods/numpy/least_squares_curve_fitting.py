"""

          (Least squares linear, exponential and polynomial curve fitting).
"""

import numpy as np


def linear_fit(x, y):
    """Least-squares straight line y = a + b*x using the normal equations."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    A = np.array([[len(x), np.sum(x)], [np.sum(x), np.sum(x**2)]])
    rhs = np.array([np.sum(y), np.sum(x * y)])
    a, b = np.linalg.solve(A, rhs)
    return a, b


def exponential_fit(x, y):
    """Least-squares y = a*exp(b*x) by linearizing: ln(y) = ln(a) + b*x."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.any(y <= 0):
        raise ValueError("Exponential fit requires positive y values.")
    ln_a, b = linear_fit(x, np.log(y))
    return np.exp(ln_a), b


def polynomial_fit(x, y, degree=2):
    """Least-squares polynomial of given degree (returns descending coefficients)."""
    return np.polyfit(x, y, degree)


if __name__ == "__main__":
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    y_lin = 1.0 + 2.0 * x
    a, b = linear_fit(x, y_lin)
    print("Linear fit y = a + b*x for y = 1 + 2x")
    print(f"  a = {a:.8f}, b = {b:.8f}\n")

    y_exp = 2.0 * np.exp(0.5 * x)
    ae, be = exponential_fit(x, y_exp)
    print("Exponential fit y = a*exp(b*x) for y = 2*exp(0.5x)")
    print(f"  a = {ae:.8f}, b = {be:.8f}\n")

    y_quad = 1.0 - 0.5 * x + 0.25 * x**2
    coeffs = polynomial_fit(x, y_quad, degree=2)
    print("Quadratic fit y = c2*x^2 + c1*x + c0 for y = 1 - 0.5x + 0.25x^2")
    print("  coefficients =", np.round(coeffs, 8))
    print("  predicted    =", np.round(np.polyval(coeffs, x), 6))
