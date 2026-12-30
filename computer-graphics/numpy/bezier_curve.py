"""

          Ch 4.1: Parametric cubic curves and Bezier curves.
"""

import math
import numpy as np


def bezier_points(control, samples=21):
    """Evaluate a Bezier curve of any degree using Bernstein polynomials."""
    P = np.asarray(control, dtype=float)
    n = len(P) - 1
    t = np.linspace(0, 1, samples)
    curve = np.zeros((samples, P.shape[1]))
    for k in range(n + 1):
        coefficient = math.comb(n, k)
        curve += coefficient * (t ** k)[:, None] * ((1 - t) ** (n - k))[:, None] * P[k]
    return curve


def cubic_bezier_matrix(P0, P1, P2, P3, samples=21):
    """Cubic Bezier via the standard 4x4 basis matrix B."""
    t = np.linspace(0, 1, samples)
    T = np.column_stack([t**3, t**2, t, np.ones_like(t)])
    B = np.array([[-1, 3, -3, 1], [3, -6, 3, 0], [-3, 3, 0, 0], [0, 0, 0, 1]], dtype=float)
    G = np.array([P0, P1, P2, P3], dtype=float)
    return T @ B @ G


if __name__ == "__main__":
    P0, P1, P2, P3 = (0, 0), (2, 6), (6, 6), (8, 0)
    curve = bezier_points([P0, P1, P2, P3], samples=11)
    curve_matrix = cubic_bezier_matrix(P0, P1, P2, P3, samples=11)
    print("Control points:", P0, P1, P2, P3)
    print("\nSampled cubic Bezier points (Bernstein):\n", np.round(curve, 3))
    print("\nMax difference vs basis-matrix method:", np.max(np.abs(curve - curve_matrix)))
