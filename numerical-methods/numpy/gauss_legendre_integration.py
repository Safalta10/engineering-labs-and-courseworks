"""

          (Gauss-Legendre integration up to the 3-point formula).
"""

import numpy as np

# Nodes and weights on [-1, 1]
GL2_NODES = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)])
GL2_WEIGHTS = np.array([1.0, 1.0])
GL3_NODES = np.array([-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)])
GL3_WEIGHTS = np.array([5 / 9, 8 / 9, 5 / 9])


def gauss_legendre(func, a, b, points=3):
    """Integrate func over [a, b] using the 2-point or 3-point Gauss-Legendre rule."""
    if points == 2:
        nodes, weights = GL2_NODES, GL2_WEIGHTS
    elif points == 3:
        nodes, weights = GL3_NODES, GL3_WEIGHTS
    else:
        raise ValueError("Only 2-point and 3-point formulas are implemented here.")
    # Map [-1, 1] -> [a, b]: x = ((b-a)/2)*t + (a+b)/2, dx = ((b-a)/2) dt
    mapped = (b - a) / 2 * nodes + (a + b) / 2
    return (b - a) / 2 * float(np.dot(weights, func(mapped)))


if __name__ == "__main__":
    f = np.exp
    a, b = 0.0, 1.0
    exact = np.e - 1.0
    print("Integral of exp(x) from 0 to 1 (exact = e - 1 = %.10f)" % exact)
    for pts in (2, 3):
        approx = gauss_legendre(f, a, b, points=pts)
        print(f"  {pts}-point Gauss-Legendre: {approx:.10f}  (error {abs(approx - exact):.3e})")
    nodes, weights = np.polynomial.legendre.leggauss(3)
    print("\nNumPy leggauss(3) nodes:", np.round(nodes, 8), "weights:", np.round(weights, 8))
