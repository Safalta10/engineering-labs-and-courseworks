"""

          (System of non-linear equations using Newton-Raphson method).
"""

import numpy as np


def F(v):
    """Example system: x^2 + y^2 - 4 = 0, x*y - 1 = 0."""
    x, y = v
    return np.array([x**2 + y**2 - 4.0, x * y - 1.0])


def numerical_jacobian(func, v, h=1e-6):
    """Finite-difference approximation of the Jacobian matrix."""
    n = len(v)
    J = np.zeros((n, n))
    for j in range(n):
        step = np.zeros(n)
        step[j] = h
        J[:, j] = (func(v + step) - func(v - step)) / (2 * h)
    return J


def newton_system(func, v0, tol=1e-8, max_iter=30):
    """Solve F(v)=0 using v_{k+1} = v_k - J(v_k)^-1 F(v_k)."""
    v = np.asarray(v0, dtype=float)
    for k in range(1, max_iter + 1):
        fv = func(v)
        J = numerical_jacobian(func, v)
        delta = np.linalg.solve(J, -fv)
        v_new = v + delta
        print(f"Iter {k:>2}: v = {np.round(v_new, 8)}, ||F|| = {np.linalg.norm(func(v_new)):.3e}")
        if np.linalg.norm(v_new - v, np.inf) < tol:
            return v_new, k
        v = v_new
    return v, max_iter


if __name__ == "__main__":
    print("Newton-Raphson system: x^2 + y^2 = 4, x*y = 1, initial guess (1.5, 0.7)")
    root, iterations = newton_system(F, [1.5, 0.7])
    print(f"\nSolution: x = {root[0]:.8f}, y = {root[1]:.8f} in {iterations} iterations")
    print("Residual F(root) =", np.round(F(root), 12))
