"""

          (Jacobi's method and Gauss-Seidel method).
"""

import numpy as np


def jacobi(A, b, tol=1e-6, max_iter=100):
    """Iterative solver: every new x uses only values from the previous iteration."""
    A, b = A.astype(float), np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    rows = []
    for k in range(1, max_iter + 1):
        x_new = np.array([
            (b[i] - np.dot(A[i, :], x) + A[i, i] * x[i]) / A[i, i]
            for i in range(n)
        ])
        err = np.linalg.norm(x_new - x, np.inf)
        rows.append((k, x_new.copy(), err))
        if err < tol:
            return x_new, rows
        x = x_new
    return x, rows


def gauss_seidel(A, b, tol=1e-6, max_iter=100):
    """Iterative solver: uses newly computed values immediately within the same sweep."""
    A, b = A.astype(float), np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    rows = []
    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            x[i] = (b[i] - np.dot(A[i, :], x) + A[i, i] * x[i]) / A[i, i]
        err = np.linalg.norm(x - x_old, np.inf)
        rows.append((k, x.copy(), err))
        if err < tol:
            return x, rows
    return x, rows


if __name__ == "__main__":
    # Diagonally dominant system (converges for both iterative methods)
    A = np.array([[10.0, -1.0, 2.0],
                  [-1.0, 11.0, -1.0],
                  [2.0, -1.0, 10.0]])
    b = np.array([6.0, 25.0, -11.0])

    x_j, rows_j = jacobi(A, b)
    x_gs, rows_gs = gauss_seidel(A, b)

    print("Jacobi iterations:")
    for k, x, err in rows_j[:6]:
        print(f"  {k:>2}: x = {np.round(x, 6)}, ||dx|| = {err:.3e}")
    print(f"  ... converged in {len(rows_j)} iterations: {np.round(x_j, 8)}")

    print("\nGauss-Seidel iterations:")
    for k, x, err in rows_gs[:6]:
        print(f"  {k:>2}: x = {np.round(x, 6)}, ||dx|| = {err:.3e}")
    print(f"  ... converged in {len(rows_gs)} iterations: {np.round(x_gs, 8)}")
    print("\nDirect solve check:", np.round(np.linalg.solve(A, b), 8))
