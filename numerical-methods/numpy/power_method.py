"""

          (Largest and smallest eigenvalues/eigenvectors using the power method).
"""

import numpy as np


def power_method(A, tol=1e-8, max_iter=100):
    """Dominant eigenvalue by repeated multiplication and normalization."""
    n = A.shape[0]
    v = np.ones(n) / np.sqrt(n)
    for k in range(1, max_iter + 1):
        w = A @ v
        v_new = w / np.linalg.norm(w)
        eigenvalue = float(v_new @ (A @ v_new))  # Rayleigh quotient
        if np.linalg.norm(v_new - v, np.inf) < tol:
            return eigenvalue, v_new, k
        v = v_new
    return eigenvalue, v, max_iter


def inverse_power_method(A, tol=1e-8, max_iter=100):
    """Smallest-magnitude eigenvalue by applying the power method to A^-1."""
    n = A.shape[0]
    v = np.ones(n) / np.sqrt(n)
    for k in range(1, max_iter + 1):
        w = np.linalg.solve(A, v)
        v_new = w / np.linalg.norm(w)
        if np.linalg.norm(v_new - v, np.inf) < tol:
            eigenvalue = float(v_new @ (A @ v_new))
            return eigenvalue, v_new, k
        v = v_new
    eigenvalue = float(v @ (A @ v))
    return eigenvalue, v, max_iter


if __name__ == "__main__":
    A = np.array([[2.0, 1.0, 0.0],
                  [1.0, 3.0, 1.0],
                  [0.0, 1.0, 2.0]])

    largest, v_max, k1 = power_method(A)
    smallest, v_min, k2 = inverse_power_method(A)

    print("A =\n", A)
    print(f"\nLargest eigenvalue  ~ {largest:.8f} after {k1} iterations")
    print("  eigenvector       ~", np.round(v_max, 6))
    print(f"\nSmallest eigenvalue ~ {smallest:.8f} after {k2} iterations")
    print("  eigenvector       ~", np.round(v_min, 6))
    print("\nnumpy.linalg.eigvals check:", np.round(np.linalg.eigvals(A), 8))
