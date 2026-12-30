"""

          (Gauss-Jordan, Gauss elimination with partial pivoting, matrix inverse).
"""

import numpy as np


def gauss_jordan(A, b):
    """Solve Ax=b by reducing the augmented matrix to reduced row echelon form."""
    M = np.hstack([A.astype(float), np.asarray(b, dtype=float).reshape(-1, 1)])
    n = len(b)
    for col in range(n):
        pivot = np.argmax(np.abs(M[col:, col])) + col  # partial pivoting
        M[[col, pivot]] = M[[pivot, col]]
        M[col] /= M[col, col]
        for row in range(n):
            if row != col:
                M[row] -= M[row, col] * M[col]
    return M[:, -1]


def gauss_jordan_inverse(A):
    """Find A^-1 by augmenting A with the identity matrix."""
    A = A.astype(float)
    n = A.shape[0]
    M = np.hstack([A, np.eye(n)])
    for col in range(n):
        pivot = np.argmax(np.abs(M[col:, col])) + col
        M[[col, pivot]] = M[[pivot, col]]
        M[col] /= M[col, col]
        for row in range(n):
            if row != col:
                M[row] -= M[row, col] * M[col]
    return M[:, n:]


def gauss_elimination_partial_pivot(A, b):
    """Forward elimination with partial pivoting, then back substitution."""
    M = np.hstack([A.astype(float), np.asarray(b, dtype=float).reshape(-1, 1)])
    n = len(b)
    for col in range(n - 1):
        pivot = np.argmax(np.abs(M[col:, col])) + col
        M[[col, pivot]] = M[[pivot, col]]
        for row in range(col + 1, n):
            factor = M[row, col] / M[col, col]
            M[row, col:] -= factor * M[col, col:]
    x = np.zeros(n)
    for row in range(n - 1, -1, -1):
        x[row] = (M[row, -1] - M[row, row + 1:n] @ x[row + 1:]) / M[row, row]
    return x


if __name__ == "__main__":
    A = np.array([[2.0, 1.0, -1.0],
                  [-3.0, -1.0, 2.0],
                  [-2.0, 1.0, 2.0]])
    b = np.array([8.0, -11.0, -3.0])

    x_gj = gauss_jordan(A, b)
    x_ge = gauss_elimination_partial_pivot(A, b)
    A_inv = gauss_jordan_inverse(A)

    print("A =\n", A, "\nb =", b)
    print("\nGauss-Jordan solution       :", np.round(x_gj, 8))
    print("Gauss elimination (pivoting):", np.round(x_ge, 8))
    print("numpy.linalg.solve check    :", np.round(np.linalg.solve(A, b), 8))
    print("\nInverse of A (Gauss-Jordan) =\n", np.round(A_inv, 6))
    print("A @ A^-1 (should be identity) =\n", np.round(A @ A_inv, 10))
