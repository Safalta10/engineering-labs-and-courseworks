"""

          Ch 3.1-3.3 / Practical 5: 2D transformations and composite transforms.
"""

import math
import numpy as np


def to_homogeneous(points):
    """Convert Nx2 points to Nx3 homogeneous coordinates."""
    pts = np.asarray(points, dtype=float)
    return np.hstack([pts, np.ones((len(pts), 1))])


def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=float)


def rotation(angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def scaling(sx, sy):
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=float)


def reflection(axis="x"):
    if axis == "x":
        return np.diag([1.0, -1.0, 1.0])
    if axis == "y":
        return np.diag([-1.0, 1.0, 1.0])
    if axis == "origin":
        return np.diag([-1.0, -1.0, 1.0])
    raise ValueError("axis must be 'x', 'y' or 'origin'")


def shear(shx=0.0, shy=0.0):
    return np.array([[1, shx, 0], [shy, 1, 0], [0, 0, 1]], dtype=float)


def apply(matrix, points):
    """Transform Nx2 points; result is Nx2 Cartesian coordinates."""
    return (to_homogeneous(points) @ matrix.T)[:, :2]


if __name__ == "__main__":
    triangle = np.array([[1.0, 1.0], [4.0, 1.0], [2.0, 3.0]])
    print("Original triangle:\n", triangle)
    for name, M in [
        ("Translate (2, 3)", translation(2, 3)),
        ("Rotate 90 deg", rotation(90)),
        ("Scale (2, 0.5)", scaling(2, 0.5)),
        ("Reflect about x-axis", reflection("x")),
        ("Shear x = 1", shear(shx=1)),
    ]:
        print(f"\n{name}:\n", np.round(apply(M, triangle), 4))

    # Composite: rotate about a pivot point (2,2), then translate back
    pivot = translation(2, 2) @ rotation(90) @ translation(-2, -2)
    print("\nComposite rotation 90 deg about pivot (2, 2):\n", np.round(apply(pivot, triangle), 4))

    # Window-to-viewport mapping
    xw_min, xw_max, yw_min, yw_max = 0, 10, 0, 10
    xv_min, xv_max, yv_min, yv_max = 100, 500, 100, 300
    sx = (xv_max - xv_min) / (xw_max - xw_min)
    sy = (yv_max - yv_min) / (yw_max - yw_min)
    W2V = translation(xv_min, yv_min) @ scaling(sx, sy) @ translation(-xw_min, -yw_min)
    print("\nWindow (0..10, 0..10) -> viewport (100..500, 100..300):\n",
          np.round(apply(W2V, [[0, 0], [10, 10]]), 4))
