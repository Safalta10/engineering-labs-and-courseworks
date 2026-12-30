"""

          Ch 3.4-3.7 / Practical 6: 3D transformations and projection.
"""

import math
import numpy as np


def translate3(tx, ty, tz):
    return np.array([[1, 0, 0, tx], [0, 1, 0, ty],
                     [0, 0, 1, tz], [0, 0, 0, 1]], dtype=float)


def scale3(sx, sy, sz):
    return np.diag([sx, sy, sz, 1.0])


def rotate_x(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])


def rotate_y(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def rotate_z(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def apply3(matrix, points):
    pts = np.asarray(points, dtype=float)
    hom = np.hstack([pts, np.ones((len(pts), 1))])
    return (hom @ matrix.T)[:, :3]


def parallel_projection(points, direction=(0, 0, -1)):
    """Project along `direction` onto the z = 0 plane (orthographic when along z)."""
    dx, dy, dz = direction
    if dz == 0:
        raise ValueError("Projection direction must have a non-zero z component.")
    pts = np.asarray(points, dtype=float)
    t = -pts[:, 2] / dz
    return np.column_stack([pts[:, 0] + t * dx, pts[:, 1] + t * dy])


def perspective_projection(points, d=8.0):
    """Perspective projection from the viewer at (0, 0, d) onto z = 0."""
    pts = np.asarray(points, dtype=float)
    factor = d / (d - pts[:, 2])
    return np.column_stack([pts[:, 0] * factor, pts[:, 1] * factor])


if __name__ == "__main__":
    cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    M = translate3(2, 0, 0) @ rotate_z(30) @ scale3(2, 2, 2)
    transformed = apply3(M, cube)
    print("Unit cube after translate(2,0,0) @ rotate_z(30) @ scale(2,2,2):\n",
          np.round(transformed, 4))
    print("\nParallel (orthographic) projection onto z=0:\n",
          np.round(parallel_projection(cube), 4))
    print("\nPerspective projection (viewer at z=8):\n",
          np.round(perspective_projection(cube, d=8.0), 4))
