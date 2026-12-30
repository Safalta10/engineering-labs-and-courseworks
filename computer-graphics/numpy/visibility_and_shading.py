"""

          Ch 5-6 / Practical 7: Viewing and shading a 3D object (Z-buffer,
          ambient/diffuse/specular reflections and Gouraud shading).
"""

import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def surface_normal(v0, v1, v2):
    """Outward normal of a triangle from counter-clockwise vertex order."""
    return normalize(np.cross(np.asarray(v1) - v0, np.asarray(v2) - v0))


def phong_intensity(normal, light_dir, view_dir, ambient=0.2, diffuse=0.6,
                    specular=0.4, shininess=16):
    """Ambient + diffuse + specular (Phong) illumination, returned in [0, 1]."""
    n, l, v = normalize(normal), normalize(light_dir), normalize(view_dir)
    diff = max(float(np.dot(n, l)), 0.0)
    reflect = 2 * np.dot(n, l) * n - l
    spec = max(float(np.dot(v, reflect)), 0.0) ** shininess
    return float(np.clip(ambient + diffuse * diff + specular * spec, 0, 1))


def z_buffer_rasterize(triangles, width=40, height=20, light=(1, 1, 1), view=(0, 0, 1)):
    """

    Orthographic z-buffer rasterizer in normalized coordinates [-1, 1] x [-1, 1].
    Returns an intensity buffer using per-triangle Phong shading (constant shading).
    """

    zbuf = np.full((height, width), -np.inf)
    img = np.zeros((height, width))
    light_dir = normalize(light)

    for v0, v1, v2 in triangles:
        normal = surface_normal(v0, v1, v2)
        intensity = phong_intensity(normal, light_dir, view)
        verts = np.array([v0, v1, v2], dtype=float)
        px = np.round((verts[:, 0] + 1) / 2 * (width - 1)).astype(int)
        py = np.round((verts[:, 1] + 1) / 2 * (height - 1)).astype(int)
        xmin, xmax = max(px.min(), 0), min(px.max(), width - 1)
        ymin, ymax = max(py.min(), 0), min(py.max(), height - 1)
        denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if denom == 0:
            continue
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                w0 = ((py[1] - py[2]) * (x - px[2]) + (px[2] - px[1]) * (y - py[2])) / denom
                w1 = ((py[2] - py[0]) * (x - px[2]) + (px[0] - px[2]) * (y - py[2])) / denom
                w2 = 1 - w0 - w1
                if w0 >= 0 and w1 >= 0 and w2 >= 0:
                    z = w0 * verts[0, 2] + w1 * verts[1, 2] + w2 * verts[2, 2]
                    if z > zbuf[y, x]:
                        zbuf[y, x] = z
                        img[y, x] = intensity
    return img


def gouraud_vertex_intensities(vertices, normal, light, view):
    """Gouraud shading: compute intensity at each vertex, then interpolate."""
    return np.array([phong_intensity(normal, light, view) for _ in vertices])


if __name__ == "__main__":
    front = np.array([[-0.6, -0.6, 0.4], [0.2, -0.6, 0.4], [0.2, 0.6, 0.4], [-0.6, 0.6, 0.4]])
    back = np.array([[-0.2, -0.4, -0.3], [0.7, -0.4, -0.3], [0.7, 0.5, -0.3], [-0.2, 0.5, -0.3]])
    triangles = [
        (front[0], front[1], front[2]), (front[0], front[2], front[3]),
        (back[0], back[1], back[2]), (back[0], back[2], back[3]),
    ]
    img = z_buffer_rasterize(triangles)
    ramp = " .:-=+*#%@"
    print("Z-buffer visibility + Phong shading preview (brighter = higher intensity):")
    for row in img[::-1]:
        print("".join(ramp[min(int(v * (len(ramp) - 1)), len(ramp) - 1)] for v in row))
    normal = surface_normal(*front[:3])
    print("\nGouraud vertex intensities (front quad):",
          np.round(gouraud_vertex_intensities(front, normal, (1, 1, 1), (0, 0, 1)), 3))
