"""

          Ch 2.9 / Practical 8: Cohen-Sutherland and Liang-Barsky line clipping.
"""

import numpy as np

# Region codes: bit 1 = left, 2 = right, 4 = bottom, 8 = top
INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8


def region_code(x, y, xmin, ymin, xmax, ymax):
    code = INSIDE
    if x < xmin: code |= LEFT
    elif x > xmax: code |= RIGHT
    if y < ymin: code |= BOTTOM
    elif y > ymax: code |= TOP
    return code


def cohen_sutherland(p1, p2, bounds):
    """Clip line p1-p2 to rectangular bounds using region codes and bisection."""
    xmin, ymin, xmax, ymax = bounds
    x1, y1 = map(float, p1)
    x2, y2 = map(float, p2)
    c1 = region_code(x1, y1, *bounds)
    c2 = region_code(x2, y2, *bounds)

    while True:
        if c1 | c2 == 0:       # both endpoints inside
            return (x1, y1), (x2, y2)
        if c1 & c2:            # both outside on the same side
            return None
        outside = c1 if c1 else c2
        if outside & TOP:
            x = x1 + (x2 - x1) * (ymax - y1) / (y2 - y1)
            y = ymax
        elif outside & BOTTOM:
            x = x1 + (x2 - x1) * (ymin - y1) / (y2 - y1)
            y = ymin
        elif outside & RIGHT:
            y = y1 + (y2 - y1) * (xmax - x1) / (x2 - x1)
            x = xmax
        else:  # LEFT
            y = y1 + (y2 - y1) * (xmin - x1) / (x2 - x1)
            x = xmin
        if outside == c1:
            x1, y1, c1 = x, y, region_code(x, y, *bounds)
        else:
            x2, y2, c2 = x, y, region_code(x, y, *bounds)


def liang_barsky(p1, p2, bounds):
    """Clip line p1-p2 using the parametric form and four inequality constraints."""
    xmin, ymin, xmax, ymax = bounds
    x1, y1 = map(float, p1)
    x2, y2 = map(float, p2)
    dx, dy = x2 - x1, y2 - y1
    p = [-dx, dx, -dy, dy]
    q = [x1 - xmin, xmax - x1, y1 - ymin, ymax - y1]
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return None  # parallel to boundary and outside
        else:
            r = qi / pi
            if pi < 0:
                u1 = max(u1, r)
            else:
                u2 = min(u2, r)
    if u1 > u2:
        return None
    return (x1 + u1 * dx, y1 + u1 * dy), (x1 + u2 * dx, y1 + u2 * dy)


if __name__ == "__main__":
    bounds = (10, 10, 60, 50)
    tests = [((0, 30), (80, 30)),     # crosses horizontally
             ((20, 60), (40, 70)),    # entirely above
             ((0, 0), (100, 100)),    # diagonal across corner
             ((20, 20), (40, 40))]    # entirely inside
    for p1, p2 in tests:
        cs = cohen_sutherland(p1, p2, bounds)
        lb = liang_barsky(p1, p2, bounds)
        print(f"Line {p1} -> {p2}")
        print(f"  Cohen-Sutherland : {None if cs is None else tuple(np.round(c, 3) for c in cs)}")
        print(f"  Liang-Barsky     : {None if lb is None else tuple(np.round(c, 3) for c in lb)}")
