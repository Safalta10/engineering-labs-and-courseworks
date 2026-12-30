"""

          Ch 2.3 / Practical 3: Mid-point circle algorithm.
"""

import sys


def midpoint_circle(cx, cy, r):
    """Plot one octant by the mid-point decision and reflect into all 8 octants."""
    pixels = set()
    x, y = 0, r
    d = 1 - r  # initial decision parameter; f(x,y) = x^2 + y^2 - r^2

    def plot8(px, py):
        for dx, dy in ((px, py), (py, px), (-px, py), (-py, px),
                       (px, -py), (py, -px), (-px, -py), (-py, -px)):
            pixels.add((cx + dx, cy + dy))

    plot8(x, y)
    while x < y:
        x += 1
        if d < 0:
            d += 2 * x + 1
        else:
            y -= 1
            d += 2 * (x - y) + 1
        plot8(x, y)
    return sorted(pixels, key=lambda p: (p[1], p[0]))


def render_ascii(pixels, width=41, height=41):
    grid = [[" "] * width for _ in range(height)]
    for x, y in pixels:
        if 0 <= x < width and 0 <= y < height:
            grid[height - 1 - y][x] = "*"
    return "\n".join("".join(row) for row in grid)


if __name__ == "__main__":
    pixels = midpoint_circle(20, 20, 12)
    print(f"Mid-point circle: center (20, 20), radius 12 -> {len(pixels)} unique pixels")
    print(render_ascii(pixels))

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        xs, ys = zip(*pixels)
        plt.plot(xs, ys, "g.")
        plt.axis("equal")
        plt.title("Mid-point circle algorithm")
        plt.grid(True)
        plt.show()
