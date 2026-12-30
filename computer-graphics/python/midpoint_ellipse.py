"""

          Ch 2.3 / Practical 4: Mid-point ellipse algorithm.
"""

import sys


def midpoint_ellipse(cx, cy, rx, ry):
    """Mid-point ellipse algorithm using two regions split by the slope = -1 boundary."""
    pixels = set()

    def plot4(px, py):
        for dx, dy in ((px, py), (-px, py), (px, -py), (-px, -py)):
            pixels.add((cx + dx, cy + dy))

    # Region 1: slope magnitude < 1
    x, y = 0, ry
    d1 = ry**2 - rx**2 * ry + 0.25 * rx**2
    dx, dy = 2 * ry**2 * x, 2 * rx**2 * y
    while dx < dy:
        plot4(x, y)
        x += 1
        dx += 2 * ry**2
        if d1 < 0:
            d1 += dx + ry**2
        else:
            y -= 1
            dy -= 2 * rx**2
            d1 += dx - dy + ry**2

    # Region 2: slope magnitude >= 1
    d2 = ry**2 * (x + 0.5)**2 + rx**2 * (y - 1)**2 - rx**2 * ry**2
    while y >= 0:
        plot4(x, y)
        y -= 1
        dy -= 2 * rx**2
        if d2 > 0:
            d2 += rx**2 - dy
        else:
            x += 1
            dx += 2 * ry**2
            d2 += dx - dy + rx**2
    return sorted(pixels, key=lambda p: (p[1], p[0]))


def render_ascii(pixels, width=61, height=31):
    grid = [[" "] * width for _ in range(height)]
    for x, y in pixels:
        if 0 <= x < width and 0 <= y < height:
            grid[height - 1 - y][x] = "*"
    return "\n".join("".join(row) for row in grid)


if __name__ == "__main__":
    pixels = midpoint_ellipse(30, 15, 20, 10)
    print(f"Mid-point ellipse: center (30, 15), rx=20, ry=10 -> {len(pixels)} unique pixels")
    print(render_ascii(pixels))

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        xs, ys = zip(*pixels)
        plt.plot(xs, ys, "m.")
        plt.axis("equal")
        plt.title("Mid-point ellipse algorithm")
        plt.grid(True)
        plt.show()
