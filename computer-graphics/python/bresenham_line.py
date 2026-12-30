"""

          Ch 2.2 / Practical 2: Bresenham's line algorithm.
"""

import sys


def bresenham_line(x0, y0, x1, y1):
    """Integer-only line rasterization using the decision parameter."""
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    pixels = []
    while True:
        pixels.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return pixels


def render_ascii(pixels, width=40, height=20):
    grid = [[" "] * width for _ in range(height)]
    for x, y in pixels:
        if 0 <= x < width and 0 <= y < height:
            grid[height - 1 - y][x] = "*"
    return "\n".join("".join(row) for row in grid)


if __name__ == "__main__":
    pixels = bresenham_line(2, 3, 15, 9)
    print("Bresenham line from (2, 3) to (15, 9):")
    print("Pixels:", pixels)
    print("\nRaster preview:")
    print(render_ascii(pixels))

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        xs, ys = zip(*pixels)
        plt.plot(xs, ys, "r.-")
        plt.title("Bresenham line algorithm")
        plt.grid(True)
        plt.gca().invert_yaxis()
        plt.show()
