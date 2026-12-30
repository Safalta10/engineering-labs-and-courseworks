"""

          Ch 2.2 / Practical 1: DDA line algorithm.
"""

import sys


def dda_line(x0, y0, x1, y1):
    """Digital Differential Analyzer: step along the longer axis and round each pixel."""
    dx, dy = x1 - x0, y1 - y0
    steps = max(abs(dx), abs(dy))
    if steps == 0:
        return [(x0, y0)]
    x_inc, y_inc = dx / steps, dy / steps
    x, y = float(x0), float(y0)
    pixels = []
    for _ in range(steps + 1):
        pixels.append((round(x), round(y)))
        x += x_inc
        y += y_inc
    return pixels


def render_ascii(pixels, width=40, height=20):
    """Simple text raster preview (no external libraries needed)."""
    grid = [[" "] * width for _ in range(height)]
    for x, y in pixels:
        if 0 <= x < width and 0 <= y < height:
            grid[height - 1 - y][x] = "*"
    return "\n".join("".join(row) for row in grid)


if __name__ == "__main__":
    pixels = dda_line(2, 3, 15, 9)
    print("DDA line from (2, 3) to (15, 9):")
    print("Pixels:", pixels)
    print("\nRaster preview:")
    print(render_ascii(pixels))

    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        xs, ys = zip(*pixels)
        plt.plot(xs, ys, "b.-")
        plt.title("DDA line algorithm")
        plt.grid(True)
        plt.gca().invert_yaxis()
        plt.show()
