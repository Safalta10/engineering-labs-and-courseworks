"""

          Ch 7 / Practical 11: A simple computer animation.

Key-frame/raster animation: a square moves along interpolated key frames; each
frame is drawn into a small character-grid frame buffer and printed in place.
"""

import time


def keyframe_position(t, frames):
    """Linearly interpolate between (time, x, y) key frames."""
    for (t0, x0, y0), (t1, x1, y1) in zip(frames, frames[1:]):
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            return x0 + u * (x1 - x0), y0 + u * (y1 - y0)
    return frames[-1][1], frames[-1][2]


def draw_frame(cx, cy, width=30, height=12, size=2):
    grid = [[" "] * width for _ in range(height)]
    ix, iy = round(cx), round(cy)
    for dx in range(-size, size + 1):
        for dy in range(-size, size + 1):
            x, y = ix + dx, iy + dy
            if 0 <= x < width and 0 <= y < height and (abs(dx) == size or abs(dy) == size):
                grid[height - 1 - y][x] = "#"
    return "\n".join("".join(row) for row in grid)


if __name__ == "__main__":
    frames = [(0.0, 2, 5), (1.0, 14, 9), (2.0, 26, 3), (3.0, 2, 5)]
    import sys
    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        fig, ax = plt.subplots()
        ax.set_xlim(0, 30); ax.set_ylim(0, 12); ax.set_aspect("equal")
        ax.set_title("Simple key-frame animation (reference)")
        square = plt.Rectangle((0, 0), 4, 4, color="royalblue")
        ax.add_patch(square)

        def update(t):
            x, y = keyframe_position(t, frames)
            square.set_xy((x - 2, y - 2))

        FuncAnimation(fig, update, frames=[i / 20 for i in range(61)], interval=50)
        plt.show()
    else:
        print("Simple raster animation (key-frame interpolation):")
        for step in range(16):
            t = 3.0 * step / 15
            x, y = keyframe_position(t, frames)
            print(f"\nFrame {step + 1:>2}/16  t = {t:.2f}  pos = ({x:.1f}, {y:.1f})")
            print(draw_frame(x, y))
            time.sleep(0.08)
