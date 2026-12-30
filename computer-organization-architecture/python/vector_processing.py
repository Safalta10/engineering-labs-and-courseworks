"""

          Ch 6.4 / Practical 6: Programming / simulation for vector processing.

Beginner note: a scalar CPU processes one pair of numbers per instruction. A vector
processor applies one instruction to a whole vector of numbers (SIMD), and a pipelined
ALU overlaps stages so that multiple operations are in flight at once.
"""

import time


def scalar_saxpy(a, x, y):
    """y[i] = a * x[i] + y[i], one element at a time."""
    return [a * x[i] + y[i] for i in range(len(x))]


def vector_saxpy(a, x, y, lanes=4):
    """Same SAXPY operation, grouped into `lanes` parallel vector lanes."""
    out = [0] * len(x)
    for start in range(0, len(x), lanes):
        end = min(start + lanes, len(x))
        for i in range(start, end):
            out[i] = a * x[i] + y[i]
    return out


def scalar_dot(x, y):
    total = 0
    for xi, yi in zip(x, y):
        total += xi * yi
    return total


def pipelined_dot_cycles(x, y, stages=4, lanes=1):
    """Simple timing model: `stages` cycles to fill, then one group per `lanes` items."""
    n = len(x)
    if n == 0:
        return 0
    return stages + (n - 1) * lanes


if __name__ == "__main__":
    n = 20000
    a = 3
    x = list(range(n))
    y = [i * 2 for i in range(n)]

    t0 = time.perf_counter()
    r_scalar = scalar_saxpy(a, x, y)
    t_scalar = time.perf_counter() - t0

    t0 = time.perf_counter()
    r_vector = vector_saxpy(a, x, y, lanes=4)
    t_vector = time.perf_counter() - t0

    print(f"SAXPY (y = {a}x + y) on {n} elements")
    print(f"  Scalar loop   : first 5 = {r_scalar[:5]}, time = {t_scalar:.5f} s")
    print(f"  4-lane vector : first 5 = {r_vector[:5]}, time = {t_vector:.5f} s")
    print(f"  Results match : {r_scalar == r_vector}")

    dot = scalar_dot(x[:10], y[:10])
    print(f"\nDot product of first 10 elements = {dot}")
    print("Pipelined cycle model (4 stages):")
    for lanes in (1, 2, 4):
        print(f"  {lanes} lane(s), 100 elements -> ~{pipelined_dot_cycles(x[:100], y[:100], 4, lanes)} cycles "
              f"vs {4 * 100} cycles unpipelined")
