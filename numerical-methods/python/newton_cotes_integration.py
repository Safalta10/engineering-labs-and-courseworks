"""

          (Trapezoidal, Simpson's 1/3, Simpson's 3/8, Boole's and Weddle's rules).
"""

import math


def trapezoidal(f, a, b, n):
    """Newton-Cotes closed 1st-degree formula; n = number of equal sub-intervals."""
    h = (b - a) / n
    s = f(a) + f(b) + 2 * sum(f(a + i * h) for i in range(1, n))
    return h * s / 2


def simpson_1_3(f, a, b, n):
    """Simpson's 1/3 rule; n must be even."""
    if n % 2:
        raise ValueError("Simpson's 1/3 rule needs an even number of sub-intervals.")
    h = (b - a) / n
    s = f(a) + f(b)
    s += 4 * sum(f(a + i * h) for i in range(1, n, 2))
    s += 2 * sum(f(a + i * h) for i in range(2, n, 2))
    return h * s / 3


def simpson_3_8(f, a, b, n):
    """Simpson's 3/8 rule; n must be a multiple of 3."""
    if n % 3:
        raise ValueError("Simpson's 3/8 rule needs n divisible by 3.")
    h = (b - a) / n
    s = f(a) + f(b) + 3 * sum(f(a + i * h) for i in range(1, n) if i % 3 != 0)
    s += 2 * sum(f(a + i * h) for i in range(3, n, 3))
    return 3 * h * s / 8


def boole(f, a, b, n):
    """Boole's rule (5-point Newton-Cotes); n must be a multiple of 4."""
    if n % 4:
        raise ValueError("Boole's rule needs n divisible by 4.")
    h = (b - a) / n
    total = 0.0
    for i in range(0, n, 4):
        x = a + i * h
        total += 7 * f(x) + 32 * f(x + h) + 12 * f(x + 2 * h) + 32 * f(x + 3 * h) + 7 * f(x + 4 * h)
    return 2 * h * total / 45


def weddle(f, a, b, n):
    """Weddle's rule (7-point Newton-Cotes); n must be a multiple of 6."""
    if n % 6:
        raise ValueError("Weddle's rule needs n divisible by 6.")
    h = (b - a) / n
    total = 0.0
    for i in range(0, n, 6):
        x = a + i * h
        total += (
            f(x) + 5 * f(x + h) + f(x + 2 * h) + 6 * f(x + 3 * h)
            + f(x + 4 * h) + 5 * f(x + 5 * h) + f(x + 6 * h)
        )
    return 3 * h * total / 10


if __name__ == "__main__":
    # Test integral: integral of sin(x) from 0 to pi = 2
    f, a, b, exact = math.sin, 0.0, math.pi, 2.0
    methods = [
        ("Trapezoidal (n=6)", lambda: trapezoidal(f, a, b, 6)),
        ("Simpson's 1/3 (n=6)", lambda: simpson_1_3(f, a, b, 6)),
        ("Simpson's 3/8 (n=6)", lambda: simpson_3_8(f, a, b, 6)),
        ("Boole's (n=8)", lambda: boole(f, a, b, 8)),
        ("Weddle's (n=6)", lambda: weddle(f, a, b, 6)),
    ]
    print("Integral of sin(x) from 0 to pi (exact = 2.0)")
    print(f"{'Method':<24} {'Approx':>12} {'Error':>12}")
    for name, run in methods:
        value = run()
        print(f"{name:<24} {value:>12.8f} {abs(value - exact):>12.3e}")
