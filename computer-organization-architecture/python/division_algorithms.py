"""

          Ch 5.2.3 / Practical 3: Restoring and non-restoring division algorithms.

Beginner note: A hardware divider keeps an accumulator A (one bit wider than the
registers), shifts the combined (A, Q) register left, and subtracts the divisor.
If the subtraction goes negative, the restoring algorithm adds the divisor back
("restores" A); the non-restoring algorithm avoids that extra add by choosing
A - M or A + M based on the previous sign.
"""

BITS = 4
MASK = (1 << BITS) - 1


def bin_str(value, bits=BITS):
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def restoring_division(dividend, divisor, bits=BITS):
    """Unsigned restoring division. Returns (quotient, remainder, trace)."""
    if divisor == 0:
        raise ZeroDivisionError("Divisor must be non-zero.")
    a = 0          # accumulator, width bits+1 (kept as a Python int)
    q = dividend & MASK
    trace = []
    print(f"  {'Step':>4} {'A':>5} {'Q':>5} {'Operation':<28} {'Q0':>2}")
    for step in range(1, bits + 1):
        # Shift (A, Q) left by one bit
        a = (a << 1) | ((q >> (bits - 1)) & 1)
        q = (q << 1) & MASK
        a -= divisor
        if a < 0:
            a += divisor
            q &= ~1
            op = "A - M < 0 -> restore A"
        else:
            q |= 1
            op = "A - M >= 0 -> Q0 = 1"
        trace.append((step, a, q, op))
        print(f"  {step:>4} {bin_str(a, bits + 1):>5} {bin_str(q, bits):>5} {op:<28} {q & 1:>2}")
    return q, a, trace


def non_restoring_division(dividend, divisor, bits=BITS):
    """Unsigned non-restoring division with a single final correction step."""
    if divisor == 0:
        raise ZeroDivisionError("Divisor must be non-zero.")
    a = 0
    q = dividend & MASK
    trace = []
    print(f"  {'Step':>4} {'A':>5} {'Q':>5} {'Operation':<28} {'Q0':>2}")
    for step in range(1, bits + 1):
        a = (a << 1) | ((q >> (bits - 1)) & 1)
        q = (q << 1) & MASK
        if a >= 0:
            a -= divisor
            op = "A >= 0 -> A = A - M"
        else:
            a += divisor
            op = "A < 0  -> A = A + M"
        if a >= 0:
            q |= 1
        else:
            q &= ~1
        trace.append((step, a, q, op))
        print(f"  {step:>4} {bin_str(a, bits + 1):>5} {bin_str(q, bits):>5} {op:<28} {q & 1:>2}")
    if a < 0:  # final restore
        a += divisor
        print(f"  Final correction: A = A + {divisor} -> {bin_str(a, bits + 1)}")
    return q, a, trace


if __name__ == "__main__":
    dividend, divisor = 13, 3
    print(f"Restoring division: {dividend} / {divisor} (4-bit unsigned)")
    q1, r1, _ = restoring_division(dividend, divisor)
    print(f"  Quotient = {q1} ({bin_str(q1)}), Remainder = {r1} ({bin_str(r1)})")
    print(f"  Check: {divisor} * {q1} + {r1} = {divisor * q1 + r1}\n")

    print(f"Non-restoring division: {dividend} / {divisor} (4-bit unsigned)")
    q2, r2, _ = non_restoring_division(dividend, divisor)
    print(f"  Quotient = {q2} ({bin_str(q2)}), Remainder = {r2} ({bin_str(r2)})")
    print(f"  Check: {divisor} * {q2} + {r2} = {divisor * q2 + r2}")
