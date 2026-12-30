"""

          Ch 5.2.1 / Practical 1: Addition and subtraction algorithms.

Beginner note: computers store negative numbers in 2's complement form.
To compute A - B, invert all bits of B, add 1, and add it to A (ignore the final carry).
"""

BITS = 4
MASK = (1 << BITS) - 1


def to_binary(value, bits=BITS):
    """Show a value as a `bits`-bit 2's complement pattern."""
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def signed(value, bits=BITS):
    """Interpret a `bits`-bit pattern as a signed integer."""
    sign_bit = 1 << (bits - 1)
    return value - (1 << bits) if value & sign_bit else value


def add_with_trace(a, b, bits=BITS):
    """Add two n-bit patterns bit by bit and print the carry chain."""
    carry = 0
    result = 0
    print(f"  {'bit':>3} {'A':>2} {'B':>2} {'Cin':>3} {'Sum':>3} {'Cout':>4}")
    for i in range(bits):
        ai, bi = (a >> i) & 1, (b >> i) & 1
        carry_in = carry
        total = ai + bi + carry_in
        s, carry = total & 1, total >> 1
        result |= s << i
        print(f"  {i:>3} {ai:>2} {bi:>2} {carry_in:>3} {s:>3} {carry:>4}")
    return result & ((1 << bits) - 1), carry


def subtract_using_twos_complement(a, b, bits=BITS):
    """A - B = A + (2's complement of B), discarding the final carry."""
    neg_b = ((~b) + 1) & ((1 << bits) - 1)
    diff, carry_out = add_with_trace(a, neg_b, bits)
    return diff, carry_out


if __name__ == "__main__":
    a, b = 12, 5  # 4-bit: 1100 (12) and 0101 (5)
    print(f"Addition: {a} ({to_binary(a)}) + {b} ({to_binary(b)})")
    total, carry = add_with_trace(a, b)
    print(f"  => {to_binary(total)} = {total} (carry out = {carry}, overflow = {carry != 0})\n")

    print(f"Subtraction using 2's complement: {a} ({to_binary(a)}) - {b} ({to_binary(b)})")
    print(f"  2's complement of {b} = {to_binary((~b + 1) & MASK)}")
    diff, cout = subtract_using_twos_complement(a, b)
    print(f"  => {to_binary(diff)} = {signed(diff)} (carry out discarded = {cout})")

    # Signed example: 3 - 6 = -3
    a2, b2 = 3, 6
    print(f"\nSigned example: {a2} ({to_binary(a2)}) - {b2} ({to_binary(b2)})")
    diff2, _ = subtract_using_twos_complement(a2, b2)
    print(f"  => {to_binary(diff2)} = {signed(diff2)} (expected -3)")
