"""

          Ch 5.2.2 / Practical 2: Multiplication algorithms.

Includes: (1) unsigned shift-and-add multiplication, (2) Booth's algorithm for signed numbers.
"""

BITS = 4
MASK = (1 << BITS) - 1


def bin_str(value, bits=BITS):
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def shift_and_add(multiplicand, multiplier, bits=BITS):
    """Unsigned multiplication using an (n+1)-bit accumulator A and n-bit register Q."""
    a = 0
    q = multiplier & MASK
    a_mask = (1 << (bits + 1)) - 1
    print(f"  {'Step':>4} {'Q0':>2} {'Action':<20} {'A (n+1 bits)':>13} {'Q':>5}")
    for step in range(1, bits + 1):
        q0 = q & 1
        if q0:
            a = (a + multiplicand) & a_mask
            action = f"A + {multiplicand}"
        else:
            action = "No addition"
        print(f"  {step:>4} {q0:>2} {action:<20} {bin_str(a, bits + 1):>13} {bin_str(q, bits):>5}")
        combined = (a << bits) | q
        combined >>= 1  # logical right shift of the combined (A, Q) register
        a = combined >> bits
        q = combined & MASK
    return (a << bits) | q


def booths_algorithm(multiplicand, multiplier, bits=BITS):
    """Booth's signed multiplication using Q0 and Q(-1) bit pairs."""
    m = multiplicand & MASK
    a = 0
    q = multiplier & MASK
    q_minus_1 = 0
    total_bits = 2 * bits + 1
    sign_bit = 1 << (2 * bits)

    print(f"  {'Cycle':>5} {'A':>5} {'Q':>5} {'Q-1':>3} {'Pair':>7} {'Operation':<12}")
    for cycle in range(1, bits + 1):
        pair = (q & 1, q_minus_1)
        if pair == (0, 1):
            a = (a + m) & MASK
            op = "A = A + M"
        elif pair == (1, 0):
            a = (a - m) & MASK
            op = "A = A - M"
        else:
            op = "No change"
        print(f"  {cycle:>5} {bin_str(a, bits + 1):>5} {bin_str(q, bits):>5} "
              f"{q_minus_1:>3} {str(pair):>7} {op:<12}")

        combined = (a << (bits + 1)) | (q << 1) | q_minus_1
        if combined & sign_bit:  # arithmetic right shift (keeps the sign bit)
            combined = (combined >> 1) | sign_bit
        else:
            combined >>= 1
        a = combined >> (bits + 1)
        q = (combined >> 1) & MASK
        q_minus_1 = combined & 1

    result_bits = ((a << bits) | q) & ((1 << (2 * bits)) - 1)
    signed_result = (
        result_bits - (1 << (2 * bits))
        if result_bits & (1 << (2 * bits - 1)) else result_bits
    )
    return signed_result, result_bits


if __name__ == "__main__":
    print("Unsigned shift-and-add: 13 x 11 (4-bit), expected 143")
    print(f"  Computed product = {shift_and_add(13, 11)}\n")

    print("Booth's algorithm: 7 x (-3) (4-bit signed), expected -21")
    value, bits = booths_algorithm(7, -3)
    print(f"  Computed product = {value} ({bin_str(bits, 8)} in 8-bit 2's complement)")
