"""

          Ch 4.5.5 / Practical 4: Cache mapping techniques.

Beginner note: a cache is a small, fast memory that holds copies of recently used
main-memory blocks. An address is split into [tag | index | word offset]:
  - offset selects a word inside a block,
  - index selects a cache line (only for direct / set-associative mapping),
  - tag identifies which main-memory block is stored in that line.
"""

from collections import OrderedDict

BLOCK_WORDS = 4          # 4 words per block -> 2 offset bits
CACHE_LINES = 4          # 4 lines in the cache
MAIN_MEMORY_WORDS = 64   # 64 words of main memory
OFFSET_BITS = 2
LINE_INDEX_BITS = 2      # log2(CACHE_LINES) = 2 for direct mapping


def split_address(address, index_bits=LINE_INDEX_BITS, offset_bits=OFFSET_BITS):
    """Split a word address into (tag, line/set index, word offset)."""
    offset = address & ((1 << offset_bits) - 1)
    index = (address >> offset_bits) & ((1 << index_bits) - 1)
    tag = address >> (offset_bits + index_bits)
    return tag, index, offset


class DirectMappedCache:
    """Each memory block maps to exactly one cache line: index = block % CACHE_LINES."""

    def __init__(self, lines=CACHE_LINES):
        self.lines = lines
        self.tags = [None] * lines
        self.index_bits = lines.bit_length() - 1
        self.hits = self.misses = 0

    def access(self, address):
        tag, index, offset = split_address(address, self.index_bits)
        if self.tags[index] == tag:
            self.hits += 1
            return "HIT", tag, index, offset
        self.tags[index] = tag
        self.misses += 1
        return "MISS", tag, index, offset

    def state(self):
        return ["-" if t is None else format(t, "03b") for t in self.tags]


class FullyAssociativeCache:
    """Any block can go into any line; LRU replaces the least recently used line."""

    def __init__(self, lines=CACHE_LINES):
        self.lines = lines
        self.entries = OrderedDict()  # tag -> None, ordered least- to most-recent
        self.hits = self.misses = 0

    def access(self, address):
        tag, _, offset = split_address(address, index_bits=0)
        if tag in self.entries:
            self.entries.move_to_end(tag)
            self.hits += 1
            return "HIT", tag, "-", offset
        if len(self.entries) == self.lines:
            self.entries.popitem(last=False)  # evict LRU
        self.entries[tag] = None
        self.misses += 1
        return "MISS", tag, "-", offset

    def state(self):
        return list(self.entries.keys())


class SetAssociativeCache:
    """2-way set-associative cache with LRU replacement within each set."""

    def __init__(self, lines=CACHE_LINES, ways=2):
        self.ways = ways
        self.sets = [OrderedDict() for _ in range(lines // ways)]
        self.set_bits = len(self.sets).bit_length() - 1
        self.hits = self.misses = 0

    def access(self, address):
        tag, index, offset = split_address(address, self.set_bits)
        current = self.sets[index]
        if tag in current:
            current.move_to_end(tag)
            self.hits += 1
            return "HIT", tag, index, offset
        if len(current) == self.ways:
            current.popitem(last=False)
        current[tag] = None
        self.misses += 1
        return "MISS", tag, index, offset

    def state(self):
        return [list(s.keys()) for s in self.sets]


def run_trace(cache, addresses, name):
    print(f"\n{name}")
    n_index = getattr(cache, "index_bits", getattr(cache, "set_bits", 0))
    print(f"  Address format: [tag ({12 - n_index - OFFSET_BITS} bits) | "
          f"index ({n_index} bits) | offset ({OFFSET_BITS} bits)]")
    for addr in addresses:
        result, tag, index, offset = cache.access(addr)
        print(f"  addr {addr:>2}: tag={tag:>3}, index={str(index):>3}, "
              f"offset={offset} -> {result:<4} lines={cache.state()}")
    total = cache.hits + cache.misses
    print(f"  Hits = {cache.hits}, Misses = {cache.misses}, "
          f"Hit ratio = {cache.hits / total:.2%}")


if __name__ == "__main__":
    # Word addresses within 0..63; repeated addresses demonstrate hits and conflicts
    trace = [0, 4, 8, 0, 16, 4, 20, 8, 32, 16, 12, 0, 36, 4]
    print(f"Cache: {CACHE_LINES} lines, {BLOCK_WORDS} words/block, "
          f"main memory: {MAIN_MEMORY_WORDS} words")
    print("Address trace:", trace)
    run_trace(DirectMappedCache(), trace, "1) Direct mapping")
    run_trace(FullyAssociativeCache(), trace, "2) Fully associative mapping (LRU)")
    run_trace(SetAssociativeCache(ways=2), trace, "3) 2-way set-associative mapping (LRU)")
