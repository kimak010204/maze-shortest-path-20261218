import os

# Adaptive maze shortest-path solver.
#
# Strategy, chosen per maze from cheap features of a bitmask of the open
# cells (built with bytes.translate + int(..., 2), both C-speed):
#   * no walls            -> Manhattan distance
#   * very few row/column segments (serpentines, wall lines)
#                         -> segment graph + Dijkstra over segment
#                            endpoints and propagated special columns
#   * corridor-like mazes (perfect / lightly looped, few junctions)
#                         -> list BFS, bidirectional when junctions are
#                            common enough for the two fronts to help,
#                            otherwise plain BFS after a small probe
#                            from E (catches an enclosed exit fast)
#   * everything else (open, random, rooms, pillars)
#                         -> bitset BFS: the frontier is a Python int,
#                            one level is a few big-int shifts/ors.
#                            A short probe from the far endpoint catches
#                            a small enclosed component, and if the
#                            frontier is still sparse after 72 levels
#                            the search converts to list BFS instead of
#                            paying big-int cost for a huge diameter.
#
# Grids for list BFS use stride = width + 1 with the newline column
# turned into a wall and a wall row padded above and below, so neighbour
# moves never wrap and need no bounds checks.

# translate table: '.'/'S'/'E' -> '1', everything else -> '0'
_TBL = bytearray(b"0" * 256)
for _ch in b".SE":
    _TBL[_ch] = 49
_TBL = bytes(_TBL)
# translate table for segment extraction: open -> 1, wall -> 0, LF kept
_STBL = bytearray(256)
_STBL[10] = 10
for _ch in b".SE":
    _STBL[_ch] = 1
_STBL = bytes(_STBL)
_PAT = None  # lazy: byte -> 8 grid bytes, for bitset -> grid conversion


def plain_grid(grid, stride, frontier, dist, exit_pos):
    """Level BFS on a padded grid; visited cells are marked as walls.
    The exit is marked like any open cell, so one check per level
    tells whether it was reached."""
    while frontier:
        dist += 1
        nxt = []
        append = nxt.append
        for pos in frontier:
            nb = pos - 1
            if grid[nb] != 35:
                grid[nb] = 35
                append(nb)
            nb = pos + 1
            if grid[nb] != 35:
                grid[nb] = 35
                append(nb)
            nb = pos - stride
            if grid[nb] != 35:
                grid[nb] = 35
                append(nb)
            nb = pos + stride
            if grid[nb] != 35:
                grid[nb] = 35
                append(nb)
        if grid[exit_pos] == 35:
            return dist
        frontier = nxt
    return -1


def plain_probe(maze, stride, start, exit_):
    """Probe from E with a small cell budget (an enclosed exit is found
    at once), then plain BFS from S on the same grid.  Probe cells keep
    code 2, which the plain search treats as open, so nothing is lost."""
    grid = bytearray(b"#" * stride + maze.replace(b"\n", b"#") + b"#" * stride)
    start += stride
    exit_ += stride
    grid[exit_] = 2
    frontier = [exit_]
    dist = 0
    seen = 1
    while frontier and seen <= 1500:
        dist += 1
        nxt = []
        append = nxt.append
        for pos in frontier:
            nb = pos - 1
            if nb == start:
                return dist
            if grid[nb] == 46:
                grid[nb] = 2
                append(nb)
            nb = pos + 1
            if nb == start:
                return dist
            if grid[nb] == 46:
                grid[nb] = 2
                append(nb)
            nb = pos - stride
            if nb == start:
                return dist
            if grid[nb] == 46:
                grid[nb] = 2
                append(nb)
            nb = pos + stride
            if nb == start:
                return dist
            if grid[nb] == 46:
                grid[nb] = 2
                append(nb)
        seen += len(nxt)
        frontier = nxt
    if not frontier:
        return -1
    grid = list(grid)  # a list of ints indexes faster than a bytearray
    grid[start] = 35
    return plain_grid(grid, stride, [start], 0, exit_)


def bidir(maze, stride, start, exit_):
    """Bidirectional level BFS, always expanding the smaller frontier.
    Grid codes: 35 wall, 46 open, 1/2 visited by S/E side.  A signed
    distance list gives the exact meeting distance; finishing the level
    in which the fronts first meet yields the optimum."""
    grid = list(b"#" * stride + maze.replace(b"\n", b"#") + b"#" * stride)
    start += stride
    exit_ += stride
    dist = [0] * len(grid)
    grid[start] = 1
    grid[exit_] = 2
    dist[start] = 1
    dist[exit_] = -1
    front_a = [start]
    front_b = [exit_]
    da = db = 0
    while front_a and front_b:
        if len(front_b) < len(front_a):
            db += 1
            nxt = []
            append = nxt.append
            best = 1 << 30
            nd = -db - 1
            for pos in front_b:
                nb = pos - 1
                v = grid[nb]
                if v == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif v == 1:
                    cand = db + dist[nb] - 1
                    if cand < best:
                        best = cand
                nb = pos + 1
                v = grid[nb]
                if v == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif v == 1:
                    cand = db + dist[nb] - 1
                    if cand < best:
                        best = cand
                nb = pos - stride
                v = grid[nb]
                if v == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif v == 1:
                    cand = db + dist[nb] - 1
                    if cand < best:
                        best = cand
                nb = pos + stride
                v = grid[nb]
                if v == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif v == 1:
                    cand = db + dist[nb] - 1
                    if cand < best:
                        best = cand
            if best != 1 << 30:
                return best
            front_b = nxt
        else:
            da += 1
            nxt = []
            append = nxt.append
            best = 1 << 30
            nd = da + 1
            for pos in front_a:
                nb = pos - 1
                v = grid[nb]
                if v == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif v == 2:
                    cand = da - dist[nb] - 1
                    if cand < best:
                        best = cand
                nb = pos + 1
                v = grid[nb]
                if v == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif v == 2:
                    cand = da - dist[nb] - 1
                    if cand < best:
                        best = cand
                nb = pos - stride
                v = grid[nb]
                if v == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif v == 2:
                    cand = da - dist[nb] - 1
                    if cand < best:
                        best = cand
                nb = pos + stride
                v = grid[nb]
                if v == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif v == 2:
                    cand = da - dist[nb] - 1
                    if cand < best:
                        best = cand
            if best != 1 << 30:
                return best
            front_a = nxt
    return -1


def segment(lines, sr, sc, er, ec):
    """Exact shortest path on the segment graph.  `lines` are translated
    rows (1 = open, 0 = wall).  Nodes are special columns of each maximal
    open segment: its ends, the S/E columns, overlap ends with segments
    in neighbouring lines, and every such column propagated across
    overlaps to a fixpoint.  Horizontal edges jump between consecutive
    special columns of a segment, vertical edges join equal columns of
    overlapping segments.  Returns None if the graph grows too large
    (caller falls back to another method)."""
    import bisect
    import heapq

    segs = []
    row_segs = []
    specials = []
    s_seg = e_seg = -1
    for r, row in enumerate(lines):
        lst = []
        pos = 0
        length = len(row)
        while pos < length:
            a = row.find(b"\x01", pos)
            if a < 0:
                break
            b = row.find(b"\x00", a)
            if b < 0:
                b = length
            sid = len(segs)
            segs.append((r, a, b))
            specials.append({a, b - 1})
            lst.append((a, b, sid))
            if r == sr and a <= sc < b:
                s_seg = sid
                specials[sid].add(sc)
            if r == er and a <= ec < b:
                e_seg = sid
                specials[sid].add(ec)
            pos = b
        row_segs.append(lst)
    if len(segs) > 6000:
        return None
    overlaps = []
    adj_seg = [[] for _ in segs]
    for r in range(len(lines) - 1):
        upper = row_segs[r]
        lower = row_segs[r + 1]
        i = j = 0
        while i < len(upper) and j < len(lower):
            a0, a1, aid = upper[i]
            b0, b1, bid = lower[j]
            lo = a0 if a0 > b0 else b0
            hi = a1 if a1 < b1 else b1
            if lo < hi:
                overlaps.append((aid, bid, lo, hi))
                specials[aid].add(lo)
                specials[aid].add(hi - 1)
                specials[bid].add(lo)
                specials[bid].add(hi - 1)
                adj_seg[aid].append((bid, lo, hi))
                adj_seg[bid].append((aid, lo, hi))
            if a1 < b1:
                i += 1
            else:
                j += 1
    total = sum(len(cols) for cols in specials)
    if total > 12000:
        return None
    # Propagate special columns across overlaps (delta worklist).
    work = [(sid, list(specials[sid])) for sid in range(len(segs))]
    while work:
        sid, cols = work.pop()
        for oid, lo, hi in adj_seg[sid]:
            ocols = specials[oid]
            new = []
            for c in cols:
                if lo <= c < hi and c not in ocols:
                    ocols.add(c)
                    new.append(c)
                    total += 1
                    if total > 12000:
                        return None
            if new:
                work.append((oid, new))
    sorted_specs = []
    node_id = []
    n_nodes = 0
    for cols in specials:
        cs = sorted(cols)
        sorted_specs.append(cs)
        ids = {}
        for c in cs:
            ids[c] = n_nodes
            n_nodes += 1
        node_id.append(ids)
    adj = [[] for _ in range(n_nodes)]
    for sid, cs in enumerate(sorted_specs):
        ids = node_id[sid]
        for x, y in zip(cs, cs[1:]):
            w = y - x
            adj[ids[x]].append((ids[y], w))
            adj[ids[y]].append((ids[x], w))
    for aid, bid, lo, hi in overlaps:
        cs = sorted_specs[aid]
        i0 = bisect.bisect_left(cs, lo)
        i1 = bisect.bisect_left(cs, hi)
        da = node_id[aid]
        db = node_id[bid]
        for idx in range(i0, i1):
            x = cs[idx]
            adj[da[x]].append((db[x], 1))
            adj[db[x]].append((da[x], 1))
    start = node_id[s_seg][sc]
    goal = node_id[e_seg][ec]
    dist = [1 << 60] * n_nodes
    dist[start] = 0
    heap = [(0, start)]
    while heap:
        dcur, u = heapq.heappop(heap)
        if dcur != dist[u]:
            continue
        if u == goal:
            return dcur
        for v, w in adj[u]:
            nd = dcur + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return -1


def sample_endpoints(lines):
    """Distinct segment-end columns in a few sampled lines.  A shifting
    wall (diagonal / staircase) has many, and its segment graph would
    blow up under propagation, so such mazes skip the segment method."""
    ends = set()
    n = len(lines)
    for i in range(9):
        row = lines[(n - 1) * i // 8] if n > 1 else lines[0]
        pos = 0
        length = len(row)
        while pos < length:
            a = row.find(b"\x01", pos)
            if a < 0:
                break
            b = row.find(b"\x00", a)
            if b < 0:
                b = length
            ends.add(a)
            ends.add(b - 1)
            pos = b
    return len(ends)


def bitset_solve(maze, stride, start, exit_, manh, open_mask, rev, cells):
    """Bitset BFS from the endpoint with the smaller bit index.
    `open_mask` bit i (or bit n-1-i when rev) is cell i of the maze
    bytes, stride includes the newline column, whose bit is 0, so
    horizontal shifts cannot wrap between rows."""
    global _PAT
    n = len(maze)
    if rev:
        src_bit = n - 1 - max(start, exit_)
        tgt_bit = n - 1 - min(start, exit_)
    else:
        src_bit = min(start, exit_)
        tgt_bit = max(start, exit_)
    unseen = open_mask
    front_a = 1 << src_bit
    front_b = 1 << tgt_bit
    unseen ^= front_a | front_b
    # Probe the far endpoint: a small enclosed component dies here.
    seen_b = front_b
    probe = front_b
    for level in range(16):
        cand = ((probe << 1) | (probe >> 1) |
                (probe << stride) | (probe >> stride))
        if cand & front_a:
            return level + 1
        probe = cand & unseen
        if not probe:
            return -1
        unseen ^= probe
        seen_b |= probe
    unseen |= seen_b  # restore the probed region for the main search
    frontier = front_a
    dist = 0
    abort_thresh = max(24, cells // 9000)
    while frontier:
        dist += 1
        frontier = ((frontier << 1) | (frontier >> 1) |
                    (frontier << stride) | (frontier >> stride)) & unseen
        if dist >= manh and frontier & front_b:
            return dist
        unseen ^= frontier
        if dist == 72 and frontier and frontier.bit_count() < abort_thresh:
            # Sparse frontier, huge diameter: finish with list BFS.
            if _PAT is None:
                _PAT = [bytes(46 if (b >> k) & 1 else 35 for k in range(8))
                        for b in range(256)]
            packed = unseen.to_bytes((n + 7) // 8, "little")
            gbytes = b"".join(map(_PAT.__getitem__, packed))[:n]
            if rev:
                gbytes = gbytes[::-1]
            grid = list(b"#" * stride + gbytes + b"#" * stride)
            flist = []
            f = frontier
            while f:
                lsb = f & -f
                p = lsb.bit_length() - 1
                flist.append((n - 1 - p if rev else p) + stride)
                f ^= lsb
            return plain_grid(grid, stride, flist, dist, exit_ + stride)
    return -1


def solve(maze):
    nl = maze.find(b"\n")
    width = len(maze) if nl < 0 else nl
    stride = width + 1
    start = maze.index(b"S")
    exit_ = maze.index(b"E")
    rows = (len(maze) + 1) // stride
    cells = rows * width
    sr, sc = divmod(start, stride)
    er, ec = divmod(exit_, stride)
    manh = abs(sr - er) + abs(sc - ec)
    if manh == 1:
        return 1
    if rows == 1 or width == 1:
        lo, hi = (start, exit_) if start < exit_ else (exit_, start)
        step = 1 if rows == 1 else stride
        return -1 if b"#" in maze[lo:hi:step] else manh
    if cells <= 3000:
        grid = bytearray(b"#" * stride + maze.replace(b"\n", b"#") + b"#" * stride)
        grid[start + stride] = 35
        return plain_grid(grid, stride, [start + stride], 0, exit_ + stride)
    # Open-cell bitmask; orientation chosen so the nearer endpoint has
    # the smaller bit index (smaller big ints while the wave is young).
    n = len(maze)
    tr = maze.translate(_TBL)
    if min(start, exit_) <= n - 1 - max(start, exit_):
        open_mask = int(tr[::-1], 2)
        rev = False
        hseg = (((open_mask << 1) ^ open_mask) & open_mask).bit_count()
        vseg = (((open_mask << stride) ^ open_mask) & open_mask).bit_count()
    else:
        open_mask = int(tr, 2)
        rev = True
        hseg = (((open_mask >> 1) ^ open_mask) & open_mask).bit_count()
        vseg = (((open_mask >> stride) ^ open_mask) & open_mask).bit_count()
    open_c = open_mask.bit_count()
    if open_c == cells:
        return manh
    seg_min = hseg if hseg < vseg else vseg
    if seg_min <= 2600 and seg_min * 50 <= open_c:
        translated = maze.translate(_STBL)
        if hseg <= vseg:
            lines = translated.split(b"\n")
            if sample_endpoints(lines) <= 16:
                ans = segment(lines, sr, sc, er, ec)
                if ans is not None:
                    return ans
        else:
            lines = [translated[c::stride] for c in range(width)]
            if sample_endpoints(lines) <= 16:
                ans = segment(lines, sc, sr, ec, er)
                if ans is not None:
                    return ans
    if open_c * 100 >= cells * 72:
        return bitset_solve(maze, stride, start, exit_, manh,
                            open_mask, rev, cells)
    # Neighbour masks: L bit set where the cell has an open left
    # neighbour, and so on (directions swap in reversed orientation).
    if rev:
        left = open_mask >> 1
        right = open_mask << 1
        up = open_mask >> stride
        down = open_mask << stride
    else:
        left = open_mask << 1
        right = open_mask >> 1
        up = open_mask << stride
        down = open_mask >> stride
    at_least3 = ((left & right & up) | (left & right & down) |
                 (left & up & down) | (right & up & down))
    junc_frac = (open_mask & at_least3).bit_count() / open_c
    if open_c * 100 < cells * 60:
        at_least2 = ((left & right) | (left & up) | (left & down) |
                     (right & up) | (right & down) | (up & down))
        dead_frac = (open_mask & ~at_least2).bit_count() / open_c
        if dead_frac > 0.15:
            return plain_probe(maze, stride, start, exit_)
        if junc_frac < 0.20:
            if junc_frac >= 0.07 and open_c * 100 >= cells * 48:
                return bidir(maze, stride, start, exit_)
            return plain_probe(maze, stride, start, exit_)
    return bitset_solve(maze, stride, start, exit_, manh,
                        open_mask, rev, cells)


def main():
    name = None
    for entry in os.listdir("/input"):
        if entry.endswith(".in"):
            name = entry
            break
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    if data.endswith(b"\n"):
        data = data[:-1]
    answers = [str(solve(maze)) for maze in data.split(b"\n\n")]
    with open("/output/" + name[:-3] + ".out", "w") as fh:
        fh.write("\n".join(answers) + "\n")


main()
