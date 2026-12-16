"""Fastest Python shortest paths for make.fun road networks.

Reads the single /input/<id>.in file, runs one multi-source Dijkstra
per map over flat counting-sorted edge arrays, and writes one
"reachable distance_sum" line per map to /output/<id>.out.

Speed choices, all standard library:
- every integer parsed in one pass with map(int, data.split());
- roads stored in flat arrays sorted by start node (counting sort),
  so relaxing a node is a tight slice scan with no tuple unpacking;
- heap entries packed as one integer, distance * 8192 + node
  (nodes are < 5000 < 8192), so heap comparisons are int compares;
- outdated heap entries skipped by comparing against dist[node].
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    it = iter(map(int, data.split()))
    nxt = it.__next__
    t = nxt()
    out = []
    append = out.append
    for _ in range(t):
        n = nxt()
        m = nxt()
        s = nxt()
        hubs = [nxt() for _ in range(s)]
        # Read roads once, counting out-degree per start node.
        deg = [0] * (n + 1)
        us = [0] * m
        vs = [0] * m
        ws = [0] * m
        for i in range(m):
            u = nxt()
            us[i] = u
            vs[i] = nxt()
            ws[i] = nxt()
            deg[u + 1] += 1
        # Counting sort: start[u]..start[u+1] is u's road slice.
        start = deg
        total = 0
        for i in range(n + 1):
            total += start[i]
            start[i] = total
        to = [0] * m
        wt = [0] * m
        cursor = start[:]
        for i in range(m):
            u = us[i]
            p = cursor[u]
            to[p] = vs[i]
            wt[p] = ws[i]
            cursor[u] = p + 1
        # Multi-source Dijkstra from all hubs at distance 0.
        dist = [INF] * n
        heap = []
        push = heappush
        pop = heappop
        for h in hubs:
            dist[h] = 0
            push(heap, h)  # packed: 0 * 8192 + h
        while heap:
            packed = pop(heap)
            d = packed >> 13  # 8192 == 2**13, so shifts unpack the entry
            u = packed & 8191
            if d != dist[u]:
                continue
            for p in range(start[u], start[u + 1]):
                v = to[p]
                nd = d + wt[p]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, nd * 8192 + v)
        reachable = 0
        dist_sum = 0
        for d in dist:
            if d != INF:
                reachable += 1
                dist_sum += d
        append(f"{reachable} {dist_sum}")
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as handle:
        data = handle.read()
    result = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as handle:
        handle.write(result)


if __name__ == "__main__":
    main()
