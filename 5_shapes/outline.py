"""Room outline from the surface: any shape made of straight walls at right angles (L, T, niches), not just a rectangle.

1. wall lines: peaks in the positions of tall vertical surfaces, along each room axis
2. the lines cut the plan into cells; rays from the cameras to the surface show which cells are open space
3. a minimum cut picks the cells inside the room: open cells in, unseen cells out, and borders
   prefer to run where a wall was really seen
"""
import numpy as np
import open3d as o3d
from scipy import ndimage

BIN = 0.03


def _lines(pos, lo, hi):
    """positions of walls facing one axis"""
    h, e = np.histogram(pos, np.arange(lo, hi + 0.02, 0.02))
    h = ndimage.gaussian_filter1d(h.astype(float), 1)
    out = []
    for i in np.argsort(-h):
        if h[i] < 0.025 * h.max(): break      # short walls count too
        c = (e[i] + e[i + 1]) / 2
        if all(abs(c - o) > 0.12 for o in out): out.append(c)
    return sorted(out)


def _open_space(mesh, view, frame, xe, ze, top):
    """share of plan bins crossed by camera rays before they hit the surface, as a count per bin"""
    ax, n, az, d = frame
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    u, v = np.meshgrid(np.linspace(0, view['w'], 24), np.linspace(0, view['h'], 40))
    D = np.stack([(u - view['w'] / 2) / view['fx'], (v - view['h'] / 2) / view['fx'], np.ones_like(u)], -1).reshape(-1, 3)
    grid = np.zeros((len(xe) - 1, len(ze) - 1)); cams = []
    for c in view['cams']:
        Rm = np.array(c['R']).reshape(3, 3); o = -Rm.T @ np.array(c['t']); w = D @ Rm
        cams.append([o @ ax, o @ az])
        t = sc.cast_rays(o3d.core.Tensor(np.c_[np.tile(o, (len(w), 1)), w].astype(np.float32)))['t_hit'].numpy()
        k = np.isfinite(t); w, t = w[k], t[k]
        if not len(t): continue
        p = o + w[:, None] * (t[:, None] * np.linspace(0, 0.97, 160))[..., None]
        y = p @ n + d; ok = (y > 0) & (y < top)
        g, _, _ = np.histogram2d((p @ ax)[ok], (p @ az)[ok], [xe, ze]); grid += g > 0     # number of photos that see through this bin
    return grid, np.array(cams)


def find(mesh, P, N, view, ax, n, az, d, top):
    """-> dict(cells=[x0,x1,z0,z1 boxes], walls=[...], seen=share of the outline backed by a wall) or None"""
    import networkx as nx
    X, Y, Z = P @ ax, P @ n + d, P @ az
    tall = (Y > 0.55 * top) & (Y < 0.95 * top) & (np.abs(N @ n) < 0.25)
    fx, fz = tall & (np.abs(N @ ax) > 0.9), tall & (np.abs(N @ az) > 0.9)
    if fx.sum() < 500 or fz.sum() < 500: return None
    bx, bz = [np.percentile(v, [0.3, 99.7]) for v in (X, Z)]
    lx, lz = _lines(X[fx], *bx), _lines(Z[fz], *bz)
    if len(lx) < 2 or len(lz) < 2: return None
    gx, gz = [np.r_[l[0] - 0.4, l, l[-1] + 0.4] for l in (np.array(lx), np.array(lz))]
    xe, ze = np.arange(gx[0], gx[-1] + BIN, BIN), np.arange(gz[0], gz[-1] + BIN, BIN)
    grid, cams = _open_space(mesh, view, (ax, n, az, d), xe, ze, top)
    free = grid >= 3
    cx, cz = (xe[:-1] + xe[1:]) / 2, (ze[:-1] + ze[1:]) / 2

    def cover(along, across, line, a, b):      # share of a border that has tall wall surface on it
        k = np.abs(across - line) < 0.07
        h, _ = np.histogram(along[k], np.linspace(a, b, max(2, int(round((b - a) / 0.05)) + 1)))
        return float((h >= 3).mean())

    G = nx.DiGraph(); nxc, nzc = len(gx) - 1, len(gz) - 1; covx, covz = {}, {}
    for i in range(nxc):
        for j in range(nzc):
            x0, x1, z0, z1 = gx[i], gx[i + 1], gz[j], gz[j + 1]; A = (x1 - x0) * (z1 - z0)
            m = free[(cx > x0) & (cx < x1)][:, (cz > z0) & (cz < z1)]; f = float(m.mean()) if m.size else 0
            rim = i in (0, nxc - 1) or j in (0, nzc - 1)
            G.add_edge('in', (i, j), capacity=0 if rim else 3 * A * f)
            G.add_edge((i, j), 'out', capacity=1e6 if rim else 1.0 * A * (1 - f))
            if i + 1 < nxc:
                covx[i, j] = cover(Z[fx], X[fx], x1, z0, z1); w = (z1 - z0) * (1.05 - covx[i, j])
                G.add_edge((i, j), (i + 1, j), capacity=w); G.add_edge((i + 1, j), (i, j), capacity=w)
            if j + 1 < nzc:
                covz[i, j] = cover(X[fz], Z[fz], z1, x0, x1); w = (x1 - x0) * (1.05 - covz[i, j])
                G.add_edge((i, j), (i, j + 1), capacity=w); G.add_edge((i, j + 1), (i, j), capacity=w)
    _, (inside, _) = nx.minimum_cut(G, 'in', 'out')
    M = np.zeros((nxc, nzc), bool)
    for c in inside - {'in'}: M[c] = True
    lab, k = ndimage.label(M)
    if not k: return None
    M = lab == 1 + np.argmax([(np.outer(np.diff(gx), np.diff(gz)) * (lab == q)).sum() for q in range(1, k + 1)])
    M = ndimage.binary_fill_holes(M)
    ci, cj = np.searchsorted(gx, cams[:, 0]) - 1, np.searchsorted(gz, cams[:, 1]) - 1
    ok = (ci >= 0) & (ci < nxc) & (cj >= 0) & (cj < nzc)
    held = M[np.clip(ci, 0, nxc - 1), np.clip(cj, 0, nzc - 1)] & ok

    walls = []                                  # straight runs of the border; side = the direction that is outside
    for side, di, dj in (('x0', -1, 0), ('x1', 1, 0), ('z0', 0, -1), ('z1', 0, 1)):
        E = M & ~np.roll(M, (-di, -dj), (0, 1))
        for q in range(E.shape[0] if di else E.shape[1]):
            row = E[q] if di else E[:, q]; g = gz if di else gx; r = 0
            while r < len(row):
                if not row[r]: r += 1; continue
                s = r
                while r < len(row) and row[r]: r += 1
                at = (gx if di else gz)[q + (di + dj > 0)]
                cv = [(covx[q - (di < 0), t] if di else covz[t, q - (dj < 0)], g[t + 1] - g[t]) for t in range(s, r)]
                walls.append(dict(side=side, at=at, a=g[s], b=g[r], seen=sum(c * l for c, l in cv) / sum(l for _, l in cv),
                                  # does the room continue past this end (inner corner) or stop (outer corner)?
                                  inner_a=bool(M[q + di, s - 1] if di else M[s - 1, q + dj]), inner_b=bool(M[q + di, r] if di else M[r, q + dj])))
    cells, left = [], M.copy()                  # floor as a few rectangles
    while left.any():
        i, j = np.argwhere(left)[0]; j1 = j
        while j1 < nzc and left[i, j1]: j1 += 1
        i1 = i
        while i1 < nxc and left[i1, j:j1].all(): i1 += 1
        left[i:i1, j:j1] = False; cells.append([gx[i], gx[i1], gz[j], gz[j1]])
    L = sum(w['b'] - w['a'] for w in walls)
    return dict(cells=cells, walls=walls, seen=sum(w['seen'] * (w['b'] - w['a']) for w in walls) / L, cams_inside=float(held.mean()), lines=(lx, lz))
