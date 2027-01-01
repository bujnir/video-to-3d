"""Remove the clouds that hang in the air of a trained splat, and put photo colours on the measured walls and floor.

Usage: python clean_splat.py room.splat results.tgz splat_view.json mesh.ply blocks.json photo_folder out_dir [metres_per_unit]
  results.tgz = distance maps from run_dense.py, mesh.ply = the surface built from them, blocks.json = the fitted shapes
Writes out_dir/room_clean.splat, clean_part0.bin, clean_part1.bin (the viewer's format, see ckpt_to_web.py) and clean_stats.json.

On blank walls the training often "paints" the wall in mid-air, close to the camera. From the photos' own positions that
looks right, from anywhere else it is a cloud. So a splat goes when photos look straight through its place, or when it is
far from every measured surface; the wall behind it gets flat splats with the colours the photos show there.
The cleaned model is clearer to walk around in, but matches the photos less closely from the spots they were taken from.
"""
import json, os, struct, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '3_gaussian_splat'))
from distances_for_training import read_distances, scale_between

splat, tgz, view, mesh, blocks, photos, out = sys.argv[1:8]
raw = np.fromfile(splat, np.uint8).reshape(-1, 32); geo = raw[:, :24].copy().view('<f4').reshape(-1, 6)
P, size, alpha = geo[:, :3].astype(float), geo[:, 3:], raw[:, 27] / 255
v = json.load(open(view)); b = json.load(open(blocks)); W, H, F = v['w'], v['h'], v['fx']
cams = [(c['name'], np.array(c['R']).reshape(3, 3), np.array(c['t'])) for c in v['cams']]; C = np.array([-R.T @ t for _, R, t in cams])
M = float(sys.argv[8]) if len(sys.argv) > 8 else 2.6 / b['wall_h']  # metres per unit; without a known scale, assume a normal ceiling
surf = o3d.io.read_triangle_mesh(mesh); surf.compute_triangle_normals(); surf.compute_vertex_normals()
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(surf)); T = lambda a: o3d.core.Tensor(np.ascontiguousarray(a, np.float32))

# ---- 1. per splat: photos that look through its place, photos that see a surface there, distance to the surface
depth, pose = read_distances(tgz); use = [i for i, c in enumerate(cams) if c[0] in depth and c[0] in pose]
if len(use) < max(10, .5 * len(cams)): sys.exit(f'distances for only {len(use)} of {len(cams)} photos')
k, err = scale_between(np.array([pose[cams[i][0]][9:12] for i in use]), C[use])
if k <= 0 or err > .05 * np.linalg.norm(C - C.mean(0), axis=1).max(): sys.exit('the cameras of the distance maps do not line up with the model')


def look(i):
    n, R, t = cams[i]; d = depth[n] * k; h, w = d.shape; X = P @ R.T + t; z = X[:, 2]; s = np.maximum(z, 1e-6)
    x = np.floor(X[:, 0] / s * F * w / W + w / 2); y = np.floor(X[:, 1] / s * F * h / H + h / 2)
    j = np.flatnonzero((z > .02) & (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)); x, y = x[j].astype(int), y[j].astype(int)
    lo = np.full(len(j), np.inf); hi = np.zeros(len(j))
    for p in (-1, 0, 1):
        for q in (-1, 0, 1): e = d[y + p, x + q]; lo = np.minimum(lo, e); hi = np.maximum(hi, e)
    g = lo > 0; j, lo, hi, z = j[g], lo[g], hi[g], z[j[g]]; m = np.maximum(.10 / M, .05 * z)
    return j[z < lo - m], j[(z > lo - m) & (z < hi + m)]


through, at = np.zeros(len(P), int), np.zeros(len(P), int)
with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
    for a, c in ex.map(look, use): through[a] += 1; at[c] += 1
near = scene.compute_closest_points(T(P)); away = np.linalg.norm(near['points'].numpy() - P, axis=1) * M
q = (raw[:, 28:32].astype(float) - 128) / 128; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
n = np.asarray(surf.triangle_normals)[near['primitive_ids'].numpy().astype(int)]; u = -q[:, 1:]
own = n + 2 * np.cross(u, np.cross(u, n) + q[:, :1] * n); sticks_out = np.sqrt(((own * size) ** 2).sum(1)) * M  # size along the surface's normal
room = P @ np.array([b['ax'], b['n'], b['az']]).T * M; height = room[:, 1] + b['d'] * M; inside = np.zeros(len(P), bool)
for x0, x1, z0, z1 in np.array(b.get('cells') or [b['room']]) * M: inside |= (room[:, 0] > x0) & (room[:, 0] < x1) & (room[:, 2] > z0) & (room[:, 2] < z1)
big, thin = size.max(1) * M, size.min(1) * M; frac = through / np.maximum(through + at, 1)
bad = ((through >= 3) & (frac > .6) & (away > .07)                                          # photos see through it
       | (away < .3) & (through + at >= 3) & (sticks_out > .05) & (alpha > .02)             # a blur sticking out of a surface
       | (cKDTree(C).query(P)[0] * M < .3)                                                  # where the phone itself was
       | (big > .10) & ((away > .15) | (thin > .05)) | (through >= 1) & (at == 0) & (away > .3) & (big > .05)
       | (away > .25) & (at <= 1) & inside & (height > .1))                                 # in the room, far from any surface
if bad.mean() > .7: sys.exit('the distances would remove most of the model; keeping it as trained')

# ---- 2. flat splats on the measured surface, coloured from the photos that see them best
gap = .018 / M; area = surf.get_surface_area(); gap = max(gap, (area / 600_000) ** .5)
pc = surf.sample_points_uniformly(int(area / gap ** 2 * 6)).voxel_down_sample(gap); X = np.asarray(pc.points); N = np.asarray(pc.normals); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def colours(i):
    name, R, t = cams[i]; f = os.path.join(photos, name)
    if not os.path.exists(f): return None
    Y = X @ R.T + t; z = Y[:, 2]; s = np.maximum(z, 1e-6); x, y = (Y[:, 0] / s * F / W + .5), (Y[:, 1] / s * F / H + .5)
    j = np.flatnonzero((z > .05) & (x > .005) & (x < .995) & (y > .005) & (y < .995)); d = X[j] - C[i]; L = np.linalg.norm(d, axis=1); face = -(N[j] * d).sum(1) / L
    g = face > .1; j, d, L, face = j[g], d[g], L[g], face[g]
    hit = scene.cast_rays(T(np.concatenate([np.broadcast_to(C[i], d.shape), d / L[:, None]], 1)))['t_hit'].numpy(); g = hit > L - .04 / M; j, L, face = j[g], L[g], face[g]
    im = Image.open(f).convert('RGB'); im = np.asarray(im.resize((max(1, im.width // 3), max(1, im.height // 3)), Image.BOX), np.float32)
    return j, (face / L ** 2) ** 2, im[(y[j] * im.shape[0]).astype(int), (x[j] * im.shape[1]).astype(int)]


total, weight, seen = np.zeros((len(X), 3)), np.zeros(len(X)), np.zeros(len(X), int)
with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
    for r in ex.map(colours, range(len(cams))):
        if r: j, w, p = r; total[j] += w[:, None] * p; weight[j] += w; seen[j] += 1
g = seen >= 2; X, N, rgb = X[g], N[g], total[g] / weight[g, None]
turn = np.concatenate([1 + N[:, 2:], np.cross(np.broadcast_to([0, 0, 1.], N.shape), N)], 1); turn[turn[:, 0] < 1e-4] = [0, 1, 0, 0]; turn /= np.linalg.norm(turn, axis=1, keepdims=True)
new = np.zeros((len(X), 32), np.uint8); flat = np.tile([gap * .85, gap * .85, .002 / M], (len(X), 1))
new[:, :24] = np.concatenate([X - N * .04 / M, flat], 1).astype('<f4').view(np.uint8).reshape(-1, 24)  # 4 cm behind, so trained detail stays in front
new[:, 24:27] = rgb.clip(0, 255); new[:, 27] = 250; new[:, 28:32] = np.round(turn * 128 + 128).clip(0, 255)

# ---- 3. write
os.makedirs(out, exist_ok=True); A = np.concatenate([raw[~bad], new]); A.tofile(f'{out}/room_clean.splat')
g = A[:, :24].copy().view('<f4').reshape(-1, 6); lo, hi = np.percentile(g[:, :3], [.05, 99.95], axis=0); keep = (A[:, 27] >= 2) & ((g[:, :3] >= lo) & (g[:, :3] <= hi)).all(1); A, g = A[keep], g[keep]
ls = np.log(np.maximum(g[:, 3:], 1e-7)); s0, s1 = np.percentile(ls, [.01, 99.99])
pos = np.round((g[:, :3] - lo) / (hi - lo) * 65535).clip(0, 65535).astype('<u2'); ls = np.round((ls - s0) / (s1 - s0) * 255).clip(0, 255).astype(np.uint8)
for part, j in enumerate(np.array_split(np.random.default_rng(0).permutation(len(A)), 2)):
    j = np.sort(j)
    with open(f'{out}/clean_part{part}.bin', 'wb') as f: f.write(struct.pack('<II3f3f2f8x', len(j), 1, *lo, *hi, s0, s1) + pos[j].tobytes() + ls[j].tobytes() + A[j, 28:32].tobytes() + A[j, 24:28].tobytes())
stats = {'removed': int(bad.sum()), 'removed_share': round(float(bad.mean()), 3), 'painted': len(new), 'shown': len(A)}
json.dump(stats, open(f'{out}/clean_stats.json', 'w')); print(stats)
