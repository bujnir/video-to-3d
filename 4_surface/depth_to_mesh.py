"""Distance maps from DMap or MapAnything -> smooth surface mesh, in the splat's coordinates (same outputs as splat_to_mesh.py).

Usage: python depth_to_mesh.py results.tgz splat_view.json out_dir [voxel] [--method dmap|mapanything]
  1. line the cameras of the distance maps up with the splat's cameras (one scale + rotation + shift)
  2. keep a distance only where at least 3 of the 14 nearest photos agree with it (within 3%)
  3. fuse all distance maps into one volume (Open3D VoxelBlockGrid) and extract the surface
  4. drop small loose pieces, smooth lightly
Fails (so the pipeline can fall back to splat_to_mesh.py) when the cameras do not line up or the surface is empty.
"""
import io, json, os, sys, tarfile, time
import numpy as np
import open3d as o3d
import open3d.core as oc
from PIL import Image
from scipy.ndimage import median_filter

a = sys.argv[1:]; method = 'dmap'
if '--method' in a:
    k = a.index('--method'); method = a[k + 1]; del a[k:k + 2]
src, view_path, out = a[:3]; voxel = float(a[3]) if len(a) > 3 else 0.0095
os.makedirs(out, exist_ok=True); t0 = time.time()
view = json.load(open(view_path)); cams = {c['name']: c for c in view['cams']}

# ---- 1. read, and move into the splat's coordinates
depth = {}
with tarfile.open(src) as t:
    for m in t:
        if m.name.endswith('.npy'): depth[m.name.replace('\\', '/').split('depth/')[-1][:-4]] = np.load(io.BytesIO(t.extractfile(m).read()))
        elif m.name.endswith('poses.npz'): pz = np.load(io.BytesIO(t.extractfile(m).read()))
names = [str(n) for n in pz['names']]; pose = dict(zip(names, pz['world_from_cam']))
names = [n for n in names if n in cams and n in depth]
if len(names) < max(10, 0.5 * len(cams)): sys.exit(f'{method} placed only {len(names)} of {len(cams)} photos')
A = np.array([pose[n][9:12] for n in names])
B = np.array([-np.array(cams[n]['R']).reshape(3, 3).T @ np.array(cams[n]['t']) for n in names])
def similarity(A, B):
    a, b = A.mean(0), B.mean(0); U, D, Vt = np.linalg.svd((B - b).T @ (A - a) / len(A))
    s = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); Q = U @ s @ Vt
    c = (D * np.diag(s)).sum() / ((A - a) ** 2).sum(1).mean(); return c, Q, b - c * Q @ a
c, Q, sh = similarity(A, B); err = np.linalg.norm(c * A @ Q.T + sh - B, axis=1)
good = err <= max(3 * np.median(err), 1e-6)  # once more without the worst cameras
c, Q, sh = similarity(A[good], B[good]); err = np.linalg.norm(c * A @ Q.T + sh - B, axis=1)
spread = np.linalg.norm(B - B.mean(0), axis=1).max()
print(f'{len(names)} photos; {method} and splat cameras differ by {np.median(err):.4f} (median, path size {spread:.2f})')
if np.median(err) > 0.05 * spread: sys.exit(f'the cameras from {method} do not line up with the splat')
T, D = [], []
for n in names:
    M = np.eye(4); M[:3, :3] = Q @ pose[n][:9].reshape(3, 3); M[:3, 3] = c * Q @ pose[n][9:12] + sh
    T.append(M); D.append((depth[n] * c).astype(np.float32))
h, w = D[0].shape; fx = view['fx'] * w / view['w']; fy = view.get('fy', view['fx']) * h / view['h']
u, v = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5); ray = np.stack([(u - w / 2) / fx, (v - h / 2) / fy, np.ones_like(u)], -1)
C, Z = np.array([M[:3, 3] for M in T]), np.array([M[:3, 2] for M in T])

# ---- 2 + 3. check against the neighbours, fuse
far = float(np.percentile(np.concatenate([d[::4, ::4].ravel() for d in D]), 99.5)); UP = 4
vol = o3d.t.geometry.VoxelBlockGrid(('tsdf', 'weight'), (oc.float32, oc.float32), ((1), (1)), voxel, 16, 60000, oc.Device('CPU:0'))
K = oc.Tensor(np.array([[fx * UP, 0, w * UP / 2 - .5], [0, fy * UP, h * UP / 2 - .5], [0, 0, 1.]]))
big = lambda a, f: np.asarray(Image.fromarray(a).resize((w * UP, h * UP), f))
agree = []
for i in range(len(names)):
    X = (ray * D[i][..., None]) @ T[i][:3, :3].T + T[i][:3, 3]; ok = np.zeros((h, w), int)
    near = np.linalg.norm(C - C[i], axis=1) / spread + (1 - Z @ Z[i]); near[i] = 99
    for j in np.argsort(near)[:14]:
        Y = (X - T[j][:3, 3]) @ T[j][:3, :3]; z = Y[..., 2]; zs = np.maximum(z, 1e-3)
        a, b = np.floor(Y[..., 0] / zs * fx + w / 2).astype(int), np.floor(Y[..., 1] / zs * fy + h / 2).astype(int)
        g = (z > 1e-3) & (a >= 0) & (a < w) & (b >= 0) & (b < h)
        ok += g & (np.abs(D[j][b.clip(0, h - 1), a.clip(0, w - 1)] - z) < .03 * z)
    m = (ok >= 3) & (D[i] > 0); agree.append(m.mean())
    med = median_filter(D[i], 5); d = np.where(m & (np.abs(D[i] - med) <= .05 * med), D[i], 0).astype(np.float32)
    dn, dl = big(d, Image.NEAREST), big(D[i], Image.BILINEAR)
    d = np.where((dn > 0) & (np.abs(dl - dn) < .04 * dn), dl, 0).astype(np.float32)  # smooth inside surfaces, cut at edges
    if not (d > 0).any(): continue
    im, E = o3d.t.geometry.Image(oc.Tensor(np.ascontiguousarray(d))), oc.Tensor(np.linalg.inv(T[i]))
    vol.integrate(vol.compute_unique_block_coordinates(im, K, E, 1., far, 4.), im, K, E, 1., far, 4.)
print(f'distances confirmed by 3+ other photos: {100 * np.mean(agree):.0f}%  {time.time() - t0:.0f}s')
mesh = vol.extract_triangle_mesh(3.).to_legacy(); n_raw = len(mesh.triangles)
if n_raw < 1000: sys.exit('the fused surface is empty')

# ---- 4. clean up
cl, n_tri, _ = mesh.cluster_connected_triangles()
mesh.remove_triangles_by_mask(np.asarray(n_tri)[np.asarray(cl)] < 0.001 * n_raw); mesh.remove_unreferenced_vertices()
mesh = mesh.filter_smooth_taubin(10)
if len(mesh.triangles) > 800_000: mesh = mesh.simplify_quadric_decimation(800_000)
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices(); mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(f'{out}/mesh.ply', mesh)
stats = {'method': method, 'photos': len(names), 'confirmed': round(float(np.mean(agree)), 3), 'camera_difference': round(float(np.median(err)), 5), 'voxel': voxel,
         'triangles_raw': n_raw, 'triangles': len(mesh.triangles), 'vertices': len(mesh.vertices), 'seconds': round(time.time() - t0)}
json.dump(stats, open(f'{out}/mesh_stats.json', 'w')); print(stats)
