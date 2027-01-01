"""Use measured distance maps (DMap or MapAnything) in the gsplat training, so walls end up on the walls and not in mid-air.

Usage: python distances_for_training.py data dense.tgz path/to/gsplat/examples
Runs on the GPU machine before simple_trainer.py (train_job.sh), only when dense.tgz was uploaded.
  1. bring the distances to the scale of our cameras, keep those that at least 3 of the 14 nearest photos confirm
  2. write data/dense.npz: per training photo a sample of points (for the trainer's depth loss), plus a thinned set to start from
  3. teach gsplat's COLMAP reader to add them, after it has normalised the scene: added earlier, they would move the whole
     model away from the cameras in splat_view.json. Without data/dense.npz the patched reader works as before.
Photos kept out of the training (every 8th) give no points and no colours, so the quality numbers stay honest.
Lens distortion is ignored: about 2 px in the corners of a recorder photo.
"""
import io, os, struct, sys, tarfile
import numpy as np

PER_PHOTO, NEIGHBOURS, AGREE, CLOSE = 3000, 14, 3, .03


def read_cameras(folder):
    """{photo: (R, t, K, width, height)}, world to camera, from cameras.bin and images.bin as pack_for_gpu.py writes them."""
    focal = {0: (0, 0, 1, 2), 1: (0, 1, 2, 3), 2: (0, 0, 1, 2), 3: (0, 0, 1, 2), 4: (0, 1, 2, 3), 5: (0, 1, 2, 3)}
    n_par = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}; cams, out = {}, {}
    with open(f'{folder}/cameras.bin', 'rb') as f:
        for _ in range(struct.unpack('<Q', f.read(8))[0]):
            cid, model, w, h = struct.unpack('<iiQQ', f.read(24)); p = struct.unpack(f'<{n_par[model]}d', f.read(8 * n_par[model]))
            fx, fy, cx, cy = (p[i] for i in focal[model]); cams[cid] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), w, h
    with open(f'{folder}/images.bin', 'rb') as f:
        for _ in range(struct.unpack('<Q', f.read(8))[0]):
            _, a, b, c, d, *t, cid = struct.unpack('<i4d3di', f.read(64)); name = b''
            while (ch := f.read(1)) != b'\0': name += ch
            f.seek(24 * struct.unpack('<Q', f.read(8))[0], 1)
            R = np.array([[1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c)], [2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)],
                          [2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)]])
            out[name.decode()] = (R, np.array(t), *cams[cid])
    return out


def read_distances(tgz):
    depth, pose = {}, {}
    with tarfile.open(tgz) as t:
        for m in t:
            if m.name.endswith('.npy'): depth[m.name.replace('\\', '/').split('depth/')[-1][:-4]] = np.load(io.BytesIO(t.extractfile(m).read())).astype(np.float32)
            elif m.name.endswith('poses.npz'):
                z = np.load(io.BytesIO(t.extractfile(m).read())); pose = {str(n): p for n, p in zip(z['names'], z['world_from_cam'])}
    return depth, pose


def scale_between(A, B):
    """Factor from the units of camera centres A to those of B, ignoring badly placed cameras; and the remaining error."""
    good = np.ones(len(A), bool)
    for _ in range(2):
        ma, mb = A[good].mean(0), B[good].mean(0); a, b = A[good] - ma, B[good] - mb; U, D, Vt = np.linalg.svd(b.T @ a)
        s = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))]); c = (D * s).sum() / (a ** 2).sum()
        err = np.linalg.norm(c * (A - ma) @ (U * s @ Vt).T + mb - B, axis=1); good = err <= max(3 * np.median(err), 1e-9)
    return c, float(np.median(err))


def sample(cams, depth, pose, photo):
    """photo(name) -> RGB array. Returns {name: (points, colours)} in COLMAP's world for the training photos."""
    every = sorted(cams); names = [n for n in every if n in depth and n in pose]
    if len(names) < max(10, .5 * len(every)): raise SystemExit(f'distances for only {len(names)} of {len(every)} photos')
    C = {n: -cams[n][0].T @ cams[n][1] for n in names}; B = np.array([C[n] for n in names]); A = np.array([pose[n][9:12] for n in names])
    c, err = scale_between(A, B); spread = np.linalg.norm(B - B.mean(0), axis=1).max()
    if not np.isfinite(c) or c <= 0 or err > .05 * spread: raise SystemExit('the cameras of the distance maps do not line up with ours')
    D = {n: depth[n] * c for n in names}; Z = np.array([cams[n][0][2] for n in names]); rng = np.random.default_rng(0); out, share = {}, []
    test = set(every[::8])
    for i, n in enumerate(names):
        if n in test: continue
        R, t, K, W, H = cams[n]; d = D[n]; h, w = d.shape; v, u = np.nonzero(d > 0)
        if not len(u): continue
        pick = rng.choice(len(u), min(len(u), 3 * PER_PHOTO), replace=False); u, v = u[pick], v[pick]; z = d[v, u]
        px, py = (u + .5) * W / w, (v + .5) * H / h
        X = (np.stack([(px - K[0, 2]) / K[0, 0] * z, (py - K[1, 2]) / K[1, 1] * z, z], 1) - t) @ R
        near = np.linalg.norm(B - B[i], axis=1) / spread + (1 - Z @ Z[i]); near[i] = 99; ok = np.zeros(len(X), int)
        for j in np.argsort(near)[:NEIGHBOURS]:
            Rj, tj, Kj, Wj, Hj = cams[names[j]]; dj = D[names[j]]; hj, wj = dj.shape; Y = X @ Rj.T + tj; zj = np.maximum(Y[:, 2], 1e-6)
            a = np.floor((Y[:, 0] / zj * Kj[0, 0] + Kj[0, 2]) * wj / Wj); b = np.floor((Y[:, 1] / zj * Kj[1, 1] + Kj[1, 2]) * hj / Hj)
            g = (Y[:, 2] > 1e-6) & (a >= 0) & (a < wj) & (b >= 0) & (b < hj); q = np.zeros(len(X)); q[g] = dj[b[g].astype(int), a[g].astype(int)]
            ok += g & (np.abs(q - Y[:, 2]) < CLOSE * zj)
        keep = np.flatnonzero(ok >= AGREE); share.append(len(keep) / len(X)); keep = keep[:PER_PHOTO]
        if len(keep) < 50: continue
        im = photo(n); ih, iw = im.shape[:2]
        out[n] = X[keep], im[np.minimum((py[keep] * ih / H).astype(int), ih - 1), np.minimum((px[keep] * iw / W).astype(int), iw - 1)]
    if len(out) < 10: raise SystemExit('too few confirmed distances')
    print(f'distances for {len(out)} training photos, {100 * np.mean(share):.0f}% confirmed by {AGREE}+ other photos, cameras differ by {100 * err / spread:.1f}% of the path size', flush=True)
    return out, spread


PARSER_OLD = '        self.image_names = image_names  # List[str], (num_images,)\n'
PARSER_NEW = '''        self.dense_seen = {}  # video-to-3d: measured distances
        dense_file = os.path.join(data_dir, "dense.npz")
        if os.path.exists(dense_file):
            dense = np.load(dense_file)
            seen = transform_points(transform, dense["seen"]).astype(np.float32)
            start = transform_points(transform, dense["start"]).astype(np.float32)
            self.dense_seen = {str(n): seen[a:b] for n, a, b in zip(dense["names"], dense["first"][:-1], dense["first"][1:])}
            points = np.concatenate([points, start]).astype(np.float32)
            points_rgb = np.concatenate([points_rgb, dense["start_rgb"]]).astype(np.uint8)
            points_err = np.concatenate([points_err, np.zeros(len(start), np.float32)])
            print(f"[Parser] {len(start)} measured points added, {len(seen)} distances to check against.")
'''
DATA_OLD = '''            point_indices = self.parser.point_indices[image_name]
            points_world = self.parser.points[point_indices]
'''
DATA_NEW = '''            points_world = self.parser.dense_seen.get(image_name)
            if points_world is None:
                points_world = self.parser.points[self.parser.point_indices.get(image_name, np.zeros(0, int))]
'''


def patch(examples):
    p = os.path.join(examples, 'datasets', 'colmap.py'); s = open(p, encoding='utf-8').read()
    if 'self.dense_seen = {}' in s: return
    if s.count(PARSER_OLD) != 1 or s.count(DATA_OLD) != 1: raise SystemExit('this gsplat version reads COLMAP data differently')
    s = s.replace(PARSER_OLD, PARSER_NEW + PARSER_OLD).replace(DATA_OLD, DATA_NEW)
    open(p + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(p + '.new', p)


def main(data, tgz, examples):
    from PIL import Image
    got, spread = sample(read_cameras(f'{data}/sparse/0'), *read_distances(tgz), lambda n: np.asarray(Image.open(f'{data}/images/{n}').convert('RGB')))
    names = sorted(got); X = np.concatenate([got[n][0] for n in names]); col = np.concatenate([got[n][1] for n in names])
    _, one = np.unique(np.floor(X / (spread * .006)).astype(np.int64), axis=0, return_index=True)  # one point per ~2 cm in a normal room
    patch(examples)
    np.savez(f'{data}/dense.npz', names=names, first=np.r_[0, np.cumsum([len(got[n][0]) for n in names])], seen=X, start=X[one], start_rgb=col[one])
    print(f'{len(X)} distances, {len(one)} points to start from', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 4: sys.exit(__doc__)
    main(*sys.argv[1:])
