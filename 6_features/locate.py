"""Step 6b: place the 2D finds from detect.py in 3D and merge them into one marker per real object.

Usage: python locate.py detections_2d.json splat_view.json mesh.ply img_dir out_dir [blocks.json]
  mesh.ply     the smooth surface from step 4 (splat space, work/mesh/mesh.ply)
  blocks.json  optional, from step 5: adds room coordinates and height above the floor
Writes out_dir/features.json, features.csv and thumbs/<id>.jpg (best photo crop of each object).

How it works:
  1. for every 2D box, cast a small grid of rays from that photo's camera through the box onto the
     surface mesh; the median hit is the object's 3D position, the box width at that depth its size
  2. finds of the same feature that land close together (from different photos) are one object
  3. an object is kept when enough photos found it (min_views) and, of the photos that could see
     that spot without anything in the way, a fair share found it (min_ratio). A one-off false alarm
     in one frame of a spot seen by twenty frames is dropped.
Positions are in the model's relative units, like the rest of the pipeline.
"""
import csv, json, re, shutil, sys
from pathlib import Path
import numpy as np
import open3d as o3d
from PIL import Image

det_path, view_path, mesh_path, img_dir, out = sys.argv[1:6]
blocks = json.load(open(sys.argv[6])) if len(sys.argv) > 6 and Path(sys.argv[6]).exists() else None
out = Path(out); shutil.rmtree(out / 'thumbs', ignore_errors=True); (out / 'thumbs').mkdir(parents=True)
D = json.load(open(det_path)); V = json.load(open(view_path))
feats = {f['name']: f for f in D['config']['features']}
cams = {c['name']: (k, np.array(c['R'], float).reshape(3, 3), np.array(c['t'], float)) for k, c in enumerate(V['cams'])}
f0, W0, H0 = V['fx'], V['w'], V['h']

mesh = o3d.io.read_triangle_mesh(mesh_path)
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
verts = np.asarray(mesh.vertices)
extent = float(np.linalg.norm(np.percentile(verts, 98, 0) - np.percentile(verts, 2, 0)))
wall_h = blocks['wall_h'] if blocks else None
r_min = 0.08 * wall_h if wall_h else 0.025 * extent  # objects closer than this are the same object


def cast(o, d):
    r = np.hstack([np.broadcast_to(o, d.shape), d]).astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()


def intr(fr):
    s = fr['w'] / W0  # frames may be at another size than the camera file
    return f0 * s, fr['w'] / 2, fr['h'] / 2


# ---- 1. every 2D box -> one 3D point
pts = []
for fr in D['frames']:
    if fr['name'] not in cams or not fr['dets']: continue
    k, R, t = cams[fr['name']]; C = -R.T @ t; f, cx, cy = intr(fr)
    for x in fr['dets']:
        x0, y0, x1, y1 = x['box']; mx, my = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
        u, v = np.meshgrid(np.linspace(x0 + mx, x1 - mx, 5), np.linspace(y0 + my, y1 - my, 5))
        d = np.stack([(u.ravel() - cx) / f, (v.ravel() - cy) / f, np.ones(u.size)], 1) @ R  # rows: R.T @ ray
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        th = cast(C, d); ok = np.isfinite(th)
        if ok.sum() < 5: continue  # box points at nothing in the model (outside it, or a hole)
        P = np.median(C + d[ok] * th[ok, None], 0)
        z = (R @ P + t)[2]
        pts.append({'feature': x['feature'], 'frame': fr['name'], 'cam': k, 'score': x['score'], 'box': x['box'],
                    'P': P, 'size': max(x1 - x0, y1 - y0) * z / f})
print(f'{len(pts)} finds placed in 3D')


def visible_from(P, size):
    """frames whose camera sees point P with nothing in front of it"""
    n = 0
    for name, (k, R, t) in cams.items():
        pc = R @ P + t
        if pc[2] <= 0: continue
        u, v = f0 * pc[0] / pc[2] + W0 / 2, f0 * pc[1] / pc[2] + H0 / 2
        if not (0 <= u < W0 and 0 <= v < H0): continue
        C = -R.T @ t; dist = np.linalg.norm(P - C)
        th = cast(C, ((P - C) / dist)[None])[0]
        if th >= dist - max(0.08 * dist, size): n += 1
    return n


# ---- 2+3. merge per feature, then keep the well-supported objects
objects, rejected = [], []
for name, cfg in feats.items():
    mine = sorted([p for p in pts if p['feature'] == name], key=lambda p: -p['score'])
    clusters = []
    for p in mine:
        best, bd = None, None
        for c in clusters:
            dd = np.linalg.norm(p['P'] - c['P'])
            if dd < max(r_min, 0.75 * max(p['size'], c['size'])) and (bd is None or dd < bd): best, bd = c, dd
        if best is None: clusters.append({'members': [p], 'P': p['P'], 'size': p['size']})
        else:
            best['members'].append(p)
            best['P'] = np.median([m['P'] for m in best['members']], 0); best['size'] = float(np.median([m['size'] for m in best['members']]))
    # big objects (a TV) can split into two groups when their rays land on different parts; join those
    merged = True
    while merged:
        merged = False
        for a in clusters:
            for b in clusters:
                if a is not b and np.linalg.norm(a['P'] - b['P']) < max(a['size'], b['size']):
                    a['members'] += b['members']; clusters.remove(b); merged = True
                    a['P'] = np.median([m['P'] for m in a['members']], 0); a['size'] = float(np.median([m['size'] for m in a['members']]))
                    break
            if merged: break
    slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')
    for c in clusters:
        views = len({m['frame'] for m in c['members']})
        vis = max(views, visible_from(c['P'], c['size']))
        def framing(m):  # best photo: high score, object well inside the frame (the viewer crops the photo's top and bottom)
            b = m['box']; dx = abs((b[0] + b[2]) / 2 / W0 - 0.5) * 2; dy = abs((b[1] + b[3]) / 2 / H0 - 0.5) * 2
            return m['score'] * (1 - 0.6 * max(dx, dy) ** 2)
        top = max(c['members'], key=framing)
        o = {'feature': name, 'colour': cfg.get('colour', '#E5484D'), 'position': np.round(c['P'], 4).tolist(),
             'size': round(c['size'], 4), 'views': views, 'visible_in': vis, 'seen_ratio': round(views / vis, 2),
             'score': round(float(np.mean(sorted([m['score'] for m in c['members']])[-5:])), 3),
             'best': {'frame': top['frame'], 'cam_index': top['cam'], 'box': top['box'], 'score': top['score']},
             'finds': [{'frame': m['frame'], 'box': m['box'], 'score': m['score']} for m in c['members']][:60]}
        need_views, need_ratio = cfg.get('min_views', 2), cfg.get('min_ratio', 0.25)
        why = (f'seen in {views} photo(s), needs {need_views}' if views < need_views else
               f'found in only {views} of {vis} photos that see the spot' if views / vis < need_ratio else None)
        if why: rejected.append({'feature': name, 'position': o['position'], 'views': views, 'visible_in': vis, 'score': o['score'], 'why': why}); continue
        # 'high': strong, consistent finds. 'check': plausible but weaker; worth a human look
        o['confidence'] = 'high' if o['score'] >= cfg.get('high_score', 0.4) and o['seen_ratio'] >= 0.5 else 'check'
        o['id'] = f'{slug}-{sum(1 for x in objects if x["feature"] == name) + 1}'
        if blocks:
            ax, n, az = (np.array(blocks[k]) for k in ('ax', 'n', 'az'))
            y = float(c['P'] @ n + blocks['d'])
            o['room'] = {'x': round(float(c['P'] @ ax), 3), 'y': round(y, 3), 'z': round(float(c['P'] @ az), 3),
                         'height_of_wall': round(y / wall_h, 2)}
        # thumbnail: the best photo, cropped around the box
        im = Image.open(Path(img_dir) / top['frame']).convert('RGB')
        x0, y0, x1, y1 = top['box']; pad = max(24, 0.6 * max(x1 - x0, y1 - y0))
        th = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)))
        th.thumbnail((220, 220)); th.save(out / 'thumbs' / f"{o['id']}.jpg", quality=88)
        o['thumb'] = f"thumbs/{o['id']}.jpg"
        objects.append(o)

objects.sort(key=lambda o: (o['feature'], o['confidence'] != 'high', -o['score']))
for n in feats:  # number in display order
    for k, o in enumerate([o for o in objects if o['feature'] == n], 1):
        new = re.sub(r'-\d+$', f'-{k}', o['id']); (out / 'thumbs' / f"{o['id']}.jpg").rename(out / 'thumbs' / f'{new}.tmp')
        o['id'], o['thumb'] = new, f'thumbs/{new}.jpg'
for p in (out / 'thumbs').glob('*.tmp'): p.replace(p.with_suffix('.jpg'))
summary = {n: sum(1 for o in objects if o['feature'] == n) for n in feats}
summary_high = {n: sum(1 for o in objects if o['feature'] == n and o['confidence'] == 'high') for n in feats}
json.dump({'searched': list(feats), 'summary': summary, 'summary_high': summary_high, 'model': D['model'], 'units': 'relative (same as the other models)',
           'note': 'position is in splat space (same as the viewer); room is x along a wall, y up from the floor, z across',
           'objects': objects, 'rejected': rejected}, open(out / 'features.json', 'w'), indent=1)
with open(out / 'features.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['id', 'feature', 'confidence', 'room_x', 'room_y_height', 'room_z', 'height_of_wall', 'size', 'photos_found', 'photos_seeing', 'score', 'best_photo'])
    for o in objects:
        r = o.get('room', {})
        w.writerow([o['id'], o['feature'], o['confidence'], r.get('x'), r.get('y'), r.get('z'), r.get('height_of_wall'), o['size'], o['views'], o['visible_in'], o['score'], o['best']['frame']])
print(json.dumps({'objects': summary, 'high_confidence': summary_high, 'rejected': len(rejected)}))
