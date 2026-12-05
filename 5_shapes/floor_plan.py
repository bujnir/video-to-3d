"""Surface mesh -> 2D floor plan, drawn like an architect's plan (looking straight down).

Usage: python floor_plan.py web_dir room_frame.json blocks.json out_dir [features.csv]
How it works:
  1. the surface is put in the room frame (floor at height 0, x and z along the walls)
  2. it is cut horizontally at a few heights around 40% of the wall height (about 1.2 m in a
     normal room); everything the cuts hit is drawn as thick black lines: walls, cupboards, door frames
  3. what lies below the cut (beds, tables, sinks...) is shown as grey outlines, from a top-down height map
  4. found features (doors, cameras...) from step 6 are marked and labelled
Outputs: plan.svg (sharp at any zoom), plan.png, plan.dxf (CAD: layers WALLS, BELOW_CUT, FEATURES)
Sizes are in model units until a real-world scale is added; the drawing shows a unit grid.
"""
import base64, csv, json, os, struct, sys
import numpy as np, trimesh
from scipy import ndimage
from skimage import measure

web, frame_p, blocks_p, out = sys.argv[1:5]
feat_p = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(out, exist_ok=True)

# ---- 1. surface in the room frame (same frame as the block model)
blob = base64.b64decode(open(f'{web}/room_mesh.b64.txt').read())
nv, nf = struct.unpack('<II', blob[:8]); lo = np.array(struct.unpack('<3f', blob[8:20])); hi = np.array(struct.unpack('<3f', blob[20:32]))
V = lo + (hi - lo) * np.frombuffer(blob, '<u2', nv * 3, 32).reshape(-1, 3) / 65535
F = np.frombuffer(blob, '<u4', nf * 3, 32 + nv * 6).reshape(-1, 3).astype(np.int64)
fr = json.load(open(frame_p)); ax, n, az = (np.array(fr[k]) for k in ('ax', 'n', 'az'))
Vr = np.stack([V @ ax, V @ n + fr['d'], V @ az], 1)
mesh = trimesh.Trimesh(Vr, F, process=False)
blk = json.load(open(blocks_p)); wall_h = float(blk['wall_h'])
rx0, rx1, rz0, rz1 = blk['room']

# ---- 2. horizontal cuts -> wall lines
cuts = [f * wall_h for f in (0.33, 0.40, 0.47)]
segs = []
for h in cuts:
    s = trimesh.intersections.mesh_plane(mesh, [0, 1, 0], [0, h, 0])
    if len(s): segs.append(s[:, :, [0, 2]])
segs = np.concatenate(segs) if segs else np.zeros((0, 2, 2))
# drop tiny isolated bits (noise): keep segments whose neighbourhood has enough other cut segments
if len(segs):
    mid = segs.mean(1); L = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    from scipy.spatial import cKDTree
    r = 0.03 * max(rx1 - rx0, rz1 - rz0)
    cnt = np.array([len(c) for c in cKDTree(mid).query_ball_point(mid, r)])
    segs = segs[(cnt >= 6) & (L < r * 3)]

# merge the cuts into solid wall shapes ("poche"), like a drawn plan: rasterise, close small gaps,
# drop specks, outline, simplify, and straighten edges that run nearly along the room axes
wcell = max(rx1 - rx0, rz1 - rz0) / 300
gx0, gz0 = np.percentile(Vr[:, 0], 0.2) - 5 * wcell, np.percentile(Vr[:, 2], 0.2) - 5 * wcell
GW = int((np.percentile(Vr[:, 0], 99.8) - gx0) / wcell) + 10; GH = int((np.percentile(Vr[:, 2], 99.8) - gz0) / wcell) + 10
occ = np.zeros((GH, GW), bool)
for s in segs:
    t = np.linspace(0, 1, max(2, int(np.linalg.norm(s[1] - s[0]) / wcell * 2) + 1))[:, None]
    q = s[0] + t * (s[1] - s[0])
    c, rr = ((q[:, 0] - gx0) / wcell).astype(int), ((q[:, 1] - gz0) / wcell).astype(int)
    ok = (c >= 0) & (c < GW) & (rr >= 0) & (rr < GH); occ[rr[ok], c[ok]] = True
occ = ndimage.binary_closing(occ, iterations=2)
lab, k = ndimage.label(occ)
if k:
    sz = ndimage.sum(occ, lab, range(1, k + 1)); occ = np.isin(lab, 1 + np.nonzero(sz >= 25)[0])

def straighten(p, deg=14):
    """snap edges that are within `deg` of horizontal/vertical onto exact axis lines"""
    p = p.copy(); tn = np.tan(np.radians(deg))
    for i in range(len(p) - 1):
        d = p[i + 1] - p[i]
        if abs(d[1]) <= tn * abs(d[0]): m = (p[i, 1] + p[i + 1, 1]) / 2; p[i, 1] = p[i + 1, 1] = m
        elif abs(d[0]) <= tn * abs(d[1]): m = (p[i, 0] + p[i + 1, 0]) / 2; p[i, 0] = p[i + 1, 0] = m
    p[-1] = p[0]
    return p
wall_poly = []
for c in measure.find_contours(np.pad(occ, 1).astype(float), 0.5):
    c = measure.approximate_polygon(c, 1.3) - 1
    if len(c) < 4: continue
    xy = np.stack([gx0 + (c[:, 1] + 0.5) * wcell, gz0 + (c[:, 0] + 0.5) * wcell], 1)
    wall_poly.append(straighten(xy))

# ---- 3. below the cut: top-down height map of the surface under the cut
P = mesh.sample(600_000) if len(F) else Vr
cell = max(rx1 - rx0, rz1 - rz0) / 400
x0, x1 = np.percentile(P[:, 0], [0.5, 99.5]); z0, z1 = np.percentile(P[:, 2], [0.5, 99.5])
W, H = int(np.ceil((x1 - x0) / cell)) + 1, int(np.ceil((z1 - z0) / cell)) + 1
xi = np.clip(((P[:, 0] - x0) / cell).astype(int), 0, W - 1); zi = np.clip(((P[:, 2] - z0) / cell).astype(int), 0, H - 1)
below = P[:, 1] < cuts[0]
hm = np.full((H, W), -np.inf); np.maximum.at(hm, (zi[below], xi[below]), P[below, 1])
seen = np.isfinite(hm)
seen = ndimage.binary_closing(seen, iterations=2)
hm = np.where(np.isfinite(hm), hm, 0.0)
hm = ndimage.grey_closing(hm, size=3)
furn = seen & (hm > 0.12 * wall_h)                                   # raised above the floor: furniture
furn = ndimage.binary_opening(ndimage.binary_closing(furn, iterations=2), iterations=1)
furn = ndimage.binary_fill_holes(furn)
lab, k = ndimage.label(furn)
sizes = ndimage.sum(furn, lab, range(1, k + 1))
furn = np.isin(lab, 1 + np.nonzero(sizes >= 40)[0])
floor = ndimage.binary_fill_holes(ndimage.binary_closing(seen, iterations=4))
to_xy = lambda c: np.stack([x0 + (c[:, 1] + 0.5) * cell, z0 + (c[:, 0] + 0.5) * cell], 1)
furn_poly = [to_xy(measure.approximate_polygon(c, 1.2)) for c in measure.find_contours(np.pad(furn, 1).astype(float), 0.5)]
furn_poly = [p - cell for p in furn_poly if len(p) >= 4]
floor_poly = [to_xy(measure.approximate_polygon(c, 1.5)) - cell for c in measure.find_contours(np.pad(floor, 1).astype(float), 0.5) if len(c) > 30]

# ---- 4. features from step 6
feats = []
if feat_p and os.path.exists(feat_p):
    for row in csv.DictReader(open(feat_p, encoding='utf-8')):
        feats.append(dict(id=row['id'], name=row['feature'], x=float(row['room_x']), z=float(row['room_z']),
                          sure=row['confidence'] == 'high'))
    if not os.environ.get('PLAN_ALL'):   # weaker finds were mostly false alarms in testing: plan shows confident ones only
        feats = [f for f in feats if f['sure']]

# ---- outputs: SVG + PNG (matplotlib) and DXF (written by hand, R12, readable by every CAD program)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

fig, a = plt.subplots(figsize=(11, 11 * (z1 - z0) / max(x1 - x0, 1e-6) + 1.2))
for p in floor_poly: a.fill(p[:, 0], p[:, 1], fc='#F4F1EA', ec='none', zorder=0)
for p in furn_poly: a.fill(p[:, 0], p[:, 1], fc='#DDD8CE', ec='#6B655B', lw=0.9, zorder=1)
for p in wall_poly: a.fill(p[:, 0], p[:, 1], fc='#111', ec='#111', lw=0.6, zorder=3)
cols = {'Door': '#2563EB', 'CCTV camera': '#E5484D'}
for f in feats:
    c = cols.get(f['name'], '#B45309')
    a.plot(f['x'], f['z'], 'o', ms=9, mfc='white' if not f['sure'] else c, mec=c, mew=2, zorder=5)
    a.annotate(f['name'] + ('' if f['sure'] else '?'), (f['x'], f['z']), xytext=(7, 5), textcoords='offset points', fontsize=9, color=c, zorder=6)
# overall dimension lines along the room rectangle
off = 0.06 * max(x1 - x0, z1 - z0)
kw = dict(arrowprops=dict(arrowstyle='<->', lw=0.9, color='#444'))
a.annotate('', (rx0, rz0 - off), (rx1, rz0 - off), **kw)
a.text((rx0 + rx1) / 2, rz0 - off * 1.25, f'{rx1 - rx0:.2f} units', ha='center', va='bottom', fontsize=9, color='#444')
a.annotate('', (rx0 - off, rz0), (rx0 - off, rz1), **kw)
a.text(rx0 - off * 1.25, (rz0 + rz1) / 2, f'{rz1 - rz0:.2f} units', ha='right', va='center', rotation=90, fontsize=9, color='#444')
a.set_aspect('equal'); a.invert_yaxis()                                # seen from above: x right, z down
a.set_xlim(min(x0, rx0) - 2 * off, max(x1, rx1) + off); a.set_ylim(max(z1, rz1) + off, min(z0, rz0) - 2 * off)
a.grid(True, color='#E6E2DA', lw=0.5); a.set_axisbelow(True)
a.tick_params(labelsize=7, colors='#999'); [s.set_visible(False) for s in a.spines.values()]
a.set_title(f'Floor plan, cut at {cuts[1] / wall_h:.0%} of wall height (black = cut walls and tall furniture, grey = below the cut)',
            fontsize=10, loc='left', color='#333')
plt.tight_layout(); plt.savefig(f'{out}/plan.svg'); plt.savefig(f'{out}/plan.png', dpi=110); plt.close(fig)

def dxf():
    L = ['0', 'SECTION', '2', 'HEADER', '9', '$INSUNITS', '70', '0', '0', 'ENDSEC', '0', 'SECTION', '2', 'TABLES', '0', 'TABLE', '2', 'LAYER', '70', '3']
    for name, col in (('WALLS', 7), ('BELOW_CUT', 8), ('FEATURES', 1)):
        L += ['0', 'LAYER', '2', name, '70', '0', '62', str(col), '6', 'CONTINUOUS']
    L += ['0', 'ENDTAB', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES']
    line = lambda lay, p, q: ['0', 'LINE', '8', lay, '10', f'{p[0]:.4f}', '20', f'{-p[1]:.4f}', '30', '0', '11', f'{q[0]:.4f}', '21', f'{-q[1]:.4f}', '31', '0']
    for p in wall_poly:
        for i in range(len(p) - 1): L += line('WALLS', p[i], p[i + 1])
    for p in furn_poly:
        for i in range(len(p) - 1): L += line('BELOW_CUT', p[i], p[i + 1])
    for f in feats:
        L += ['0', 'CIRCLE', '8', 'FEATURES', '10', f"{f['x']:.4f}", '20', f"{-f['z']:.4f}", '30', '0', '40', f'{0.01 * (x1 - x0):.4f}']
        L += ['0', 'TEXT', '8', 'FEATURES', '10', f"{f['x']:.4f}", '20', f"{-f['z']:.4f}", '30', '0', '40', f'{0.012 * (x1 - x0):.4f}', '1', f['name']]
    L += ['0', 'ENDSEC', '0', 'EOF']
    open(f'{out}/plan.dxf', 'w').write('\n'.join(L) + '\n')
dxf()
stats = {'cut_heights': [round(c, 3) for c in cuts], 'wall_shapes': len(wall_poly), 'furniture_outlines': len(furn_poly), 'features': len(feats)}
json.dump(stats, open(f'{out}/plan_stats.json', 'w')); print(stats)
