"""Camera poses + sparse 3D points for a recording made with capture/index.html (the room recorder).

Usage: python sfm_from_path.py [work_folder]
  work_folder  holds img/ and capture.json (default ../work); results go to work_folder/sfm,
               in the same form as sfm.py

The recorder saves where the phone was for every photo (ARCore tracking), so the poses do not have to be
found from the pictures alone, which fails on plain walls. The phone's poses choose which photos to match,
give the first 3D points, and hold the solution in place while COLMAP refines it. The result is in metres,
+Y up, in the phone's coordinates.
"""
import json, shutil, sys, time
from pathlib import Path
import numpy as np
import pycolmap

NEIGHBOURS = 8            # always match this many following photos
LOOK_M, NEAR_M = 2.0, 2.5  # match photos whose points LOOK_M ahead are closer than NEAR_M...
MAX_ANGLE = 45            # ...and whose viewing directions differ less than this (degrees)
PATH_SD = 0.05            # expected error of the phone's position, metres
ROUNDS = (16, 10, 6, 4)   # largest accepted reprojection error, pixels, per refinement round
MIN_POINTS = 30           # photos that see fewer 3D points are left out

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'work'
img, out = root / 'img', root / 'sfm'
cap = json.load(open(root / 'capture.json'))
if any('origin was reset' in e for e in cap['report'].get('errors', [])):
    sys.exit("The phone lost its place and restarted its coordinates during the recording, so its path cannot be used.")
files = sorted(p.name for p in img.glob('*.jpg'))
photos = [p for p in sorted(cap['photos'], key=lambda p: p['t']) if (img / p['file']).exists()]
if len(photos) < len(files):
    sys.exit(f'capture.json describes only {len(photos)} of the {len(files)} photos.')
if out.exists(): shutil.rmtree(out)
out.mkdir()
db, log = out / 'database.db', {'images': len(photos), 'matcher': 'phone path', 'units': 'metres'}
c2w = {p['file']: np.array(p['cameraToWorld'], float).reshape(4, 4).T for p in photos}   # stored column by column
FLIP = np.diag([1.0, -1.0, -1.0])   # WebXR camera axes (+Y up, looks along -Z) to COLMAP's (+Y down, +Z)

# 1. features. The low threshold finds weak detail on walls; false matches are removed further down.
t = time.time()
from PIL import Image
W, H = Image.open(img / photos[0]['file']).size
k = W / photos[0]['w']              # the pipeline may have made the photos smaller
f, cx, cy = (float(np.median([p[v] for p in photos])) * k for v in ('fx', 'cx', 'cy'))
ext = pycolmap.FeatureExtractionOptions(); ext.sift.max_num_features = 6000; ext.sift.peak_threshold = 0.002
rd = pycolmap.ImageReaderOptions(); rd.camera_model = 'SIMPLE_RADIAL'; rd.camera_params = f'{f},{cx},{cy},0'
pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=rd, extraction_options=ext)
log['extract_s'] = round(time.time() - t, 1); print('extract', log['extract_s'], flush=True)

# 2. match photos that look at the same area
t = time.time()
M = np.stack([c2w[p['file']] for p in photos]); fwd = -M[:, :3, 2]; ahead = M[:, :3, 3] + LOOK_M * fwd
pairs = [f"{photos[i]['file']} {photos[j]['file']}" for i in range(len(M)) for j in range(i + 1, len(M))
         if j - i <= NEIGHBOURS or (fwd[i] @ fwd[j] > np.cos(np.radians(MAX_ANGLE)) and np.linalg.norm(ahead[i] - ahead[j]) < NEAR_M)]
(out / 'pairs.txt').write_text('\n'.join(pairs))
po = pycolmap.ImportedPairingOptions(); po.match_list_path = str(out / 'pairs.txt')
pycolmap.match_image_pairs(db, pairing_options=po)
log['pairs'] = len(pairs); log['match_s'] = round(time.time() - t, 1); print('match', log['match_s'], f'({len(pairs)} pairs)', flush=True)

# 3. start from the phone's poses, then alternate: find 3D points, refine poses and points together
t = time.time()
with pycolmap.Database.open(db) as d: cams, ims = d.read_all_cameras(), d.read_all_images()
rec = pycolmap.Reconstruction()
for c in cams: rec.add_camera_with_trivial_rig(c)
for im in ims:
    R = (c2w[im.name][:3, :3] @ FLIP).T
    rec.add_image_with_trivial_frame(pycolmap.Image(name=im.name, camera_id=im.camera_id, image_id=im.image_id),
                                     pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ c2w[im.name][:3, 3]))


def triangulate(px):
    global rec
    o = pycolmap.IncrementalPipelineOptions(); o.ba_refine_focal_length = o.ba_refine_extra_params = False
    o.mapper.filter_max_reproj_error = px
    tr = o.triangulation; tr.ignore_two_view_tracks = True
    tr.complete_max_reproj_error = tr.merge_max_reproj_error = px
    tr.create_max_angle_error = tr.continue_max_angle_error = float(np.degrees(px / f)) * 1.2
    rec = pycolmap.triangulate_points(rec, db, img, out, True, o)


def refine(lens):
    cfg, priors = pycolmap.BundleAdjustmentConfig(), []
    for im in rec.images.values():
        cfg.add_image(im.image_id)
        if im.num_points3D < 40: cfg.set_constant_rig_from_world_pose(im.frame_id)   # too little to go on: trust the phone
        priors.append(pycolmap.PosePrior(corr_data_id=im.data_id, position=c2w[im.name][:3, 3], position_covariance=np.eye(3) * PATH_SD ** 2,
                                         coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN))
    o = pycolmap.BundleAdjustmentOptions(); o.refine_focal_length = o.refine_extra_params = lens; o.print_summary = False
    pycolmap.create_pose_prior_bundle_adjuster(o, pycolmap.PosePriorBundleAdjustmentOptions(), cfg, priors, rec).solve()


for r, px in enumerate(ROUNDS):
    triangulate(px); refine(lens=r > 0)
    print(f'round {r + 1}: {rec.num_points3D()} points, {rec.compute_mean_reprojection_error():.2f} px', flush=True)
triangulate(ROUNDS[-1])

weak = [im for im in rec.images.values() if im.num_points3D < MIN_POINTS]
log['left_out'] = sorted(im.name for im in weak)
for im in weak: rec.deregister_frame(im.frame_id)
moved = [np.linalg.norm(im.projection_center() - c2w[im.name][:3, 3]) for im in rec.images.values() if im.has_pose]
for p in out.glob('*.bin'): p.unlink()
rec.write(out)
log.update(map_s=round(time.time() - t, 1), summary=rec.summary(), num_models=1, reg_images=rec.num_reg_images(), points3D=rec.num_points3D(),
           reproj_px=round(rec.compute_mean_reprojection_error(), 2), moved_cm={'median': round(float(np.median(moved)) * 100, 1), 'max': round(float(max(moved)) * 100, 1)},
           floor_y=cap['report'].get('floorY'), ceiling_m=cap['report'].get('ceilingMetres'))
print('refine', log['map_s'], '| moved from the phone path (cm):', log['moved_cm'], '| left out:', len(weak), flush=True)
json.dump(log, open(out / 'log.json', 'w'), indent=1)
