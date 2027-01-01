"""Video to 3D in one command: every step, every output format.

Usage:
  python app/pipeline.py INPUT --out OUTPUT_DIR [--name NAME] [--fps 2] [--steps 15000] [--width 1000]
    INPUT   a video file (.mp4, .mov, ...), a folder of photos, or a .zip of photos.
            A .zip from the room recorder (capture/) also holds the phone's path, which is then used for the camera poses
    --fps   frames taken per second of video (2 is right for a slow walk-through)
    --steps GPU training steps: 7000 = quick preview, 15000 = standard, 30000 = best
    --fixed-colours  one colour per splat, so the web viewer looks like the trained model (shiny things look flatter)
    --surface  splat (default: from the trained model) or, for fuller walls and floors (needs --gpu aws),
            mapanything (distance maps from MapAnything, Apache-2.0) or dmap (from DMap; its model weights are for
            NON-COMMERCIAL use only)
    --clean  with --surface mapanything or dmap: also make a version of the photo-real model without the clouds that hang
            in the air, with photo colours on the measured walls. The viewer can switch; the trained model is always kept
    --guided  with --surface mapanything or dmap: measure the distances before the training and train with them
    --gpu   runpod (default, rents a GPU) or aws (your gpu-compute workstation; run `gpu login` first)
  The RunPod key is read from the RUNPOD_API_KEY environment variable and is only passed to
  the GPU step; it is never written to disk or to the logs.

Output folder:
  viewer/   index.html with the three interactive 3D views (open through a local web server)
  splat/    room.splat, room.ply (standard 3DGS), quality renders, fly-through video
  surface/  surface_topography.glb (height colours), surface.obj, surface_full.ply
  shapes/   shapes.dae (SketchUp), shapes.glb, shapes.obj, shapes_plan.png, shapes.json
  cameras/  colmap/ (COLMAP model), points.ply (sparse point cloud), cameras.json
  report.json, README.txt, logs/pipeline.log, and NAME.zip with all of the above
"""
import argparse, base64, glob, gzip, json, os, shutil, signal, subprocess, sys, tarfile, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))  # so clean-up (pod deletion) runs on cancel

ap = argparse.ArgumentParser()
ap.add_argument('input'); ap.add_argument('--out', required=True); ap.add_argument('--name')
ap.add_argument('--fps', type=float, default=2.0); ap.add_argument('--steps', type=int, default=15000)
ap.add_argument('--width', type=int, default=1000); ap.add_argument('--keep-work', action='store_true')
ap.add_argument('--resume', action='store_true', help='skip steps that already finished in this output folder')
ap.add_argument('--features', default=str(ROOT / '6_features' / 'features.json'), help='what step 6 looks for (CCTV cameras by default)')
ap.add_argument('--gpu', choices=['runpod', 'aws'], default=os.environ.get('GPU_BACKEND', 'runpod'),
                help='where to train: a rented RunPod GPU (needs RUNPOD_API_KEY) or your AWS GPU workstation (needs `gpu login`)')
ap.add_argument('--no-features', action='store_true', help='skip step 6 (finding CCTV cameras and other features)')
ap.add_argument('--fixed-colours', action='store_true', help='train one colour per splat instead of colours that change with the viewing angle')
ap.add_argument('--surface', choices=['splat', 'mapanything', 'dmap'], default='splat',
                help='how to build the smooth surface; mapanything and dmap need --gpu aws; dmap uses model weights that are for non-commercial use only')
ap.add_argument('--clean', action='store_true', help='also make a version of the photo-real model without clouds in the air (needs --surface mapanything or dmap)')
ap.add_argument('--guided', action='store_true', help='use the measured distances in the training (needs --surface mapanything or dmap, and --gpu aws)')
args = ap.parse_args()
if (args.clean or args.guided) and args.surface == 'splat': ap.error('--clean and --guided need --surface mapanything or --surface dmap')
if args.guided and args.gpu != 'aws': ap.error('--guided needs --gpu aws')
if args.surface != 'splat' and args.gpu != 'aws' and not (args.resume and (Path(args.out) / '_work' / args.surface / 'results.tgz').exists()):
    ap.error(f'--surface {args.surface} needs --gpu aws')

src = Path(args.input).resolve()
out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
name = args.name or src.stem
work = out / '_work'; work.mkdir(exist_ok=True)
(out / 'logs').mkdir(exist_ok=True)
logf = open(out / 'logs' / 'pipeline.log', 'a', buffering=1)
STEPS = ['Extract frames', 'Solve camera positions', 'Package for the GPU', 'Train the 3D model on the GPU',
         'Build the smooth surface', 'Fit the shapes', 'Find CCTV cameras and other features', 'Write all files']
t_start = time.time(); timings = {}


def status(i, msg, state='running', error=None):
    json.dump({'state': state, 'step': i, 'steps': STEPS, 'message': msg, 'error': error,
               'elapsed_min': round((time.time() - t_start) / 60, 1)}, open(out / 'status.json', 'w'))


def log(line):
    print(line, flush=True); logf.write(line + '\n')


def run(cmd, env_extra=None, keep_key=False):
    env = {k: v for k, v in os.environ.items() if keep_key or k != 'RUNPOD_API_KEY'}
    env.update(env_extra or {})
    p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-40:]; log('    ' + line)
    if p.wait() != 0:
        raise RuntimeError(f'{Path(str(cmd[1])).name} failed:\n' + '\n'.join(tail[-15:]))


def step(i, fn):
    status(i, STEPS[i]); done = work / f'.done_{i}'
    if args.resume and done.exists() and i < len(STEPS) - 1:
        log(f'[{i + 1}/{len(STEPS)}] {STEPS[i]}: already done, skipped'); timings[STEPS[i]] = json.loads(done.read_text()); return
    log(f'[{i + 1}/{len(STEPS)}] {STEPS[i]}')
    t = time.time(); fn(); timings[STEPS[i]] = round((time.time() - t) / 60, 1)
    done.write_text(json.dumps(timings[STEPS[i]]))


def mb(p): return round(Path(p).stat().st_size / 1e6, 1)


# ---------------------------------------------------------------- steps
def frames():
    img, cap = work / 'img', work / 'capture.json'; cap.unlink(missing_ok=True)
    if src.is_dir() or src.suffix.lower() == '.zip':
        shutil.rmtree(img, ignore_errors=True); img.mkdir(parents=True)
        if src.is_dir():
            files = [p for p in sorted(src.iterdir()) if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
            for p in files: shutil.copy(p, img / p.name)
            if (src / 'capture.json').is_file(): shutil.copy(src / 'capture.json', cap)
        else:
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    if n.lower().endswith(('.jpg', '.jpeg', '.png')) and not n.startswith('__MACOSX'):
                        (img / Path(n).name).write_bytes(z.read(n))
                    elif n == 'capture.json': cap.write_bytes(z.read(n))
        # same size for all photos keeps COLMAP and the GPU step simple
        from PIL import Image
        for p in img.iterdir():
            im = Image.open(p).convert('RGB')
            if im.width > args.width: im = im.resize((args.width, round(im.height * args.width / im.width)), Image.LANCZOS)
            im.save(p.with_suffix('.jpg'), quality=95)
            if p.suffix.lower() != '.jpg': p.unlink()
    else:
        run([PY, '1_frames/video_to_frames.py', src, work, args.fps, args.width])
    n = len(list(img.glob('*.jpg')))
    log(f'    {n} frames ready')
    if n < 20:
        raise RuntimeError(f'Only {n} usable frames. Use a longer video or a higher --fps (frames per second).')


def has_path():
    try: return json.load(open(work / 'capture.json')).get('format') == 'room-capture'
    except (OSError, ValueError): return False


def poses():
    n = len(list((work / 'img').glob('*.jpg'))); quiet = {'GLOG_minloglevel': '1'}  # COLMAP: warnings only
    lg = None
    if has_path():
        log('    room recorder file: starting from the path the phone saved')
        try:
            run([PY, '2_camera_poses/sfm_from_path.py', work], env_extra=quiet)
            lg = json.load(open(work / 'sfm' / 'log.json'))
        except RuntimeError as e:
            log(f'    {e}')
        if lg is None or lg['reg_images'] < max(10, 0.4 * n):
            log('    the phone path did not work here; using the photos alone'); lg = None
    if lg is None:
        run([PY, '2_camera_poses/sfm.py', work, 'exhaustive' if n <= 150 else 'sequential'], env_extra=quiet)
        lg = json.load(open(work / 'sfm' / 'log.json'))
    log(f"    {lg['reg_images']} of {n} frames placed, {lg['points3D']:,} 3D points")
    if lg['reg_images'] < max(10, 0.4 * n):
        raise RuntimeError(f"COLMAP could only place {lg['reg_images']} of {n} frames. Usual causes: motion blur, too fast "
                           'movement, plain walls, or spinning in place. Try a slower video with more overlap.')


def pack():
    for m in ('dmap', 'mapanything'): shutil.rmtree(work / m, ignore_errors=True)  # distance maps of an earlier recording
    run([PY, '3_gaussian_splat/pack_for_gpu.py', work, work / 'gpu_in'])


def gpu():
    feat = [] if args.no_features else ['--features', args.features]  # step 6a runs on the GPU too, while we have it
    if args.fixed_colours: feat.append('--fixed-colours')
    if args.gpu == 'aws':  # the team's AWS workstation (gpu-compute); same job, same results
        run([PY, '3_gaussian_splat/run_aws.py', work / 'gpu_in' / 'data.tgz', work / 'gpu_out', args.steps, *feat, *(['--dense', args.surface, work / args.surface] if args.surface != 'splat' else []), *(['--guided'] if args.guided else [])])
    else:
        if not os.environ.get('RUNPOD_API_KEY'):
            raise RuntimeError('No RunPod API key was given.')
        run([PY, '3_gaussian_splat/run_pod.py', work / 'gpu_in' / 'data.tgz', work / 'gpu_out', args.steps, *feat], keep_key=True)
    res = work / 'gpu_out' / 'res'; shutil.rmtree(res, ignore_errors=True); res.mkdir()
    with tarfile.open(work / 'gpu_out' / 'results.tgz') as t: t.extractall(res)
    with gzip.open(res / 'room_full.splat.gz', 'rb') as f, open(res / 'room.splat', 'wb') as g: shutil.copyfileobj(f, g)


def dense_surface(view):
    m, label = args.surface, {'dmap': 'DMap', 'mapanything': 'MapAnything'}[args.surface]
    if m == 'dmap': log('    DMap: its model weights are for non-commercial use only')
    try:
        if not (work / m / 'results.tgz').exists():  # a finished model, or this failed during the training session
            if args.gpu != 'aws': raise RuntimeError(f'{label} needs --gpu aws')
            run([PY, '3_gaussian_splat/run_dense.py', m, work / 'gpu_in' / 'data.tgz', work / m])
        run([PY, '4_surface/depth_to_mesh.py', work / m / 'results.tgz', view, work / 'mesh', '--method', m])
        return True
    except RuntimeError as e:
        log(f'    {e}'); log(f'    {label} did not work here; building the surface from the trained model instead'); return False


def surface():
    view = work / 'gpu_in' / 'splat_view.json'
    if args.surface == 'splat' or not dense_surface(view):
        run([PY, '4_surface/splat_to_mesh.py', work / 'gpu_out' / 'res' / 'room.splat', view, work / 'mesh', 0.011],
            env_extra={'DS': '2', 'RMAX': '2', 'MINW': '2', 'SMAX': '0.08', 'EDGE': '0.08', 'SMOOTH': '40', 'MAXVIEWS': '120'})
    (work / 'surface_choice').write_text(args.surface); (work / 'web').mkdir(exist_ok=True)
    run([PY, '4_surface/mesh_to_web.py', work / 'mesh' / 'mesh.ply', work / 'web', 220000, view])


def shapes():
    view = work / 'gpu_in' / 'splat_view.json'
    run([PY, '5_shapes/blockout.py', work / 'web' / 'room_mesh.b64.txt', view, work / 'shapes'])
    run([PY, '4_surface/export_desktop.py', work / 'web', view, work / 'shapes' / 'room_frame.json'])


def features():
    ft = work / 'features'; shutil.rmtree(ft, ignore_errors=True)
    if args.no_features:
        log('    skipped (--no-features)'); return
    view = work / 'gpu_in' / 'splat_view.json'
    pod = work / 'gpu_out' / 'res' / 'features' / 'detections_2d.json'
    cfg = json.load(open(args.features))
    if pod.exists() and json.load(open(pod)).get('config') == cfg:
        ft.mkdir(parents=True); shutil.copy(pod, ft / 'detections_2d.json')
        log('    using the detections made on the GPU pod')
    else:  # no GPU result (it failed, or the feature list changed since): detect on the CPU here
        log('    no GPU detections for this feature list; detecting on the CPU (about 10 s per photo)')
        run([PY, '6_features/detect.py', work / 'img', view, ft, '--config', args.features])
    run([PY, '6_features/locate.py', ft / 'detections_2d.json', view, work / 'mesh' / 'mesh.ply', work / 'img', ft, work / 'shapes' / 'blocks.json'])
    s = json.load(open(ft / 'features.json'))['summary']
    log('    ' + (', '.join(f'{v} x {k}' for k, v in s.items()) or 'nothing to look for'))


def clean_model(m_per_unit):
    """room_clean.splat and its viewer parts in _work/clean; False when it was not asked for or did not work."""
    c = work / 'clean'; shutil.rmtree(c, ignore_errors=True)
    if not args.clean: return False
    tgz = work / args.surface / 'results.tgz'
    if json.load(open(work / 'mesh' / 'mesh_stats.json')).get('method') != args.surface or not tgz.exists():
        log('    no measured surface, so the clouds stay in'); return False
    try:
        run([PY, '4_surface/clean_splat.py', work / 'gpu_out' / 'res' / 'room.splat', tgz, work / 'gpu_in' / 'splat_view.json', work / 'mesh' / 'mesh.ply',
             work / 'shapes' / 'blocks.json', work / 'img', c, *([m_per_unit] if m_per_unit else [])]); return True
    except RuntimeError as e:
        log(f'    {e}'); log('    the clouds could not be removed; keeping the model as trained'); return False


def package():
    res, gi, sh, web, ft = work / 'gpu_out' / 'res', work / 'gpu_in', work / 'shapes', work / 'web', work / 'features'
    d = {k: out / k for k in ('viewer', 'splat', 'surface', 'shapes', 'cameras')}
    for p in d.values(): p.mkdir(exist_ok=True)
    # splat
    shutil.copy(res / 'room.splat', d['splat'] / 'room.splat')
    run([PY, '3_gaussian_splat/splat_to_ply.py', d['splat'] / 'room.splat', d['splat'] / 'room.ply'])
    for v in glob.glob(str(res / 'videos' / '*.mp4'))[:1]: shutil.copy(v, d['splat'] / 'flythrough.mp4')
    (d['splat'] / 'quality_renders').mkdir(exist_ok=True)
    for r in sorted(glob.glob(str(res / 'renders' / '*.png'))): shutil.copy(r, d['splat'] / 'quality_renders' / Path(r).name)
    # surface
    shutil.copy(web / 'room_surface_topography.glb', d['surface'] / 'surface_topography.glb')
    shutil.copy(web / 'room_surface.obj', d['surface'] / 'surface.obj')
    shutil.copy(work / 'mesh' / 'mesh.ply', d['surface'] / 'surface_full.ply')
    # shapes
    for ext in ('dae', 'glb', 'obj'): shutil.copy(sh / f'room_blocks.{ext}', d['shapes'] / f'shapes.{ext}')
    shutil.copy(sh / 'blocks_top.png', d['shapes'] / 'shapes_plan.png'); shutil.copy(sh / 'blocks.json', d['shapes'] / 'shapes.json')
    # cameras
    shutil.rmtree(d['cameras'] / 'colmap', ignore_errors=True); (d['cameras'] / 'colmap').mkdir()
    with tarfile.open(gi / 'data.tgz') as t:
        for m in t.getmembers():
            if m.name.startswith('data/sparse/0/'):
                (d['cameras'] / 'colmap' / Path(m.name).name).write_bytes(t.extractfile(m).read())
    shutil.copy(gi / 'points.ply', d['cameras'] / 'points.ply'); shutil.copy(gi / 'splat_view.json', d['cameras'] / 'cameras.json')
    # features (step 6)
    feat = json.load(open(ft / 'features.json')) if (ft / 'features.json').exists() else None
    shutil.rmtree(out / 'features', ignore_errors=True); shutil.rmtree(d['viewer'] / 'thumbs', ignore_errors=True)
    if feat:
        d['features'] = out / 'features'; d['features'].mkdir()
        for f in ('features.json', 'features.csv', 'detections_2d.json'): shutil.copy(ft / f, d['features'] / f)
        shutil.copytree(ft / 'thumbs', d['features'] / 'thumbs')
        shutil.copytree(ft / 'thumbs', d['viewer'] / 'thumbs'); shutil.copy(ft / 'features.json', d['viewer'] / 'features.json')
    elif (d['viewer'] / 'features.json').exists():
        (d['viewer'] / 'features.json').unlink()

    # with the recorder's path the camera model is in metres; the other models are scaled by the splat trainer
    sfm = json.load(open(work / 'sfm' / 'log.json'))
    m_per_unit = round(1 / json.load(open(gi / 'world_transform.json'))['scale'], 4) if sfm.get('units') == 'metres' else None
    # viewer data
    v = d['viewer']
    for p in (d['splat'] / 'room_clean.splat', *(v / f'clean_part{k}.b64.txt' for k in (0, 1))): p.unlink(missing_ok=True)
    cleaned = clean_model(m_per_unit)
    if cleaned:
        shutil.copy(work / 'clean' / 'room_clean.splat', d['splat'] / 'room_clean.splat')
        for k in (0, 1): (v / f'clean_part{k}.b64.txt').write_text(base64.b64encode((work / 'clean' / f'clean_part{k}.bin').read_bytes()).decode())
    shutil.copy(ROOT / 'app' / 'viewer_template.html', v / 'index.html')
    for k in (0, 1):
        (v / f'room_part{k}.b64.txt').write_text(base64.b64encode((res / 'web' / f'room_part{k}.bin').read_bytes()).decode())
    shutil.copy(gi / 'splat_view.json', v / 'splat_view.json'); shutil.copy(sh / 'blocks.json', v / 'blocks.json')
    shutil.copy(web / 'room_mesh.b64.txt', v / 'room_mesh.b64.txt')
    from PIL import Image
    first = sorted(glob.glob(str(res / 'renders' / '*.png')))
    if first:
        im = Image.open(first[0]).convert('RGB'); im.thumbnail((1400, 1400)); im.save(v / 'compare.jpg', quality=88)
    val = json.load(open(sorted(glob.glob(str(res / 'stats' / 'val_step*.json')))[-1]))
    conv = json.load(open(res / 'web' / 'web_convert.json'))
    run_info = json.load(open(work / 'gpu_out' / 'gpu_run.json'))
    mesh_info = json.load(open(work / 'mesh' / 'mesh_stats.json')); web_info = json.load(open(web / 'room_mesh_web.json'))
    blk = json.load(open(sh / 'blocks_stats.json'))
    tsec = float(open(res / 'train_seconds.txt').read().split()[-1]) if (res / 'train_seconds.txt').exists() else 0
    json.dump({'splats_total': conv['splats_total'], 'splats_shown': conv['splats_shown'], 'psnr': round(val['psnr'], 1),
               'ssim': round(val['ssim'], 3), 'lpips': round(val['lpips'], 3), 'train_min': round(tsec / 60),
               'cost': f"${run_info['est_cost_usd']}", 'mb': round(sum(conv['part_bytes']) / 1e6, 1), 'gpu': run_info['gpu'], 'clean': cleaned},
              open(v / 'splat_stats.json', 'w'))
    json.dump({'triangles': web_info['triangles'], 'vertices': web_info['vertices'], 'minutes': timings.get(STEPS[4])}, open(v / 'mesh_stats.json', 'w'))

    stats = {'metres_per_unit': m_per_unit, 'frames_used': sfm.get('images'), 'cameras_solved': sfm['reg_images'], 'points3D': sfm['points3D'],
             'splats': conv['splats_total'], 'psnr': round(val['psnr'], 1), 'ssim': round(val['ssim'], 3),
             'surface_triangles': web_info['triangles'], 'shape_boxes': blk['boxes'], 'shape_objects': blk['objects'],
             'features_found': feat['summary'] if feat else None}
    groups = [('Photo-real model (Gaussian splat)', 'splat', {'room.splat': 'open at superspl.at/editor or other splat viewers',
              'room_clean.splat': 'same, without the clouds in the air and with painted walls',
              'room.ply': 'standard 3D Gaussian Splatting file (SuperSplat, Postshot, Blender add-ons)',
              'flythrough.mp4': 'video rendered from the model'}),
              ('Smooth surface', 'surface', {'surface_topography.glb': 'mesh with height colours (Blender, Windows 3D Viewer)',
               'surface.obj': 'plain mesh, same coordinates as the shapes', 'surface_full.ply': 'full-detail mesh (MeshLab, CloudCompare)'}),
              ('Shapes', 'shapes', {'shapes.dae': 'SketchUp: File > Import', 'shapes.glb': 'Blender, web viewers', 'shapes.obj': 'most 3D apps',
               'shapes_plan.png': 'plan view of the boxes', 'shapes.json': 'box list (room coordinates)'}),
              ('Features found (CCTV cameras, ...)', 'features', {'features.csv': 'one row per object: room position, height, photos, score',
               'features.json': 'same, plus every photo it was found in (viewer coordinates)', 'detections_2d.json': 'raw detector boxes per photo'}),
              ('Cameras', 'cameras', {'points.ply': 'sparse 3D point cloud', 'cameras.json': 'camera positions used by the viewer'})]
    files = [{'group': g, 'items': [{'path': f'{folder}/{f}', 'what': w, 'mb': mb(out / folder / f)} for f, w in items.items() if (out / folder / f).exists()]}
             for g, folder, items in groups]
    report = {'name': name, 'input': src.name, 'created': time.strftime('%Y-%m-%d %H:%M'), 'settings': {'fps': args.fps, 'steps': args.steps, 'width': args.width, 'fixed_colours': args.fixed_colours, 'surface': mesh_info.get('method', 'splat'), 'guided': run_info.get('guided', False), 'clean': cleaned},
              'stats': stats, 'gpu': run_info, 'minutes_per_step': timings, 'files': files}
    json.dump(report, open(out / 'report.json', 'w'), indent=1); shutil.copy(out / 'report.json', v / 'report.json')

    lines = [f'Video to 3D results: {name}', '=' * 40, '',
             'Open the 3D viewer: run  python -m http.server 8000  inside the viewer folder, then open http://localhost:8000',
             '(the app does this for you; browsers block 3D data opened straight from disk)', '']
    for g in files:
        lines.append(g['group']);
        lines += [f"  {it['path']:<34} {it['mb']:>7} MB  {it['what']}" for it in g['items']]; lines.append('')
    lines += ['cameras/colmap/  COLMAP model (cameras.bin, images.bin, points3D.bin)',
              'splat/quality_renders/  real frame | model render, for frames held out of training', '',
              f'cameras/ is in metres. In all other models 1 unit = {m_per_unit} m: scale them by that number for real sizes.' if m_per_unit else
              'All models are in relative units. Add one known distance, IMU data or a depth sensor for real measurements.']
    (out / 'README.txt').write_text('\n'.join(lines) + '\n')
    zp = out / f'{name}.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '_work' not in p.parts and p != zp and p.name != 'status.json':
                z.write(p, Path(name) / p.relative_to(out))
    log(f'    zip: {zp.name} ({mb(zp)} MB)')


# ---------------------------------------------------------------- run
try:
    choice = work / 'surface_choice'  # another surface method than last time: redo that step and the two that use it
    if args.resume and (choice.read_text() if choice.exists() else 'splat') != args.surface:
        for i in (4, 5, 6): (work / f'.done_{i}').unlink(missing_ok=True)
    for i, fn in enumerate([frames, poses, pack, gpu, surface, shapes, features, package]):
        step(i, fn)
    status(len(STEPS), 'Done', state='done')
    log(f'Done in {round((time.time() - t_start) / 60, 1)} min. Results: {out}')
    if not args.keep_work: shutil.rmtree(work, ignore_errors=True)
except BaseException as e:
    msg = str(e) or type(e).__name__
    cur = json.load(open(out / 'status.json')).get('step', 0) if (out / 'status.json').exists() else 0
    status(cur, 'Stopped' if isinstance(e, (KeyboardInterrupt, SystemExit)) else 'Failed', state='error', error=msg)
    log(f'ERROR: {msg}')
    sys.exit(1)
