"""MapAnything: photos + COLMAP cameras -> out/depth/<photo>.npy + out/poses.npz, the same files DMap makes.

Runs on the GPU machine (mapanything_job.sh), in the folder with data/images and data/sparse/0.
The model gets our camera poses as a hint, but answers in a scale of its own. So its distances are rescaled to our
cameras, and our (more exact) cameras are the ones written out.
"""
import gc, json, os, time
import numpy as np

SIZE = 518  # long side the model works at; 686 was not better on the test room


def full_grid(depth, K, K0, W0, H0):
    """Distance map of the resized (slightly cropped) photo -> a grid over the whole photo (0 = no value)."""
    h, w = depth.shape; H = round(w * H0 / W0)
    u = ((np.arange(w) + .5) * W0 / w - K0[0, 2]) / K0[0, 0] * K[0, 0] + K[0, 2]
    v = ((np.arange(H) + .5) * H0 / H - K0[1, 2]) / K0[1, 1] * K[1, 1] + K[1, 2]
    a, b = np.floor(u).astype(int), np.floor(v).astype(int); out = np.zeros((H, w), np.float32)
    ga, gb = (a >= 0) & (a < w), (b >= 0) & (b < h)
    out[np.ix_(gb, ga)] = depth[np.ix_(b[gb], a[ga])]; return out


def scale_to(model, ours):
    """Factor from the model's units to ours, from the two sets of camera centres (N x 3)."""
    a, b = model - model.mean(0), ours - ours.mean(0); U, D, Vt = np.linalg.svd(b.T @ a / len(a))
    D[2] *= np.sign(np.linalg.det(U @ Vt)); return D.sum() / (a ** 2).sum(1).mean()


def clean(depth, conf, scale):
    """Rescale, and drop the 5% the model is least sure of."""
    d = depth.astype(np.float32) * scale; c = conf.astype(np.float32)
    if (c > 0).any(): d[c < np.percentile(c[c > 0], 5)] = 0
    return d


def main():
    import torch
    from PIL import Image
    from mapanything.models import MapAnything
    from mapanything.utils.colmap import get_camera_matrix, qvec2rotmat, read_model
    from mapanything.utils.image import preprocess_inputs
    cams, ims, _ = read_model('data/sparse/0', ext='.bin'); ims = sorted(ims.values(), key=lambda i: i.name)
    model = MapAnything.from_pretrained('facebook/map-anything-apache', revision='00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a').to('cuda').eval()
    raw, views = [], []
    for i in ims:
        c = cams[i.camera_id]; K, _ = get_camera_matrix(camera_params=c.params, camera_model=c.model)
        M = np.eye(4); R = qvec2rotmat(i.qvec); M[:3, :3] = R.T; M[:3, 3] = -R.T @ i.tvec
        raw.append((i.name, np.array(K, float), M, c.width, c.height))
        views.append({'img': torch.from_numpy(np.array(Image.open(f'data/images/{i.name}').convert('RGB'))), 'intrinsics': torch.from_numpy(np.array(K, np.float32)),
                      'camera_poses': torch.from_numpy(M.astype(np.float32)), 'is_metric_scale': torch.tensor([False])})
    views = preprocess_inputs(views, resize_mode='longest_side', size=SIZE); res = None
    for parts in (1, 2, 4, 8):  # all photos at once; if memory runs out, interleaved halves, then quarters, ...
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t = time.time(); res = {}; scales = []
            for p in range(parts):
                idx = list(range(p, len(raw), parts))
                out = model.infer([dict(views[k]) for k in idx], memory_efficient_inference=True, minibatch_size=1, use_amp=True, amp_dtype='bf16', apply_mask=False, mask_edges=False)
                g = lambda o, key: o[key][0].float().cpu().numpy()
                s = scale_to(np.array([g(o, 'camera_poses')[:3, 3] for o in out]), np.array([raw[k][2][:3, 3] for k in idx])); scales.append(float(s))  # each part has its own scale
                for k, o in zip(idx, out):
                    n, K, M, W, H = raw[k]; Ki = views[k]['intrinsics'][0].numpy()
                    z = np.where(g(o, 'non_ambiguous_mask') > .5, g(o, 'depth_z')[..., 0], 0)
                    res[k] = clean(full_grid(z, Ki, K, W, H), full_grid(g(o, 'conf'), Ki, K, W, H), s)
                del out; gc.collect(); torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            print(f'{len(raw)} photos in {parts} part(s) do not fit in GPU memory', flush=True); res = None
        gc.collect()
    if not res: raise SystemExit('MapAnything does not fit in the GPU memory')
    os.makedirs('out/depth', exist_ok=True)
    for k, r in enumerate(raw): np.save(f'out/depth/{r[0]}.npy', res[k])
    np.savez('out/poses.npz', names=[r[0] for r in raw], world_from_cam=np.array([np.r_[r[2][:3, :3].ravel(), r[2][:3, 3]] for r in raw]))
    info = dict(photos=len(raw), parts=parts, scales=scales, seconds=round(time.time() - t), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    json.dump(info, open('out/info.json', 'w')); print(info, flush=True)


if __name__ == '__main__': main()
