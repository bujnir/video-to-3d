"""Step 6a: find features (CCTV cameras, ...) in every photo with a text-prompt detector.

Usage: python detect.py img_dir splat_view.json out_dir [--config features.json] [--max-frames 100] [--draw]
  img_dir          the frames (work/img); only frames with a solved camera position are used
  splat_view.json  from pack_for_gpu.py (lists the frames that have a camera position)
  --config         what to look for (default: features.json next to this script)
  --max-frames     use at most this many frames, evenly spread (default 100; objects show in many frames)
  --draw           also save every frame with a find, boxes drawn, in out_dir/annotated/
Writes out_dir/detections_2d.json: per frame, a box, score and feature name for every find.

Detector: OWLv2 (google/owlv2-base-patch16-ensemble, Apache 2.0) through Hugging Face transformers.
It matches image regions against the text prompts, so a new feature only needs a new entry in
features.json. Runs on the GPU if there is one, otherwise on the CPU (about 10 s per frame).
The pipeline runs it on the GPU machine right after training (well under a second per frame)
and only falls back to the CPU here if that did not work.
Needs transformers 5 (4.x preprocesses OWLv2 images differently: lower scores, missed objects,
and the thresholds in features.json were tuned on 5).
The model (about 600 MB) is downloaded once into the Hugging Face cache (HF_HOME).
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('img_dir'); ap.add_argument('view'); ap.add_argument('out')
ap.add_argument('--config', default=str(HERE / 'features.json'))
ap.add_argument('--max-frames', type=int, default=100); ap.add_argument('--draw', action='store_true')
args = ap.parse_args()

import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

cfg = json.load(open(args.config))
feats = cfg['features']
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
names = [c['name'] for c in json.load(open(args.view))['cams']]
names = [n for n in names if (Path(args.img_dir) / n).exists()]
if len(names) > args.max_frames:
    names = [names[i] for i in np.linspace(0, len(names) - 1, args.max_frames).round().astype(int)]

# one flat list of prompts; remember which feature each belongs to
prompts, owner = [], []
for k, f in enumerate(feats):
    for p in f['prompts']: prompts.append(p); owner.append(k)
low = min(f['threshold'] for f in feats)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(max(1, os.cpu_count() or 1))
t0 = time.time()
proc = Owlv2Processor.from_pretrained(cfg['model'])
model = Owlv2ForObjectDetection.from_pretrained(cfg['model']).to(dev).eval()
print(f'model ready on {dev} in {time.time() - t0:.0f}s; {len(names)} frames, {len(feats)} features, {len(prompts)} prompts', flush=True)


def nms(boxes, scores, iou=0.4):
    order, keep = np.argsort(-scores), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]; keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < iou]
    return keep


frames, t1 = [], time.time()
with torch.inference_mode():
    for i, n in enumerate(names):
        im = Image.open(Path(args.img_dir) / n).convert('RGB')
        W, H = im.size; S = max(W, H)
        # OWLv2 works on a square image; pad bottom/right ourselves so boxes map back exactly
        sq = Image.new('RGB', (S, S), (128, 128, 128)); sq.paste(im, (0, 0))
        inputs = proc(text=[prompts], images=sq, padding='max_length', return_tensors='pt').to(dev)
        res = proc.post_process_grounded_object_detection(model(**inputs), threshold=low, target_sizes=[(S, S)])[0]
        boxes, scores, labels = res['boxes'].cpu().numpy(), res['scores'].cpu().numpy(), res['labels'].cpu().numpy()
        dets = []
        for k, f in enumerate(feats):
            m = np.array([owner[l] == k for l in labels], bool) & (scores >= f['threshold']) if len(labels) else np.zeros(0, bool)
            if not m.any(): continue
            b, s, l = boxes[m], scores[m], labels[m]
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, W); b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
            for j in nms(b, s):
                bw, bh = b[j, 2] - b[j, 0], b[j, 3] - b[j, 1]
                if bw < 4 or bh < 4 or bw * bh > 0.5 * W * H: continue  # specks and whole-frame boxes are noise
                dets.append({'feature': f['name'], 'prompt': prompts[l[j]], 'score': round(float(s[j]), 3),
                             'box': [round(float(v), 1) for v in b[j]]})
        frames.append({'name': n, 'w': W, 'h': H, 'dets': dets})
        if args.draw and dets:
            (out / 'annotated').mkdir(exist_ok=True)
            d = ImageDraw.Draw(im)
            for x in dets:
                col = next(f.get('colour', '#E5484D') for f in feats if f['name'] == x['feature'])
                d.rectangle(x['box'], outline=col, width=3); d.text((x['box'][0] + 3, x['box'][1] + 2), f"{x['feature']} {x['score']:.2f}", fill=col)
            im.save(out / 'annotated' / n, quality=88)
        if (i + 1) % 10 == 0 or i + 1 == len(names):
            el = time.time() - t1
            print(f'frame {i + 1}/{len(names)}: {sum(len(f["dets"]) for f in frames)} finds so far, '
                  f'{el / (i + 1):.1f}s per frame, ~{el / (i + 1) * (len(names) - i - 1) / 60:.1f} min left', flush=True)

counts = {f['name']: sum(1 for fr in frames for x in fr['dets'] if x['feature'] == f['name']) for f in feats}
json.dump({'model': cfg['model'], 'device': dev, 'seconds': round(time.time() - t0), 'config': cfg, 'counts': counts, 'frames': frames},
          open(out / 'detections_2d.json', 'w'), indent=1)
print(json.dumps({'frames': len(frames), 'finds_per_feature': counts, 'seconds': round(time.time() - t0)}))
