#!/usr/bin/env python3
"""Self-test: run this on the Jetson (or any machine) before trusting the CV model there.

  cd ~/ros2_ws/src/sar_perception
  python3 tools/self_test.py                 # device auto (cuda if available)
  python3 tools/self_test.py --device cpu

Checks, against reference data made with the team's own code (tests/reference.*):
  1. library versions and CUDA
  2. DINOv2 + SVM: embeddings of 27 ground-truth crops vs the team's embeddings, and the SVM's decisions
  3. detector: boxes on 3 locked-test frames vs the boxes Ultralytics 8.4.218 gave on the PC
  4. speed: detector ms/frame at imgsz 960, DINOv2 ms per crop
Exit code 0 = everything passed. Python 3.8 compatible.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

ap = argparse.ArgumentParser()
ap.add_argument('--device', default='auto')
ap.add_argument('--models', default=os.path.join(PKG, 'models'))
a = ap.parse_args()
os.environ.setdefault('YOLO_OFFLINE', '1')

ok_all = True


def check(name, cond, detail=''):
    global ok_all
    ok_all &= bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail))
    return cond


# ------------------------------------------------------------------ 1. environment
print('1) environment')
import cv2          # noqa: E402
import torch        # noqa: E402
import transformers  # noqa: E402
import ultralytics  # noqa: E402
print('  python %s | numpy %s | opencv %s' % (sys.version.split()[0], np.__version__, cv2.__version__))
print('  torch %s | CUDA available: %s%s' % (torch.__version__, torch.cuda.is_available(),
                                              ' (%s)' % torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''))
print('  ultralytics %s | transformers %s' % (ultralytics.__version__, transformers.__version__))
try:
    import lap  # noqa: F401  (ByteTrack needs it; Ultralytics would otherwise try to pip-install it)
    check('lap installed (needed by ByteTrack)', True)
except ImportError:
    check('lap installed (needed by ByteTrack)', False, '-> pip3 install lap==0.5.14')
check('ultralytics is the team\'s version 8.4.218', ultralytics.__version__ == '8.4.218',
      '(%s; other versions can give different boxes)' % ultralytics.__version__)
device = None if a.device == 'auto' else a.device
if a.device == 'cuda' and not torch.cuda.is_available():
    check('CUDA requested and available', False)

from sar_perception import team_pipeline as TP  # noqa: E402

ref = np.load(os.path.join(PKG, 'tests', 'reference.npz'))
meta = json.load(open(os.path.join(PKG, 'tests', 'reference.json')))

# ------------------------------------------------------------------ 2. DINOv2 + SVM
print('\n2) DINOv2 + SVM on %d reference crops' % len(ref['X']))
emb = TP.Embedder(os.path.join(a.models, 'dinov2-small'), device)
print('  embedder on', emb.device)
X = emb.embed(list(ref['crops']))
cos = np.sum(X * ref['X'], 1)
check('embeddings match the team\'s', cos.min() > 0.999, '(min cosine similarity %.6f, max |diff| %.1e)' % (
    cos.min(), np.abs(X - ref['X']).max()))
clf = TP.Classifier(os.path.join(a.models, 'svm_final.npz'), 'numpy')
P = clf.predict_proba(X)
check('SVM decisions identical', np.array_equal(P.argmax(1), ref['P'].argmax(1)),
      '(%d/%d, max |proba diff| %.1e)' % (int((P.argmax(1) == ref['P'].argmax(1)).sum()), len(P), np.abs(P - ref['P']).max()))

# ------------------------------------------------------------------ 3. detector
print('\n3) detector on %d locked-test frames' % len(meta['frames']))
from ultralytics import YOLO  # noqa: E402
det = YOLO(os.path.join(a.models, 'last.pt'))
kw = dict(conf=0.25, imgsz=960, verbose=False)
if device:
    kw['device'] = device


def iou_xywh(p, q):
    ax1, ay1, ax2, ay2 = p[0] - p[2] / 2, p[1] - p[3] / 2, p[0] + p[2] / 2, p[1] + p[3] / 2
    bx1, by1, bx2, by2 = q[0] - q[2] / 2, q[1] - q[3] / 2, q[0] + q[2] / 2, q[1] + q[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (p[2] * p[3] + q[2] * q[3] - inter + 1e-9)


frames = {}
for s in meta['frames']:
    img = cv2.imread(os.path.join(PKG, 'tests', s + '.jpg'))
    frames[s] = img
    r = det.predict(img, **kw)[0]
    got = [list(b) + [float(c)] for b, c in zip(r.boxes.xywhn.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    want = meta['boxes_xywhn_conf'][s]
    used, matched = set(), 0
    for w in want:
        best = max(range(len(got)), key=lambda i: iou_xywh(w, got[i]), default=None)
        if best is not None and best not in used and iou_xywh(w, got[best]) > 0.9 and abs(w[4] - got[best][4]) < 0.05:
            used.add(best)
            matched += 1
    extra = [g for i, g in enumerate(got) if i not in used and g[4] > 0.35]
    check('%s: %d/%d reference boxes reproduced, %d unexpected confident boxes' % (s, matched, len(want), len(extra)),
          matched == len(want) and not extra,
          '' if matched == len(want) else '(ref conf %s, got conf %s)' % ([w[4] for w in want], [round(g[4], 3) for g in got]))

# ------------------------------------------------------------------ 4. speed
print('\n4) speed (imgsz 960)')
img = frames[meta['frames'][0]]
for _ in range(3):
    det.predict(img, **kw)
t = time.time()
for _ in range(10):
    det.predict(img, **kw)
t_det = (time.time() - t) / 10
crop = [ref['crops'][0]]
for _ in range(3):
    emb.embed(crop)
t = time.time()
for _ in range(10):
    emb.embed(crop)
t_emb = (time.time() - t) / 10
print('  detector %.0f ms/frame, DINOv2 %.0f ms/crop -> roughly %.1f frames/s with one target in view '
      '(classified every 3rd frame)' % (1000 * t_det, 1000 * t_emb, 1.0 / (t_det + t_emb / 3)))
if t_det > 0.5:
    print('  NOTE: slow. On a Jetson make sure torch is NVIDIA\'s CUDA build (CUDA available: True above),\n'
          '        or export a TensorRT engine:  yolo export model=models/last.pt format=engine half=True imgsz=960')

print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
