#!/usr/bin/env python3
"""Check that sar_perception reproduces the team's pipeline exactly.

  python tools/verify_against_team.py <path to hmk4_robotics/sar_dataset> [--videos]

1. classifier on the locked test's ground-truth boxes: the team's own classifier.py functions vs this
   package (crop, embedding, SVM) -> must give the confusion matrix in results/classifier/final_test_metrics.json
2. end-to-end on the locked test (detector boxes -> crop -> SVM), compared row by row with
   results/classifier/e2e_test.json
3. (--videos) tracking + voting on test_videos/*.mp4, compared with results/videos/*_tracks.json
Needs scikit-learn (to open the team's pickle), torch, transformers, ultralytics.
"""
import argparse
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
from sar_perception import team_pipeline as TP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('team_dir')
ap.add_argument('--videos', action='store_true')
ap.add_argument('--npz', default=os.path.join(PKG, 'models', 'svm_final.npz'))
ap.add_argument('--dino', default=os.path.join(PKG, 'models', 'dinov2-small'))
ap.add_argument('--weights', default=None, help='detector weights (default: the team final last.pt)')
a = ap.parse_args()
team = os.path.abspath(a.team_dir)
sys.path.insert(0, os.path.join(team, 'sar'))
import common as T_common          # noqa: E402  (the team's modules)
import classifier as T_cls         # noqa: E402
import star as T_star              # noqa: E402

weights = a.weights or os.path.join(team, 'results', 'detector', 'final', 'weights', 'last.pt')
svm_pkl = os.path.join(team, 'results', 'classifier', 'svm_final.pkl')
CLASSES = T_common.CLASSES
assert CLASSES == TP.CLASSES, (CLASSES, TP.CLASSES)
ok_all = True


def check(name, cond, detail=''):
    global ok_all
    ok_all &= bool(cond)
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail))


test = [f['file'] for f in T_common.frames() if f['group'] == T_common.TEST_GROUP]
print('locked test frames:', len(test))

# ---------------------------------------------------------------- 1. classifier on GT boxes
print('\n1) classifier on ground-truth boxes')
crops_t, y, owner = T_cls.gt_crops(test)
crops_m = []
for s in test:
    img = cv2.imread(str(T_common.image_path(s)))
    for c, cx, cy, w, h in T_common.read_labels(s):
        crops_m.append(TP.crop_square(img, cx, cy, w, h))
check('crop_square identical', all(np.array_equal(p, q) for p, q in zip(crops_t, crops_m)), '(%d crops)' % len(crops_m))

t0 = time.time()
X_team = T_cls.embed(crops_t)                       # team code, model from the HF hub cache
emb = TP.Embedder(a.dino)                           # this package, local model copy
X_mine = emb.embed(crops_m)
print('  embeddings: %d x %d (%.1fs)' % (X_mine.shape[0], X_mine.shape[1], time.time() - t0))
d = np.abs(X_team - X_mine).max()
check('embeddings identical', d < 1e-5, 'max |diff| = %.2e' % d)

svm = pickle.load(open(svm_pkl, 'rb'))['svm']
pred_team = svm.predict(X_team)
clf = TP.Classifier(a.npz, 'numpy')
from sar_perception.svm_numpy import LinearSVC_OvO  # noqa: E402
pred_mine = LinearSVC_OvO(a.npz).predict_index(X_mine)
check('SVM predict identical', np.array_equal(pred_team, pred_mine))
pd_ = np.abs(svm.predict_proba(X_team) - clf.predict_proba(X_mine)).max()
check('SVM predict_proba identical', pd_ < 1e-6, 'max |diff| = %.2e' % pd_)
ref = json.load(open(os.path.join(team, 'results', 'classifier', 'final_test_metrics.json')))
from sklearn.metrics import confusion_matrix  # noqa: E402
cm = confusion_matrix(y, pred_mine, labels=range(len(CLASSES))).tolist()
check('confusion matrix == final_test_metrics.json', cm == ref['confusion(rows=true,cols=pred)'],
      '\n        ours %s\n        team %s' % (cm, ref['confusion(rows=true,cols=pred)']))

# ---------------------------------------------------------------- 2. end-to-end on the locked test
print('\n2) end-to-end on the locked test (detector boxes -> crop -> SVM)')
from ultralytics import YOLO  # noqa: E402
det = YOLO(weights)
ref_rows = [tuple(r) for r in json.load(open(os.path.join(team, 'results', 'classifier', 'e2e_test.json')))['rows']]
rows = []
for s in test:
    img = cv2.imread(str(T_common.image_path(s)))
    r = det.predict(img, conf=0.25, imgsz=960, verbose=False)[0]
    boxes = [tuple(b) for b in r.boxes.xywhn.cpu().numpy()]
    pred = LinearSVC_OvO(a.npz).predict_index(emb.embed([TP.crop_square(img, *b) for b in boxes])) if boxes else []
    gt = T_common.read_labels(s)
    used = set()
    for (b, pc) in zip(boxes, pred):
        j = max(range(len(gt)), key=lambda i: T_cls.iou(b, gt[i][1:]), default=None)
        if j is not None and j not in used and T_cls.iou(b, gt[j][1:]) >= 0.5:
            used.add(j)
            rows.append((s, CLASSES[gt[j][0]], CLASSES[pc]))
        else:
            rows.append((s, 'background', CLASSES[pc]))
    for i, g in enumerate(gt):
        if i not in used:
            rows.append((s, CLASSES[g[0]], 'missed'))
same = sorted(rows) == sorted(ref_rows)
check('e2e rows == e2e_test.json', same, '(%d rows ours, %d team)' % (len(rows), len(ref_rows)))
if not same:
    from collections import Counter
    co, ct = Counter(rows), Counter(ref_rows)
    print('    only ours:', sorted((co - ct).elements()))
    print('    only team:', sorted((ct - co).elements()))

# ---------------------------------------------------------------- 3. videos
if a.videos:
    print('\n3) test videos: tracking + voting vs results/videos/*_tracks.json')
    print('   (as in infer_video.py: ONE detector for all videos, so ByteTrack state and ids carry over;')
    print('    votes/counters restart per video. Track ids are matched by content, because one extra')
    print('    short-lived box on different hardware renumbers every later track.)')
    import glob
    fmt = lambda v: '%s %.3f f%d star=%s' % (v['class'], v['vote_share'], v['frames'], v['star'])  # noqa: E731
    pipe = TP.TeamPipeline(weights, a.npz, a.dino)
    for vp in sorted(glob.glob(os.path.join(team, 'test_videos', '*.mp4'))):
        stem = os.path.splitext(os.path.basename(vp))[0]
        ref = json.load(open(os.path.join(team, 'results', 'videos', stem + '_tracks.json')))
        pipe.reset()
        cap = cv2.VideoCapture(vp)
        n, t0 = 0, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pipe.process(frame)
            n += 1
        ours = list(pipe.summary().values())
        team_l = list(ref.values())
        print('\n  %s: %d frames in %.0fs, %d tracks ours vs %d team' % (stem, n, time.time() - t0, len(ours), len(team_l)))
        # greedy matching: same class and frame count first, then closest vote share
        unmatched = list(range(len(ours)))
        exact, close, missing = 0, 0, []
        for t in sorted(team_l, key=lambda v: -v['frames']):
            cand = [i for i in unmatched if ours[i]['class'] == t['class'] and ours[i]['star'] == t['star']]
            if not cand:
                missing.append(t)
                continue
            i = min(cand, key=lambda i: (abs(ours[i]['frames'] - t['frames']), abs(ours[i]['vote_share'] - t['vote_share'])))
            unmatched.remove(i)
            if ours[i]['frames'] == t['frames'] and abs(ours[i]['vote_share'] - t['vote_share']) < 0.02:
                exact += 1
            else:
                close += 1
        print('    team tracks reproduced: %d same class+star, frame count and share (+-0.02); %d same class+star,'
              ' different length/share; %d not found' % (exact, close, len(missing)))
        for t in missing:
            print('      team only: %s' % fmt(t))
        for i in unmatched:
            print('      ours only: %s' % fmt(ours[i]))
        long_team = [t for t in team_l if t['frames'] >= 20]
        long_missing = [t for t in missing if t['frames'] >= 20]
        check('%s every team track seen for >= 20 frames is reproduced with the same class and star' % stem,
              not long_missing, '(%d long tracks)' % len(long_team))
        # what the mission receives: which classes were found, and which star colours (exit candidates)
        def digest(lst):
            return (sorted(set(v['class'] for v in lst)),
                    sorted(set(v['star'] for v in lst if v['star'] in ('red', 'green', 'blue', 'yellow'))))
        check('%s same classes found and same star colours found' % stem, digest(ours) == digest(team_l),
              '\n        ours %s\n        team %s' % (digest(ours), digest(team_l)))

print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
