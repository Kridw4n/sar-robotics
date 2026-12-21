#!/usr/bin/env python3
"""Run the team's pipeline on recorded footage (e.g. the car's ZED) and write annotated output.

  python3 tools/run_on_video.py recording.mp4 [more.mp4 ...] --out results/
  python3 tools/run_on_video.py frames_folder/ --out results/        # a folder of .jpg/.png frames (sorted by name)

For each input: <name>_annotated.mp4 and <name>_tracks.json (same format as the team's infer_video.py:
per track the voted class, vote share, frames seen and star). Use it to check the model on the real
car camera before relying on it, e.g. with frames saved by
  ros2 run sar_perception save_frames --ros-args -p topic:=/zed/zed_node/rgb/image_rect_color -p period_s:=0.1
Python 3.8 compatible.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
from sar_perception import team_pipeline as TP  # noqa: E402


def frames_of(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.jpg')) + glob.glob(os.path.join(path, '*.png')))
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                yield img
        return
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--out', default='results')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--fps', type=float, default=0, help='output video fps (default: input fps, or 10 for folders)')
    ap.add_argument('--models', default=os.path.join(PKG, 'models'))
    a = ap.parse_args()
    os.environ.setdefault('YOLO_OFFLINE', '1')
    os.makedirs(a.out, exist_ok=True)
    m = a.models
    pipe = TP.TeamPipeline(os.path.join(m, 'last.pt'), os.path.join(m, 'svm_final.npz'), os.path.join(m, 'dinov2-small'),
                           device=None if a.device == 'auto' else a.device)
    for path in a.inputs:
        stem = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
        fps = a.fps or (10.0 if os.path.isdir(path) else (cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 30.0))
        pipe.reset()                       # votes restart per input (as infer_video.py); the tracker persists
        writer, n, t0 = None, 0, time.time()
        for frame in frames_of(path):
            tracks = pipe.process(frame)
            TP.draw(frame, tracks)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(os.path.join(a.out, stem + '_annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            writer.write(frame)
            n += 1
        if writer is not None:
            writer.release()
        summary = pipe.summary()
        with open(os.path.join(a.out, stem + '_tracks.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        print('%s: %d frames in %.0fs (%.1f frames/s), %d tracks' % (path, n, time.time() - t0, n / max(time.time() - t0, 1e-6), len(summary)))
        for t, v in sorted(summary.items(), key=lambda kv: -kv[1]['frames']):
            print('   #%-4d %-16s share %.2f  frames %-4d star %s' % (t, v['class'], v['vote_share'], v['frames'], v['star']))


if __name__ == '__main__':
    main()
