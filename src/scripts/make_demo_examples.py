#!/usr/bin/env python3
"""F8-F10: three pinned demo selections, one full-width figure each.

Each figure reproduces the demo's Search tab for one hand-drawn selection
first explored live in the demo app (results/figures/F7_demo_search_custom*.png
are those session records); the selections are pinned here so the figures are
regenerable by a script like every other figure in the report. Same layout
and rendering path as F7 (make_demo_figure.make_figure).

Usage:
    .venv/bin/python src/scripts/make_demo_examples.py
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from demo_app import RegionSearchEngine  # noqa: E402
from make_demo_figure import make_figure  # noqa: E402

# (source image name, selection box x0 y0 x1 y1 in image pixels,
#  output file name, panel suptitle)
PINNED = [
    ("keble_000066", (446, 460, 511, 567),
     "F8_demo_stained_glass.png",
     "Stained-glass window selected on keble_000066"),
    ("101/101389fd4e66fc6d716704ceadcb9a.jpg", (3, 667, 268, 810),
     "F9_demo_fence.png",
     "Metal fence selected on distractor 101389fd\N{HORIZONTAL ELLIPSIS}"),
    ("new_000688", (270, 173, 388, 255),
     "F10_demo_painting.png",
     "Painting on a wall selected on new_000688"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="roxford5k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    eng = RegionSearchEngine(args.dataset, args.data_root,
                             distractors=args.distractors, lam=args.lam)
    db_label = args.dataset + (" + distractors" if args.distractors else "")
    os.makedirs(args.out_dir, exist_ok=True)

    for name, box, out_name, title in PINNED:
        if name in eng.ds.imlist:
            src_idx = eng.ds.imlist.index(name)
        else:  # distractor entry: global index = own images + list position
            src_idx = (len(eng.ds.imlist)
                       + eng.ds.distractor_list.index(name))
        img = eng.image(src_idx)
        x0, y0, x1, y1 = box
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        hits = eng.search(eng.describe(crop), exclude_idx=src_idx)
        out = os.path.join(args.out_dir, out_name)
        make_figure(eng, img, box, hits, out, topk=args.topk,
                    src_idx=src_idx, db_label=db_label, suptitle=title)
        print("saved", out)


if __name__ == "__main__":
    main()
