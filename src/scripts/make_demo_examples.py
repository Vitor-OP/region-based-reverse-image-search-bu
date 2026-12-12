#!/usr/bin/env python3
"""F8: three pinned demo selections as one composed report figure.

Each panel reproduces the demo's Search tab for one hand-drawn selection
first explored live in the demo app (results/figures/F7_demo_search_custom*.png
are those session records); the selections are pinned here so the figure is
regenerable by a script like every other figure in the report. Same layout
and rendering path as F7 (make_demo_figure.make_figure).

Usage:
    .venv/bin/python src/scripts/make_demo_examples.py
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

from demo_app import RegionSearchEngine  # noqa: E402
from make_demo_figure import make_figure  # noqa: E402

# (source image name, selection box x0 y0 x1 y1 in image pixels, panel title)
PINNED = [
    ("keble_000066", (446, 460, 511, 567),
     "(a) stained-glass window (keble_000066)"),
    ("101/101389fd4e66fc6d716704ceadcb9a.jpg", (3, 667, 268, 810),
     "(b) metal fence (distractor 101389fd\N{HORIZONTAL ELLIPSIS})"),
    ("new_000688", (270, 173, 388, 255),
     "(c) painting on a wall (new_000688)"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="roxford5k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--distractors", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--out",
                    default="results/figures/F8_demo_examples.png")
    args = ap.parse_args()

    eng = RegionSearchEngine(args.dataset, args.data_root,
                             distractors=args.distractors, lam=args.lam)
    db_label = args.dataset + (" + distractors" if args.distractors else "")

    panels = []
    tmps = []
    for i, (name, box, title) in enumerate(PINNED):
        if name in eng.ds.imlist:
            src_idx = eng.ds.imlist.index(name)
        else:  # distractor entry: global index = own images + list position
            src_idx = (len(eng.ds.imlist)
                       + eng.ds.distractor_list.index(name))
        img = eng.image(src_idx)
        x0, y0, x1, y1 = box
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        hits = eng.search(eng.describe(crop), exclude_idx=src_idx)
        tmp = os.path.join(os.path.dirname(args.out), f"_F8_panel_{i}.png")
        make_figure(eng, img, box, hits, tmp, topk=args.topk,
                    src_idx=src_idx, db_label=db_label, suptitle=title)
        panel = Image.open(tmp)
        panel.load()
        panels.append(panel)
        tmps.append(tmp)

    h = min(p.height for p in panels)
    gap = 24
    canvas = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), h),
                       "white")
    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width + gap
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    for t in tmps:
        os.remove(t)
    print("saved", args.out)


if __name__ == "__main__":
    main()
