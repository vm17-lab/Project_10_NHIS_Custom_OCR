"""
Evaluation: OCR output vs ground truth  ->  accuracy %

Ground truth: results/ground_truth.csv
    columns: Image, Patient Name, Test Name, Unit, Reference Value, Value
    (Image = file name of the image in datasets/eval_images/; each test = one row)

Usage:
    python evaluate.py                       # YOLOv5 model (model/best.pt) + Tesseract -> end-to-end accuracy
    python evaluate.py --use-label-boxes     # without the model: hand-labelled boxes + Tesseract -> accuracy of the OCR part only
                                             # (a <same_name>.txt YOLO label file is needed next to the image)
"""
import argparse
import difflib
import os
import re
import sys

import cv2
import pandas as pd

import Custom_OCR as ocr

CLASS_NAMES = ["name", "reference_value", "test_name", "unit", "value"]   # order as in data.yaml
COLS = ["Test Name", "Unit", "Reference Value", "Value"]
HERE = os.path.dirname(os.path.abspath(__file__))


def norm(s):
    return re.sub(r"\s+", "", str(s)).lower()


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def boxes_from_labels(txt_path, shape):
    h, w = shape[:2]
    dets = []
    for line in open(txt_path).read().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        dets.append({"cls": CLASS_NAMES[c], "conf": 1.0,
                     "x1": int((cx - bw / 2) * w), "y1": int((cy - bh / 2) * h),
                     "x2": int((cx + bw / 2) * w), "y2": int((cy + bh / 2) * h)})
    return dets


def match_rows(pred, gt):
    used, pairs = set(), []
    for _, g in gt.iterrows():
        best, best_s = None, -1
        for i, p in pred.iterrows():
            if i in used:
                continue
            s = sim(p["Test Name"], g["Test Name"])
            if s > best_s:
                best, best_s = i, s
        if best is not None:
            used.add(best)
            pairs.append((pred.loc[best], g))
        else:
            pairs.append((None, g))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(HERE, "datasets", "eval_images"))
    ap.add_argument("--gt", default=os.path.join(HERE, "results", "ground_truth.csv"))
    ap.add_argument("--weights", default="model/best.pt")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "eval_output.csv"))
    ap.add_argument("--use-label-boxes", action="store_true")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tesseract", default=None)
    args = ap.parse_args()

    ocr.setup_tesseract(args.tesseract)
    gt_all = pd.read_csv(args.gt, encoding="utf-8-sig", dtype=str).fillna("")
    model = None if args.use_label_boxes else ocr.load_model(ocr.find_weights(args.weights))

    sims = {c: [] for c in COLS}
    exact = {c: [] for c in COLS}
    name_sims, name_exact, outs = [], [], []

    for image, gt in gt_all.groupby("Image", sort=False):
        path = os.path.join(args.images, image)
        img = cv2.imread(path)
        if img is None:
            print(f"SKIP (image not found): {path}")
            continue
        if args.use_label_boxes:
            lbl = os.path.splitext(path)[0] + ".txt"
            if not os.path.isfile(lbl):
                print(f"SKIP (label file not found): {lbl}")
                continue
            dets = boxes_from_labels(lbl, img.shape)
        else:
            dets = ocr.detect(model, img, args.conf)

        df = ocr.run_ocr(img, dets)
        df.insert(0, "Image", image)
        outs.append(df)

        patient_gt = gt["Patient Name"].iloc[0]
        patient_pred = df["Patient Name"].iloc[0]
        name_sims.append(sim(patient_pred, patient_gt))
        name_exact.append(norm(patient_pred) == norm(patient_gt))

        for p, g in match_rows(df.reset_index(drop=True), gt.reset_index(drop=True)):
            for c in COLS:
                pv = "" if p is None else p[c]
                sims[c].append(sim(pv, g[c]))
                exact[c].append(norm(pv) == norm(g[c]))

    if not outs:
        sys.exit("No image was evaluated. Check --images and the Image names in ground_truth.csv.")

    pd.concat(outs).to_csv(args.out, index=False, encoding="utf-8-sig")
    mode = "OCR-only (hand-labelled boxes)" if args.use_label_boxes else "End-to-end (YOLOv5 boxes)"
    print(f"\n=== Evaluation: {mode} ===")
    print(f"Reports: {len(outs)}   Test rows: {len(sims['Test Name'])}")
    print(f"{'Patient Name':16s} similarity {sum(name_sims)/len(name_sims)*100:5.1f}%   exact {sum(name_exact)/len(name_exact)*100:5.1f}%")
    tot_s, tot_e, n = 0, 0, 0
    for c in COLS:
        s = sum(sims[c]) / len(sims[c]) * 100
        e = sum(exact[c]) / len(exact[c]) * 100
        tot_s += sum(sims[c]); tot_e += sum(exact[c]); n += len(sims[c])
        print(f"{c:16s} similarity {s:5.1f}%   exact {e:5.1f}%")
    print(f"{'OVERALL (4 cols)':16s} similarity {tot_s/n*100:5.1f}%   exact {tot_e/n*100:5.1f}%")
    print(f"\nPredictions saved -> {args.out}")


if __name__ == "__main__":
    main()
