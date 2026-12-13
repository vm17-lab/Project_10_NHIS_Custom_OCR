"""
Custom OCR for Lab Reports: YOLOv5 (find regions) + Tesseract (read text) -> CSV
Classes: name, test_name, value, unit, reference_value

Usage:
    python Custom_OCR.py --image report.jpg
    python Custom_OCR.py --image report.jpg --weights model/best.pt --out results/output.csv
    python Custom_OCR.py --image report.jpg --save-vis      (also saves an image with the detected boxes)

Install (one time):
    pip install opencv-python pytesseract pandas ultralytics
    + Tesseract engine (Windows: https://github.com/UB-Mannheim/tesseract/wiki)

Pipeline: YOLOv5 boxes -> crop -> resize (5x) -> gray -> blur -> Otsu -> bitwise_not (line split)
          -> each text line separately (--psm 7) -> Tesseract (whitelist for value/unit/reference) -> CSV
"""
import argparse
import os
import re
import shutil
import sys

# ---------- friendly import errors ----------
try:
    import cv2
    import numpy as np
    import pandas as pd
    import pytesseract
except ImportError as e:
    sys.exit(
        f"\nLibrary missing: {e.name}\n"
        "Run this command, then run the script again:\n"
        "    pip install opencv-python pytesseract pandas ultralytics\n"
    )

PAD = 3
SCALE = 5
MIN_LINE_H = 4
LINE_GAP = 2
HERE = os.path.dirname(os.path.abspath(__file__))

WHITELIST = {
    "value": "0123456789.<>-",
    "reference_value": "0123456789.<>-",
    "unit": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ/%0123456789",
}

KNOWN_UNITS = ["ng/dl", "µg/dl", "mg/dl", "g/dl", "pg/ml", "ng/ml", "µg/ml", "mg/l", "g/l",
               "µIU/ml", "mIU/ml", "mIU/l", "IU/l", "IU/ml", "U/l", "mmol/l", "µmol/l", "nmol/l",
               "pmol/l", "mEq/l", "%", "fl", "pg", "cells/cumm", "lakhs/cumm", "mm/hr"]

WINDOWS_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
]


# ---------- setup helpers ----------
def setup_tesseract(custom_path=None):
    """Find tesseract.exe automatically. If it is not found, explain what to do and exit."""
    candidates = [custom_path, os.environ.get("TESSERACT_CMD"), shutil.which("tesseract")]
    candidates += WINDOWS_TESSERACT_PATHS
    for c in candidates:
        if c and os.path.isfile(c):
            pytesseract.pytesseract.tesseract_cmd = c
            return c
    sys.exit(
        "\nTesseract engine not found.\n"
        "1) Install it: https://github.com/UB-Mannheim/tesseract/wiki\n"
        "2) Or give the path:  python Custom_OCR.py --image x.jpg "
        '--tesseract "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"\n'
    )


def find_weights(path):
    for p in (path, os.path.join(HERE, path)):
        if os.path.isfile(p):
            return p
    sys.exit(
        f"\nWeights file not found: {path}\n"
        "After training in Colab, download `best.pt` from Drive and\n"
        "create a `model` folder next to the script and put it there:  model/best.pt\n"
        "Or give the path:  --weights \"C:\\path\\to\\best.pt\"\n"
    )


def load_model(weights):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("\nUltralytics missing. Run:  pip install ultralytics\n")
    return YOLO(weights)


# ---------- image processing ----------
def preprocess(crop):
    """resize -> grayscale -> blur -> Otsu threshold -> black text on white (+ blur gray)"""
    crop = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thr, cv2.bitwise_not(thr), blur


def split_lines(thr_inv):
    h, w = thr_inv.shape[:2]
    ink = (thr_inv > 0).sum(axis=1)
    has_ink = ink > max(1, int(0.01 * w))
    segs, start = [], None
    for y, v in enumerate(has_ink):
        if v and start is None:
            start = y
        elif not v and start is not None:
            segs.append([start, y])
            start = None
    if start is not None:
        segs.append([start, h])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= LINE_GAP * SCALE:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(a, b) for a, b in merged if b - a >= MIN_LINE_H * SCALE]


def detect(model, img, conf=0.25):
    res = model.predict(img, conf=conf, verbose=False)[0]
    dets = []
    for b in res.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        dets.append({"cls": res.names[int(b.cls[0])],
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "conf": float(b.conf[0])})
    return dets


def _clean(cls, text):
    text = re.sub(r"\s+", " ", text).strip()
    if cls in ("value", "reference_value"):
        text = re.sub(r"^[-.\s]+|[-.\s]+$", "", text)   # remove table-line noise (e.g. "67 -")
    if cls in ("name", "test_name"):
        text = text.replace("™", "M")
        text = re.sub(r"[^\x20-\x7E]", "", text).lstrip(": ").strip()
        text = re.sub(r"^(?:\S\s+)+", "", text)      # remove single-character noise at the start (":" -> "t")
        return re.sub(r"[\s|_]+$", "", text)
    if cls == "unit":
        text = _snap_unit(text)
    return text


def _snap_unit(text):
    import difflib
    key = text.lower().replace("µ", "u")
    best, best_s = text, 0.0
    for u in KNOWN_UNITS:
        sc = difflib.SequenceMatcher(None, key, u.lower().replace("µ", "u")).ratio()
        if sc > best_s:
            best, best_s = u, sc
    return best if best_s >= 0.6 else text


def ocr_lines(img, d):
    h, w = img.shape[:2]
    y0 = max(d["y1"] - PAD, 0)
    y1 = min(d["y2"] + PAD, h)
    x0 = max(d["x1"] - PAD, 0)
    x1 = min(d["x2"] + PAD, w)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return []

    thr_inv, thr_pos, gray = preprocess(crop)
    wl = WHITELIST.get(d["cls"])
    wl_cfg = f" -c tessedit_char_whitelist={wl}" if wl else ""

    segs = split_lines(thr_inv)
    out = []
    if not segs:
        txt = pytesseract.image_to_string(gray, config="--psm 6" + wl_cfg)
        txt = _clean(d["cls"], txt.replace("\n", " "))
        return [((y0 + y1) / 2, txt)] if txt else []

    for a, b in segs:
        strip = gray[max(a - SCALE, 0):b + SCALE]
        strip = cv2.copyMakeBorder(strip, 10, 10, 10, 10, cv2.BORDER_CONSTANT,
                                   value=int(np.median(strip)))
        txt = ""
        for psm in (7, 8, 13):
            txt = _clean(d["cls"], pytesseract.image_to_string(strip, config=f"--psm {psm}" + wl_cfg))
            if txt:
                break
        if txt:
            out.append((y0 + ((a + b) / 2) / SCALE, txt))
    return sorted(out)


def read_patient_name(img, dets):
    names = [d for d in dets if d["cls"] == "name"]
    if not names:
        return ""
    d = max(names, key=lambda x: x["conf"])
    return " ".join(t for _, t in ocr_lines(img, d)).strip()


def build_rows(img, dets):
    name_lines = []
    for d in dets:
        if d["cls"] == "test_name":
            name_lines += ocr_lines(img, d)
    name_lines.sort()
    if not name_lines:
        return []

    rows = [{"Test Name": t, "Unit": "", "Reference Value": "", "Value": "", "_yc": yc}
            for yc, t in name_lines]
    cols = {"value": "Value", "unit": "Unit", "reference_value": "Reference Value"}

    for d in dets:
        if d["cls"] not in cols:
            continue
        col = cols[d["cls"]]
        lines = ocr_lines(img, d)
        if len(lines) == len(rows):
            for i, (_, text) in enumerate(lines):
                rows[i][col] = (rows[i][col] + " " + text).strip()
        else:
            for yc, text in lines:
                i = min(range(len(rows)), key=lambda k: abs(rows[k]["_yc"] - yc))
                rows[i][col] = (rows[i][col] + " " + text).strip()
    for r in rows:
        r.pop("_yc")
    return rows


def save_visual(img, dets, path):
    vis = img.copy()
    for d in dets:
        cv2.rectangle(vis, (d["x1"], d["y1"]), (d["x2"], d["y2"]), (0, 0, 255), 2)
        cv2.putText(vis, f'{d["cls"]} {d["conf"]:.2f}', (d["x1"], max(d["y1"] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(path, vis)


def run_ocr(img, dets):
    patient = read_patient_name(img, dets)
    rows = build_rows(img, dets)
    if not rows:
        rows = [{"Test Name": "", "Unit": "", "Reference Value": "", "Value": ""}]
    df = pd.DataFrame(rows, columns=["Test Name", "Unit", "Reference Value", "Value"])
    df.insert(0, "Patient Name", patient)
    return df


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Lab report OCR (YOLOv5 + Tesseract)")
    ap.add_argument("--image", required=True, help="lab report image path")
    ap.add_argument("--weights", default="model/best.pt")
    ap.add_argument("--out", default="results/output.csv")
    ap.add_argument("--conf", type=float, default=0.25, help="detection confidence (lower = more boxes)")
    ap.add_argument("--tesseract", default=None, help="path to tesseract.exe (if needed)")
    ap.add_argument("--save-vis", action="store_true", help="save an image with the detected boxes")
    ap.add_argument("--scale", type=int, default=None, help="resize factor (default 5; PDF uses 3)")
    args = ap.parse_args()
    if args.scale:
        global SCALE
        SCALE = args.scale

    if not os.path.isfile(args.image):
        sys.exit(f"\nImage file not found: {args.image}\n")
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"\nCould not read the image (corrupt file or wrong format): {args.image}\n")

    setup_tesseract(args.tesseract)
    model = load_model(find_weights(args.weights))

    dets = detect(model, img, args.conf)
    if dets:
        print(f"Detected boxes: {len(dets)} -> " + ", ".join(sorted({d['cls'] for d in dets})))
    else:
        print("Detected boxes: 0")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    if args.save_vis:
        vis_path = os.path.splitext(args.out)[0] + "_boxes.jpg"
        save_visual(img, dets, vis_path)
        print(f"Box image saved -> {vis_path}")

    df = run_ocr(img, dets)
    if df["Test Name"].eq("").all():
        print("\nNo test_name box was detected. Fix: try --conf 0.1, "
              "or train the model with more images.")
    try:
        df.to_csv(args.out, index=False, encoding="utf-8-sig")
    except PermissionError:
        sys.exit(f"\nCannot save the CSV. If `{args.out}` is open in Excel, close it and run again.\n")

    print()
    print(df.to_string(index=False))
    print(f"\nSaved -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
