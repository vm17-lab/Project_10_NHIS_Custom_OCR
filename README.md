# Custom-Object OCR for Lab Reports (YOLOv5 + Tesseract)
 
Reads the specific fields of a lab report (patient name, test name, value, unit, reference range) and converts them to an editable CSV.
**YOLOv5** finds the regions, the boxes are cropped and preprocessed, and **Tesseract** reads each text line.
## Folder structure
```
OCR_Project/
├── Custom_OCR.py            # detect -> crop -> preprocess -> Tesseract -> CSV
├── evaluate.py              # OCR output vs ground truth -> accuracy %
├── Custom_OCR_Colab_Final.ipynb   # Colab workflow (setup, train YOLOv5, validate, OCR, evaluate)
├── model/best.pt            # trained YOLOv5 weights
├── models/lab/              # training run: args.yaml, results.csv, curves, confusion matrix
├── datasets/
│   ├── lab_yolo.zip         # dataset in YOLO format (train 17 / valid 4 / test 1)
│   └── eval_images/         # 4 held-out reports (+ box labels) used by evaluate.py
└── results/
    ├── ground_truth.csv     # hand-written correct values (4 reports, 28 rows)
    ├── eval_end_to_end.txt, eval_output.csv     # YOLOv5 + Tesseract accuracy
    ├── eval_ocr_only.txt, ocr_only_output.csv   # Tesseract-only accuracy (hand boxes)
    ├── output.csv, output_boxes.jpg             # example run of Custom_OCR.py
    └── output_v1_old_script.csv                 # first version output (for comparison)
```
## Setup
Python 3.10+ recommended.
```
pip install -r requirements.txt
```
or:
```
pip install opencv-python pytesseract pandas ultralytics
```
Install the Tesseract engine (Windows: https://github.com/UB-Mannheim/tesseract/wiki). The script finds `tesseract.exe` automatically or accepts `--tesseract <path>`.
 
## Run
```
python Custom_OCR.py --image yourimage.jpg                 # -> results/output.csv
python Custom_OCR.py --image yourimage.jpg --save-vis      # also saves image with detected boxes
python evaluate.py                                         # end-to-end accuracy
python evaluate.py --use-label-boxes                       # OCR-only accuracy (no model)
```
 
## Run on Google Colab
1. Open `Custom_OCR_Colab_Final.ipynb` in Colab (Runtime -> Change runtime type -> T4 GPU) and run the cells **from top to bottom**.
2. **Step 1b** asks you to upload `OCR_Project_English.zip` and copies the model, dataset, evaluation images and `ground_truth.csv` into `MyDrive/OCR_Project/` automatically.
3. Step 3 (training) is optional: the trained `model/best.pt` is already included.
