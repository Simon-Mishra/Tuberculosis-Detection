# Tuberculosis Detection from Chest X-rays — a Healthcare 4.0 System

Deep-learning system that screens chest X-rays for pulmonary tuberculosis (TB), explains its
decision with Grad-CAM heatmaps, stores every screening as a digital patient record and exposes
the model as a REST API — the core ideas of **Healthcare 4.0** (AI + connected digital records +
interoperable services).

> Research/academic prototype. Not a medical device. Results must be confirmed by a doctor and
> microbiological tests.

---

## 1. Healthcare 4.0 architecture

```
 X-ray machine / PACS / mobile upload
            │  (digital image)
            ▼
 ┌──────────────────────────────┐
 │  Pre-processing              │  CLAHE contrast enhancement, resize 224×224
 ├──────────────────────────────┤
 │  AI engine (DenseNet121)     │  transfer learning, TB probability
 ├──────────────────────────────┤
 │  Explainability (Grad-CAM)   │  heatmap of suspicious lung regions
 └──────────────────────────────┘
            │
            ▼
 ┌──────────────────────────────┐      ┌──────────────────────────┐
 │  Web dashboard (Flask)       │◄────►│ Digital patient records  │
 │  doctor / technician view    │      │ (SQLite → cloud DB/EHR)  │
 └──────────────────────────────┘      └──────────────────────────┘
            │
            ▼
   REST API /api/predict  → hospital information systems, mobile apps, tele-radiology
```

| Healthcare 4.0 pillar | Where it is in this project |
|---|---|
| Artificial intelligence | `src/train.py` – DenseNet121 transfer learning |
| Explainable AI (trust) | `src/inference.py` – Grad-CAM heatmaps |
| Digital health records | `app/app.py` – every screening saved with patient details |
| Interoperability / cloud | `/api/predict`, `/api/records` JSON endpoints |
| Remote / rural screening | web app runs on any device; can be deployed on a cloud VM |

## 2. Method

1. **Dataset** – Kaggle *Tuberculosis (TB) Chest X-ray Database* (Rahman et al., 2020):
   ~700 TB + 3,500 Normal images. Alternatives: Shenzhen and Montgomery (NIH) sets.
2. **Pre-processing** – grayscale → CLAHE → resize 224×224 → ImageNet normalization.
3. **Split** – stratified 70 / 15 / 15 (train / validation / test), fixed seed 42.
4. **Class imbalance** – class weights in the loss (TB is the minority class).
5. **Augmentation** (train only) – small rotation, zoom, shift, contrast.
6. **Model** – DenseNet121 (ImageNet weights) + Global Average Pooling + Dropout 0.4 + sigmoid.
7. **Training** – Phase 1: frozen backbone, Adam 1e-3, 10 epochs. Phase 2: unfreeze top 120
   layers (BatchNorm frozen), Adam 1e-5, up to 15 epochs. Early stopping on validation AUC.
8. **Evaluation** – accuracy, precision, sensitivity (recall), specificity, F1, ROC-AUC, confusion
   matrix on the untouched test set.
9. **Explainability** – Grad-CAM on DenseNet121's last convolutional block.

## 3. Project structure

```
TB_Detection_Healthcare4.0/
├── config.py               all settings (paths, image size, epochs, threshold)
├── requirements.txt
├── TB_Detection_Colab.ipynb   run everything on free Google Colab GPU
├── src/
│   ├── utils.py            CLAHE, preprocessing, heatmap overlay
│   ├── data_prep.py        split dataset + preprocess
│   ├── train.py            two-phase DenseNet121 training
│   ├── evaluate.py         test metrics + plots
│   ├── inference.py        prediction + Grad-CAM
│   └── predict.py          command-line prediction on one image
├── app/                    Healthcare 4.0 web app (Flask)
│   ├── app.py
│   └── templates/
├── data/                   put the dataset in data/raw/
├── models/                 trained model is saved here
└── results/                metrics.json, training_curves.png, confusion_matrix.png, roc_curve.png
```

## 4. How to run

### Option A — Google Colab (recommended, free GPU)
Open `TB_Detection_Colab.ipynb` in Colab, set *Runtime → Change runtime type → GPU*, and run the
cells top to bottom. Training takes roughly 15–30 minutes on a T4 GPU.

### Option B — your own computer (Python 3.10–3.12)
```bash
cd TB_Detection_Healthcare4.0
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

1. **Download the dataset** from Kaggle:
   https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset
   and unzip it so you have `data/raw/.../Normal/` and `data/raw/.../Tuberculosis/`.
2. **Prepare data**
   ```bash
   python -m src.data_prep --raw data/raw
   ```
3. **Train** (GPU strongly recommended; CPU works but is slow)
   ```bash
   python -m src.train
   ```
4. **Evaluate on the test set**
   ```bash
   python -m src.evaluate
   ```
5. **Predict one image**
   ```bash
   python -m src.predict path/to/xray.png --out gradcam.png
   ```
6. **Start the web app**
   ```bash
   python -m app.app
   ```
   Open http://127.0.0.1:5000 — upload an X-ray, see the result + heatmap, and view all
   patient records under *Patient records*.

Always run commands from the project folder (the one containing `config.py`).

### REST API example
```bash
curl -F "xray=@sample.png" -F "patient_id=OPD-12" http://127.0.0.1:5000/api/predict
```
Response:
```json
{"id": "a1b2c3d4e5f6", "label": "Tuberculosis", "tb_probability": 0.9412,
 "risk": "High", "gradcam_url": "http://127.0.0.1:5000/static/scans/a1b2c3d4e5f6_gradcam.png", ...}
```

## 5. Reporting results

After `src.evaluate`, copy the numbers from `results/metrics.json` into the paper and include
`training_curves.png`, `confusion_matrix.png`, `roc_curve.png` and 2–3 Grad-CAM examples
(both TB and Normal). Report **sensitivity** prominently — for a screening tool, missing a TB
case (false negative) is the costliest error. `metrics.json` also suggests a threshold
(Youden index); you can change `THRESHOLD` in `config.py`.

Do not report numbers you have not produced by running this code on your data.

## 6. Limitations (mention in the paper)

- Trained on public datasets; performance can drop on X-rays from other hospitals/machines.
- Binary task only (TB vs Normal); other lung diseases (pneumonia, COVID-19, lung cancer) are not
  separate classes and may be flagged as TB.
- Grad-CAM is a coarse explanation, not a lesion segmentation.
- Needs prospective clinical validation before any real use.

## 7. Possible extensions

- Lung segmentation (U-Net) before classification to remove irrelevant regions.
- Compare backbones: ResNet50, EfficientNetB0, VGG16 → table in the paper.
- Multi-class: Normal / TB / Pneumonia.
- Deploy on cloud (Render, AWS, GCP) and replace SQLite with a cloud database / FHIR server.

## 8. Dataset citation

T. Rahman et al., "Reliable Tuberculosis Detection using Chest X-ray with Deep Learning,
Segmentation and Visualization," *IEEE Access*, vol. 8, pp. 191586–191601, 2020.
