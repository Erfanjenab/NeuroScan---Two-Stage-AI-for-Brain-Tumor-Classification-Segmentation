# NeuroScan — Brain MRI Classification & Segmentation

A single-page English medical-style interface backed by Flask, TensorFlow/Keras, Ultralytics YOLO Segmentation, and OpenCV.

## Project structure

```text
mri_tumor_detection/
├── backend/
│   ├── app.py
│   ├── models/
│   │   ├── model.keras       # Add your classifier weights here
│   │   └── best.pt           # Add your YOLO segmentation weights here
│   ├── templates/index.html
│   └── static/
│       ├── css/style.css
│       ├── js/app.js
│       └── results/
├── requirements.txt
└── README.md
```

## 1. Add your model files

Copy your trained weights into:

- `backend/models/model.keras`
- `backend/models/best.pt`

The app expects the classifier output order to be exactly:

```python
["glioma", "meningioma", "notumor", "pituitary"]
```

## 2. Create an environment and install dependencies

Use a Python environment compatible with your installed TensorFlow and PyTorch/CUDA setup.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use a CUDA-enabled PyTorch build for YOLO, install the PyTorch build appropriate for your system separately. Do not blindly replace a working CUDA/TensorFlow environment.

## 3. Run

From the project root:

```bash
python backend/app.py
```

Open `http://127.0.0.1:5000`.

## Inference pipeline

1. The uploaded image is decoded and converted to three-channel RGB.
2. Classification input is resized to `300 × 300`, converted to `float32`, and normalized with `/ 255.0`.
3. The classifier returns the highest-probability class and its confidence.
4. If the class is `notumor`, the pipeline stops; YOLO is not called.
5. Otherwise YOLO Segmentation runs with `conf=0.25` and `retina_masks=True`.
6. Every detected mask is combined and blended over the original-size image. No boxes, class labels, or YOLO confidence values are drawn.
7. The overlay uses RGB cyan `(0, 255, 255)` at alpha `0.4`.

## Important implementation notes

- Both models are loaded once at application startup, not once per request.
- The classification confidence is the winning softmax probability. It is not a calibrated clinical probability.
- YOLO's confidence threshold is an inference setting; it is not shown in the UI.
- The app currently runs Flask with `threaded=False` to avoid concurrent inference calls competing for GPU memory. For multi-user deployment, add a prediction queue or dedicated inference worker rather than simply enabling more request threads.
- This is a research/educational prototype, not a medical device or diagnostic service. A qualified radiologist must interpret clinical scans.
- Use HTTPS, authentication, access controls, secure storage, and a retention/deletion policy before handling real patient data. The demo currently saves generated overlay images in `backend/static/results/`.
- For production, run behind a production WSGI server and configure model/device concurrency deliberately.
