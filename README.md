<div align="center">

# 🧠 NeuroScan
### AI-Powered Brain Tumor Classification & Instance Segmentation

**An intelligent two-stage deep learning system for brain tumor classification and tumor localization in MRI images.**

<br>

<!-- Website Demo GIF -->
<img src="assets/demo.gif" width="900" alt="NeuroScan Website Demo">

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-EfficientNetV2--B3-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLO26n--seg-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Model_Export-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnx.ai/)

<br>

**Classification Accuracy: 96%** &nbsp; | &nbsp; **YOLO Mask mAP50: 91.9%** &nbsp; | &nbsp; **4 Classification Classes**

<br>

</div>

---

# 📌 Table of Contents

- [Overview](#-overview)
- [Website Preview](#-website-preview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Two-Stage AI Pipeline](#-two-stage-ai-pipeline)
- [Stage 1 - Brain Tumor Classification](#-stage-1--brain-tumor-classification)
- [Stage 2 - Tumor Instance Segmentation](#-stage-2--tumor-instance-segmentation)
- [Dataset Information](#-dataset-information)
- [Model Performance](#-model-performance)
- [Evaluation Visualizations](#-evaluation-visualizations)
- [Prediction Examples](#-prediction-examples)
- [Project Structure](#-project-structure)
- [Technology Stack](#-technology-stack)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Model Downloads](#-model-downloads)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Medical Disclaimer](#-medical-disclaimer)
- [Author](#-author)

---

# 🔍 Overview

**NeuroScan** is a deep learning-based web application designed to analyze brain MRI images using a two-stage artificial intelligence pipeline.

Unlike conventional image classification systems that only predict the presence or type of a tumor, NeuroScan combines two specialized deep learning models to provide both classification and spatial localization.

The system uses:

- **EfficientNetV2-B3** for multi-class brain tumor classification.
- **YOLO26n-seg** for tumor instance segmentation and localization.

The application first analyzes an uploaded MRI image to determine whether it belongs to one of four categories:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary Tumor

If a tumor is detected, the image is automatically forwarded to the second model.

YOLO26n-seg then identifies the tumor region and generates a segmentation mask that can be overlaid on the original MRI image.

The entire pipeline is integrated into a Flask-based web application.

### 🎯 Main Objective

To develop an integrated AI-powered system that combines image classification and instance segmentation for brain MRI analysis.



# ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 Multi-Class Classification | Classifies MRI images into four categories. |
| 🔬 Tumor Identification | Identifies Glioma, Meningioma, and Pituitary tumors. |
| 🚫 No-Tumor Detection | Identifies MRI images classified as No Tumor. |
| 🎯 Tumor Localization | Locates tumor regions using YOLO26n-seg. |
| 🎨 Instance Segmentation | Generates pixel-level tumor masks. |
| 📊 Classification Confidence | Displays the confidence score of the predicted class. |
| 🖼️ Image Visualization | Displays original MRI images and segmentation results. |
| ⏱️ Inference Time | Displays prediction processing time. |
| 🌐 Web Interface | Provides an interactive browser-based interface. |
| ⚡ ONNX Deployment | Uses an ONNX-exported classification model. |

---

# 🏗️ System Architecture

NeuroScan follows a **Two-Stage Deep Learning Architecture**.

Each model has a dedicated responsibility, allowing the system to separate image classification from tumor localization.

<div align="center">

```
                         USER
                           |
                           v
                  Upload MRI Image
                           |
                           v
                    FLASK BACKEND
                           |
                           v
              Image Validation & Loading
                           |
                           v
             EfficientNetV2-B3 (ONNX)
                           |
                           v
                 Classification Result
                           |
                  +--------+--------+
                  |                 |
                  v                 v
               No Tumor           Tumor
                  |                 |
                  v                 v
              Final Result     YOLO26n-seg
                                    |
                                    v
                           Instance Segmentation
                                    |
                                    v
                           Generate Tumor Mask
                                    |
                                    v
                           Mask Overlay Generation
                                    |
                                    v
                               Final Result
                                    |
                                    v
                             Web Interface
```

</div>

### Pipeline Explanation

| Step | Component | Responsibility |
|---|---|---|
| 1 | User Interface | Receives an MRI image from the user. |
| 2 | Flask Backend | Handles the incoming image request. |
| 3 | Image Processing | Validates and loads the uploaded image. |
| 4 | Classification Model | Predicts one of four brain MRI categories. |
| 5 | Decision Logic | Determines whether the image should proceed to segmentation. |
| 6 | YOLO26n-seg | Detects and segments the tumor region. |
| 7 | Mask Generation | Generates the segmentation visualization. |
| 8 | Flask Backend | Prepares the final prediction response. |
| 9 | Web Interface | Displays the prediction and its visualization. |

**Important:** The YOLO segmentation model is executed only when the classification model predicts one of the three tumor categories. Images classified as No Tumor bypass the second model.

---

# 🧠 Stage 1 - Brain Tumor Classification

The first stage uses **EfficientNetV2-B3**, a convolutional neural network architecture designed for efficient image recognition.

Its responsibility is to classify uploaded brain MRI images into four categories.

### Model Specifications

| Parameter | Value |
|---|---|
| Architecture | EfficientNetV2-B3 |
| Framework | TensorFlow / Keras |
| Export Format | ONNX |
| Number of Classes | 4 |
| Original Image Size | 512 × 512 |
| Model Input Shape | 300 × 300 × 3 |
| Color Mode | RGB |
| External Normalization | No |
| Classification Type | Multi-Class Classification |

### Classification Categories

| Class Index | Class Name | Description |
|---|---|---|
| 0 | Glioma | Glioma tumor |
| 1 | Meningioma | Meningioma tumor |
| 2 | No Tumor | No tumor detected |
| 3 | Pituitary | Pituitary tumor |

### Classification Architecture

```text
             Input MRI Image
              512 × 512 RGB
                    |
                    v
             Image Resizing
              300 × 300 RGB
                    |
                    v
             EfficientNetV2-B3
                    |
                    v
             Feature Extraction
                    |
                    v
             Classification Head
                    |
                    v
               Softmax Layer
                    |
                    v
             4-Class Prediction
                    |
       +------------+------------+
       |            |            |
       v            v            v
     Tumor       No Tumor      Tumor
    Category                   Category
```

### Classification Results

The model was evaluated on a test dataset containing 720 MRI images.

**Overall Accuracy: 96%**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.99 | 0.86 | 0.92 | 180 |
| Meningioma | 0.90 | 0.99 | 0.95 | 180 |
| No Tumor | 0.97 | 1.00 | 0.98 | 180 |
| Pituitary | 0.99 | 0.99 | 0.99 | 180 |
| **Macro Average** | **0.96** | **0.96** | **0.96** | **720** |
| **Weighted Average** | **0.96** | **0.96** | **0.96** | **720** |

### Classification Performance Summary

| Metric | Result |
|---|---:|
| Accuracy | 96% |
| Macro Precision | 96% |
| Macro Recall | 96% |
| Macro F1-Score | 96% |
| Test Samples | 720 |

---

# 🎯 Stage 2 - Tumor Instance Segmentation

When the classification model identifies a tumor category, the uploaded MRI image is forwarded to the second model.

This stage uses **YOLO26n-seg**, an instance segmentation model designed to identify and segment tumor regions.

Unlike traditional classification, segmentation provides spatial information about the detected tumor.

### Model Specifications

| Parameter | Value |
|---|---|
| Architecture | YOLO26n-seg |
| Framework | PyTorch |
| Library | Ultralytics |
| Task | Instance Segmentation |
| Dataset | BRISC25 |
| Input Image Size | 512 × 512 |
| Number of Classes | 3 |
| Model Format | `.pt` |

### Segmentation Categories

| Class | Description |
|---|---|
| Glioma | Glioma tumor segmentation |
| Meningioma | Meningioma tumor segmentation |
| Pituitary | Pituitary tumor segmentation |

### Segmentation Process

```text
       Classified Tumor MRI
                |
                v
           YOLO26n-seg
                |
                v
        Feature Extraction
                |
                v
       Instance Segmentation
                |
                v
         Segmentation Mask
                |
                v
       Mask Overlay Generation
                |
                v
       Final Segmentation Image
```

### Segmentation Visualization

<div align="center">

<img src="assets/segmentation_examples.png" width="512" alt="Brain Tumor Segmentation Examples">

*Examples of tumor segmentation using YOLO26n-seg.*

</div>

---

# 📂 Dataset Information

NeuroScan uses two datasets for its two different deep learning tasks.

## 1. Classification Dataset

The classification dataset contains four balanced categories of brain MRI images.

### Dataset Distribution

| Class | Number of Images |
|---|---:|
| Glioma | 1,800 |
| Meningioma | 1,800 |
| No Tumor | 1,800 |
| Pituitary | 1,800 |
| **Total** | **7,200** |

### Dataset Split

| Dataset Split | Percentage | Number of Images |
|---|---:|---:|
| Training | 80% | 5,760 |
| Validation | 10% | 720 |
| Testing | 10% | 720 |
| **Total** | **100%** | **7,200** |

The dataset is balanced, with an equal number of images in each category.

## 2. Segmentation Dataset

The second dataset is **BRISC25**, used to train and evaluate the YOLO26n-seg model.

### Dataset Specifications

| Parameter | Value |
|---|---|
| Dataset Name | BRISC25 |
| Source | Kaggle |
| Total Images | 4,796 |
| Image Size | 512 × 512 |
| Number of Classes | 3 |
| Task | Instance Segmentation |

### Dataset Split

| Dataset Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

The evaluation report contains 860 test images. The reported test count and split percentages should be reconciled against the actual dataset split before treating the percentages as exact.

### Dataset Classes

- Glioma
- Meningioma
- Pituitary

---

# 📊 Model Performance

## Classification Model

The EfficientNetV2-B3 model achieved an overall test accuracy of **96%**.

Its classification performance is summarized below:

| Metric | Score |
|---|---:|
| Accuracy | 96% |
| Precision | 96% |
| Recall | 96% |
| F1-Score | 96% |

## YOLO26n-seg Model

The YOLO26n-seg model was evaluated on 860 test images.

The evaluation includes both bounding box and segmentation metrics.

### Overall Performance

| Metric | Bounding Box | Segmentation Mask |
|---|---:|---:|
| Precision | 0.876 | 0.884 |
| Recall | 0.876 | 0.883 |
| mAP50 | 0.910 | 0.919 |
| mAP50-95 | 0.617 | 0.608 |

### Per-Class Segmentation Performance

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Glioma | 0.810 | 0.756 | 0.833 | 0.515 |
| Meningioma | 0.940 | 0.977 | 0.983 | 0.748 |
| Pituitary | 0.901 | 0.917 | 0.939 | 0.563 |
| **Overall** | **0.884** | **0.883** | **0.919** | **0.608** |

### Key Observations

- Meningioma achieved the highest segmentation mAP50 of 98.3%.
- Pituitary achieved a segmentation mAP50 of 93.9%.
- Glioma achieved a segmentation mAP50 of 83.3%.
- Overall segmentation mAP50 reached 91.9%.

These results indicate that segmentation performance varies across tumor categories, with Glioma presenting the greatest challenge among the three classes.

---

# 📈 Evaluation Visualizations

This section contains the evaluation plots generated during model testing.

## 1. Classification Confusion Matrix

<img src="plots/confusion_matrix.png" width="750" alt="Classification Confusion Matrix">

## 2. ROC Curve

<img src="plots/ROC_Curve.png" width="750" alt="Classification ROC Curve">

## 3. Precision-Recall Curve

<img src="plots/precision_recall_curve.png" width="750" alt="Classification Precision Recall Curve">

## 4. Prediction Confidence Distribution

<img src="plots/prediction confidence distribution.png" width="750" alt="Prediction Confidence Distribution">

## 5. Training and Validation Learning Curves

<img src="plots/learning_curve.png" width="750" alt="Training and Validation Learning Curves">

---

# 🖼️ Prediction Examples

This section demonstrates the behavior of NeuroScan on MRI images.

## Classification Examples

<div align="center">

<img src="assets/classification_examples.png" width="512" alt="Brain MRI Classification Examples">

*Four-class classification examples.*

</div>

## Segmentation Examples

<div align="center">

<img src="assets/segmentation_examples.png" width="512" alt="Brain MRI Segmentation Examples">

*Tumor localization and segmentation results.*

</div>

---

# 📁 Project Structure

The following tree represents the main project directories and files.

```text
NeuroScan/
│
├── Brain_tumor_classification.ipynb
├── Brain_tumor_object_detection.ipynb
│
├── BRISC_YOLO/
│   ├── data.yaml
│   │
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
│
├── dataset/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   │
│   ├── Validation/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   │
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
│
├── Models/
│   ├── model.keras
│   ├── model.onnx
│   ├── model_weights.weights.h5
│   └── yolo26n-seg.pt
│
├── MRI_Tumor_Web/
│   ├── backend/
│   │   ├── app.py
│   │   ├── models/
│   │   ├── static/
│   │   └── templates/
│   │
│   ├── README.md
│   └── requirements.txt
│
├── new_images/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   ├── pituitary/
│   │
│   └── segmentation_result_*.jpg
│
├── plots/
│   ├── confusion_matrix.png
│   ├── learning_curve.png
│   ├── precision_recall_curve.png
│   ├── prediction confidence distribution.png
│   └── ROC_Curve.png
│
├── runs/
│   └── segment/
│
├── weights/
│   └── yolo26n.pt
│
└── README.md
```

---

# 🛠️ Technology Stack

The project combines several technologies across deep learning, image processing, backend development, and frontend development.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Classification model development |
| Keras | Neural network implementation |
| EfficientNetV2-B3 | Brain tumor classification |
| PyTorch | Deep learning framework |
| Ultralytics | YOLO implementation |
| YOLO26n-seg | Tumor instance segmentation |
| ONNX | Classification model conversion and deployment format |
| Flask | Backend web framework |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| HTML5 | Frontend structure |
| CSS3 | User interface styling |
| JavaScript | Frontend functionality |

---

# ⚙️ Installation

Follow these steps to run NeuroScan locally.

## 1. Clone the Repository

```bash
git clone https://github.com/Erfanjenab/Brain-Tumor-Classification-Using-Transfer-Learning.git
```

```bash
cd NeuroScan
```

## 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

## 3. Install Dependencies

Navigate to the web application directory:

```bash
cd MRI_Tumor_Web
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Make sure that the installed TensorFlow, PyTorch, ONNX Runtime, and Ultralytics versions are compatible with your environment.

---

# 🚀 Running the Application

After installing the dependencies, navigate to the project directory:

```bash
cd MRI_Tumor_Web
```

Run the Flask application:

```bash
python backend/app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

Upload a brain MRI image and let NeuroScan process it through the two-stage AI pipeline.

---

# 📦 Model Downloads

All trained model files are included in the repository under the `Models/` directory.

| Model | Architecture | Format | Location |
|---|---|---|---|
| Classification Model | EfficientNetV2-B3 | Keras | `Models/model.keras` |
| Classification Model | EfficientNetV2-B3 | ONNX | `Models/model.onnx` |
| Classification Weights | EfficientNetV2-B3 | H5 | `Models/model_weights.weights.h5` |
| Segmentation Model | YOLO26n-seg | PyTorch | `Models/yolo26n-seg.pt` |

**Note:** The ONNX model is the exported version of the classification model and provides an alternative deployment format.

---

# ⚠️ Limitations

Although NeuroScan demonstrates the integration of modern deep learning techniques for brain MRI analysis, several limitations should be considered.

- Model performance depends on the quality and distribution of the training datasets.
- Classification performance may vary across different MRI acquisition conditions.
- Segmentation accuracy varies between tumor categories.
- The system has not been clinically validated.
- Predictions should not be considered definitive medical diagnoses.
- Performance on external datasets and unseen clinical environments requires further evaluation.

---

# 🔮 Future Improvements

Potential directions for future development include:

- [ ] Evaluate the models on independent external MRI datasets.
- [ ] Improve Glioma segmentation performance.
- [ ] Perform systematic hyperparameter optimization.
- [ ] Add more comprehensive model evaluation metrics.
- [ ] Optimize inference latency and memory consumption.
- [ ] Deploy the application using Docker.
- [ ] Add REST API endpoints for external integrations.
- [ ] Improve the user interface and visualization experience.
- [ ] Implement model monitoring and prediction logging.
- [ ] Investigate model explainability techniques such as Grad-CAM.

---

# 🏥 Medical Disclaimer

**NeuroScan is an experimental deep learning project developed for educational and research purposes.**

It is not a clinically validated medical device and should not be used as a substitute for professional medical diagnosis, radiological interpretation, or clinical decision-making.

All predictions and segmentation results are generated by machine learning models and may contain errors.

Medical decisions must always be made by qualified healthcare professionals.

---

# 👨‍💻 Author

<div align="center">

### Erfan Jenab

Machine Learning & Deep Learning Developer

<br>

[![GitHub](https://img.shields.io/badge/GitHub-Erfanjenab-181717?style=for-the-badge&logo=github)](https://github.com/Erfanjenab)

<br>

**Interested in Machine Learning, Deep Learning, Computer Vision, and AI-powered applications.**

<br>

⭐ If you find this project interesting, consider giving it a star!

</div>

---

<div align="center">

### 🧠 NeuroScan
**Bringing Deep Learning into Brain MRI Analysis**

*Built with Python, TensorFlow, PyTorch, YOLO, and Flask.*

</div>