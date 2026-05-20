# 🖼️ Image Classifier — Computer Vision Project

An image classification tool that identifies objects in images using a pre-trained
ResNet50 model trained on ImageNet (1000 classes), with an interactive web UI for
real-time predictions.

---

## 📌 Project Overview

This project explores the use of deep learning models for computer vision tasks.
It uses a pre-trained ResNet50 model to classify images into 1000 ImageNet categories,
evaluates predictions with confidence scores, and provides an interactive Gradio web UI
for real-time image classification.

---

## 🧠 Model

- **Model:** ResNet50 pretrained on ImageNet via TorchVision
- **Task:** Multi-class Image Classification (1000 classes)
- **Dataset:** Sample images (dog, cat, car, plane)

---

## 📊 Results

| Image | Top Prediction | Confidence | Top 2 | Top 3 |
|-------|---------------|------------|-------|-------|
| dog.jpg | Golden Retriever | 87.24% | Irish Setter | tennis ball |
| cat.jpg | Tabby Cat | 69.35% | Tiger Cat | Lynx |
| car.jpg | Sports Car | 18.03% | Loupe | Car Wheel |
| plane.jpg | Airliner | 99.51% | Wing | Military Aircraft |

**Average Confidence: 68.53%**

### Confidence per Image
![Results](assets/results.png)

### Confidence Distribution
![Confidence](assets/confidence_distribution.png)

---

## 📓 Exploratory Data Analysis

Full analysis available in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)

### Confidence Chart
![Confidence Chart](assets/confidence_chart.png)

---

## 🖥️ Web UI Demo

Built with **Gradio** — upload any image and get top 5 predictions with confidence scores.

![Demo UI](assets/demo.png)

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/image_classifier.git
cd image_classifier
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your images
Place `.jpg` images inside `data/images/` folder.

### 5. Run the classifier
```bash
python src/classifier.py
```

### 6. Launch the web UI
```bash
python app.py
```
Then open `http://localhost:7860` in your browser.

### 7. Explore the notebook
```bash
cd notebooks
jupyter notebook analysis.ipynb
```

---

## 🛠️ Tech Stack

- Python
- PyTorch & TorchVision
- Gradio
- Pandas
- Matplotlib / Seaborn
- Pillow
- Jupyter Notebook

---

## 📁 Project Structure
image_classifier/
├── assets/
│   ├── demo.png                   # Gradio UI screenshot
│   ├── results.png                # Confidence bar charts
│   ├── confidence_chart.png       # EDA chart
│   └── confidence_distribution.png # EDA chart
├── data/
│   ├── images/                    # Input images
│   │   ├── dog.jpg
│   │   ├── cat.jpg
│   │   ├── car.jpg
│   │   └── plane.jpg
│   └── predictions.csv            # Model predictions
├── notebooks/
│   └── analysis.ipynb             # Exploratory data analysis
├── src/
│   └── classifier.py              # Core model and prediction logic
├── app.py                         # Gradio web UI
├── requirements.txt
└── README.md

---

## 💡 Key Learnings

- How convolutional neural networks (CNNs) work for image classification
- Using pretrained ResNet50 models via TorchVision
- Image preprocessing and transformation pipelines
- Evaluating model predictions with confidence scores
- Building interactive computer vision demos with Gradio