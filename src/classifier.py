import os
import sys
import json
import torch
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image

# Load pretrained ResNet50 model
def load_model():
    print("Loading pretrained ResNet50 model...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.eval()
    return model

# Load ImageNet class labels
def load_labels():
    print("Loading ImageNet labels...")
    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    response = requests.get(url)
    return json.loads(response.text)

# Preprocess image for ResNet
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)

# Predict single image
def predict_image(image_path, model, labels):
    tensor = preprocess_image(image_path)
    with torch.no_grad():
        outputs = model(tensor)
    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    top5_prob, top5_idx = torch.topk(probabilities, 5)
    results = []
    for prob, idx in zip(top5_prob, top5_idx):
        results.append({
            "label": labels[idx.item()],
            "confidence": round(prob.item() * 100, 2)
        })
    return results

# Run predictions on all images
def run_evaluation(model, labels):
    image_dir = "data/images"
    supported = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    results = []

    files = os.listdir(image_dir)
    print(f"Found {len(files)} files in {image_dir}")

    for filename in files:
        if filename.lower().endswith(supported):
            path = os.path.join(image_dir, filename)
            print(f"Processing {filename}...")
            try:
                preds = predict_image(path, model, labels)
                results.append({
                    "image": filename,
                    "top_prediction": preds[0]["label"],
                    "confidence": preds[0]["confidence"],
                    "top2": preds[1]["label"],
                    "top3": preds[2]["label"]
                })
                print(f"  → {preds[0]['label']} ({preds[0]['confidence']}%)")
            except Exception as e:
                print(f"  → ERROR: {e}")

    print(f"\nSuccessfully processed {len(results)} images")
    return pd.DataFrame(results)

# Plot results
def plot_results(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confidence bar chart
    sns.barplot(data=df, x="image", y="confidence", ax=axes[0], color="steelblue")
    axes[0].set_title("Top Prediction Confidence per Image")
    axes[0].set_xlabel("Image")
    axes[0].set_ylabel("Confidence (%)")
    axes[0].tick_params(axis="x", rotation=15)

    # Horizontal bar with labels
    axes[1].barh(df["image"], df["confidence"], color="steelblue")
    axes[1].set_title("Predicted Labels")
    axes[1].set_xlabel("Confidence (%)")
    for i, (label, conf) in enumerate(zip(df["top_prediction"], df["confidence"])):
        axes[1].text(1, i, f"{label} ({conf}%)", va="center", fontsize=9)

    plt.tight_layout()

    os.makedirs("assets", exist_ok=True)
    plt.savefig("assets/results.png")
    print("Plot saved to assets/results.png")
    plt.show()

if __name__ == "__main__":
    model = load_model()
    labels = load_labels()

    df = run_evaluation(model, labels)

    if df.empty:
        print("No images processed. Check data/images folder.")
        sys.exit(1)

    print("\n--- Predictions Summary ---")
    print(df.to_string(index=False))

    plot_results(df)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/predictions.csv", index=False)
    print("CSV saved to data/predictions.csv")
    print("\nDone!")