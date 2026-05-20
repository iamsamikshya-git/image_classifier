import gradio as gr
from PIL import Image
from src.classifier import load_model, load_labels, predict_image
import tempfile
import os

model = load_model()
labels = load_labels()

def classify_image(image):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        image.save(f.name)
        results = predict_image(f.name, model, labels)
    os.unlink(f.name)
    output = ""
    for i, r in enumerate(results):
        bar = "█" * int(r["confidence"] / 5)
        output += f"#{i+1} {r['label']:<30} {r['confidence']}% {bar}\n"
    return output

demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Textbox(label="Top 5 Predictions", lines=6),
    title="🖼️ Image Classifier",
    description="Upload any image and get top 5 predictions using a ResNet50 model trained on ImageNet (1000 classes).",
    examples=[]
)

if __name__ == "__main__":
    demo.launch()