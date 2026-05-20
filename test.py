import os
import pandas as pd
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models
import requests
import json

# Test image loading
image = Image.open('data/images/dog.jpg').convert('RGB')
print("Image loaded! Size:", image.size)

# Test transform
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
tensor = transform(image).unsqueeze(0)
print("Transform worked! Shape:", tensor.shape)

# Test model
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.eval()
print("Model loaded!")

# Test prediction
with torch.no_grad():
    outputs = model(tensor)
probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
top5_prob, top5_idx = torch.topk(probabilities, 5)
print("Prediction worked!")
print("Top prob:", top5_prob[0].item())

# Test CSV save
df = pd.DataFrame([{"image": "dog.jpg", "confidence": 99.0}])
df.to_csv("data/predictions.csv", index=False)
print("CSV saved!")