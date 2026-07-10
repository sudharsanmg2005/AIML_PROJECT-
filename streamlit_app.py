import os
import io
import numpy as np
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

# --------- Config ---------
DATA_DIR = "Indian-Traffic Sign-Dataset/Images"
MODEL_PATH = "traffic_signs_best.pt"  # change to traffic_signs_final.pt if you prefer
IMG_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------- Classes from folder names ---------
def get_class_names(data_dir):
    classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    classes.sort()
    return classes

CLASS_NAMES = get_class_names(DATA_DIR)
NUM_CLASSES = len(CLASS_NAMES)

# --------- Transforms ---------
val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
])

# --------- Model (must match aiml_torch.py) ---------
class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.MaxPool2d(2), nn.Dropout(0.2),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
            nn.MaxPool2d(2), nn.Dropout(0.25),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
            nn.MaxPool2d(2), nn.Dropout(0.3),
        )
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x

@torch.no_grad()
def predict_image(pil_img, model):
    model.eval()
    x = val_tfms(pil_img).unsqueeze(0).to(DEVICE)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return idx, probs

# --------- Streamlit UI ---------
st.set_page_config(page_title="Traffic Sign Classifier", page_icon="🚦", layout="centered")
st.title("🚦 Traffic Sign Classifier")

st.write(f"Detected classes: {NUM_CLASSES}")
with st.expander("Show class labels"):
    st.write(CLASS_NAMES)

model_file = st.text_input("Model path", value=MODEL_PATH, help="Path to .pt model file")
load_model = st.button("Load / Reload Model")

# Keep model in session state
if "model" not in st.session_state:
    st.session_state.model = None

if load_model:
    if not os.path.exists(model_file):
        st.error(f"Model not found: {model_file}")
    else:
        m = TrafficSignCNN(NUM_CLASSES).to(DEVICE)
        m.load_state_dict(torch.load(model_file, map_location=DEVICE))
        st.session_state.model = m
        st.success(f"Loaded model from {model_file}")

uploaded = st.file_uploader("Upload an image", type=["png","jpg","jpeg","bmp","webp"]) 

col1, col2 = st.columns(2)
with col1:
    if uploaded:
        img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
        st.image(img, caption="Input", use_column_width=True)

with col2:
    if uploaded and st.session_state.model is not None:
        idx, probs = predict_image(img, st.session_state.model)
        st.subheader("Prediction")
        st.write(f"Label: **{CLASS_NAMES[idx]}**")
        st.write(f"Confidence: **{probs[idx]:.4f}**")
        # Show top-5
        topk = min(5, NUM_CLASSES)
        top_idx = np.argsort(probs)[::-1][:topk]
        st.write("Top predictions:")
        for i in top_idx:
            st.write(f"{CLASS_NAMES[i]}: {probs[i]:.4f}")
    elif uploaded and st.session_state.model is None:
        st.info("Load a model first.")

st.caption("Model architecture and transforms must match training (aiml_torch.py)")
