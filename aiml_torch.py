import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image

DATA_DIR = "Indian-Traffic Sign-Dataset/Images"
IMG_SIZE = 64
BATCH_SIZE = 64
SEED = 123
EPOCHS = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BEST_MODEL_PATH = "traffic_signs_best.pt"
FINAL_MODEL_PATH = "traffic_signs_final.pt"

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

parser = argparse.ArgumentParser(description="Traffic Sign Classifier (PyTorch)")
parser.add_argument("--image", type=str, default=None, help="Optional image to classify")
parser.add_argument("--predict-only", action="store_true", help="Skip training, only predict using a saved model")
parser.add_argument("--model", type=str, default=BEST_MODEL_PATH, help="Path to saved .pt model for --predict-only")
args = parser.parse_args()

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomApply([transforms.RandomRotation(8)], p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
])

val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
])

full_ds = datasets.ImageFolder(DATA_DIR, transform=train_tfms)
CLASS_NAMES = full_ds.classes
num_classes = len(CLASS_NAMES)
print("Detected classes:", num_classes)
print(CLASS_NAMES[:10])

val_len = int(0.2 * len(full_ds))
train_len = len(full_ds) - val_len
train_ds, val_ds = random_split(full_ds, [train_len, val_len], generator=torch.Generator().manual_seed(SEED))
val_ds.dataset = datasets.ImageFolder(DATA_DIR, transform=val_tfms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)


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

model = TrafficSignCNN(num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4, min_lr=1e-6)

class EarlyStopping:
    def __init__(self, patience=8):
        self.patience = patience
        self.best = float('inf')
        self.count = 0
        self.stop = False
        self.best_state = None
    def step(self, val_loss, model):
        if val_loss < self.best - 1e-6:
            self.best = val_loss
            self.count = 0
            self.best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        else:
            self.count += 1
            if self.count >= self.patience:
                self.stop = True

es = EarlyStopping(patience=8)

@torch.no_grad()
def predict_image(img_path, model):
    model.eval()
    img = Image.open(img_path).convert('RGB')
    t = val_tfms
    x = t(img).unsqueeze(0).to(DEVICE)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx])

# --------- Predict-only fast path ----------
if args.predict_only:
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")
    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    if args.image is None:
        raise SystemExit("Please provide --image <path> with --predict-only")
    label, prob = predict_image(args.image, model)
    print("Predicted:", label)
    print("Probability:", f"{prob:.4f}")
    raise SystemExit(0)

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

best_val_acc = 0.0
for epoch in range(1, EPOCHS+1):
    model.train()
    tloss = 0.0
    tcorrect = 0
    tsamples = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        tloss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        tcorrect += (preds == yb).sum().item()
        tsamples += xb.size(0)

    model.eval()
    vloss = 0.0
    vcorrect = 0
    vsamples = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            vloss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            vcorrect += (preds == yb).sum().item()
            vsamples += xb.size(0)

    tloss /= max(tsamples,1)
    vloss /= max(vsamples,1)
    tacc = tcorrect / max(tsamples,1)
    vacc = vcorrect / max(vsamples,1)

    history["train_loss"].append(tloss)
    history["val_loss"].append(vloss)
    history["train_acc"].append(tacc)
    history["val_acc"].append(vacc)

    scheduler.step(vloss)
    es.step(vloss, model)

    print(f"Epoch {epoch:02d}/{EPOCHS} - loss: {tloss:.4f} acc: {tacc:.4f} - val_loss: {vloss:.4f} val_acc: {vacc:.4f}")

    
    if vacc > best_val_acc:
        best_val_acc = vacc
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"Saved new best model -> {BEST_MODEL_PATH}")

    if es.stop:
        print("Early stopping triggered.")
        break


torch.save(model.state_dict(), FINAL_MODEL_PATH)
print(f"Saved final model -> {FINAL_MODEL_PATH}")

if os.path.exists(BEST_MODEL_PATH):
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))


all_true = []
all_pred = []
model.eval()
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(DEVICE)
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_pred.append(preds)
        all_true.append(yb.numpy())

all_true = np.concatenate(all_true)
all_pred = np.concatenate(all_pred)

print("Classification report:")
print(classification_report(all_true, all_pred, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(all_true, all_pred)

def save_training_curves(hist):
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(hist['train_loss'], label='train_loss')
    plt.plot(hist['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(hist['train_acc'], label='train_acc')
    plt.plot(hist['val_acc'], label='val_acc')
    plt.title('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    print('Saved plot: training_curves.png')


def save_confusion_matrix(cm, classes, normalize=True, title='Confusion matrix'):
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-12)
    plt.figure(figsize=(10,8))
    plt.imshow(cm, interpolation='nearest', aspect='auto')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print('Saved plot: confusion_matrix.png')

save_training_curves(history)
save_confusion_matrix(cm, CLASS_NAMES, normalize=True)

# --------- Optional: classify a single image at the end ----------
if args.image is not None:
    label, prob = predict_image(args.image, model)
    print("Predicted:", label, "prob:", f"{prob:.4f}")
