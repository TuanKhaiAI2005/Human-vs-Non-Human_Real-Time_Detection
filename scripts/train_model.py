import os
from PIL import Image, ImageFile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm
from collections import Counter

# ------------------------- FIX LỖI ẢNH HỎNG -------------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True
def safe_loader(path):
    try:
        return Image.open(path).convert("RGB")
    except:
        print(f"[SKIP] Lỗi ảnh: {path}")
        return Image.new("RGB", (128,128), (0,0,0))

# ------------------------- CONFIG -------------------------
base_dir = r"C:\Users\Business\PycharmProjects\phaihienchuyendong"
train_dir = os.path.join(base_dir, "dataset", "train")
val_dir   = os.path.join(base_dir, "dataset", "val")
model_dir = os.path.join(base_dir, "model")
os.makedirs(model_dir, exist_ok=True)

num_classes = 2
batch_size = 32
lr = 1e-4
epochs = 20
device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    torch.backends.cudnn.benchmark = True

# ------------------------- TRANSFORMS -------------------------
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(128, scale=(0.6,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
    transforms.ToTensor(),
])

transform_val = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
])

# ------------------------- DATASET + DATALOADER -------------------------
train_dataset = datasets.ImageFolder(train_dir, transform=transform_train, loader=safe_loader)
val_dataset   = datasets.ImageFolder(val_dir, transform=transform_val, loader=safe_loader)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# ------------------------- CLASS WEIGHTS -------------------------
counts = Counter([label for _, label in train_dataset.samples])
total = sum(counts.values())
weights = [total / (counts[i]+1e-6) for i in range(len(counts))]
class_weights = torch.tensor(weights, dtype=torch.float).to(device)
print("Class weights:", class_weights.tolist())

# ------------------------- MODEL -------------------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(device)

# Freeze backbone 3 epoch đầu
for param in model.features.parameters():
    param.requires_grad = False

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

# ------------------------- TRAIN LOOP -------------------------
for epoch in range(1, epochs+1):
    print(f"\n===== Epoch {epoch}/{epochs} =====")

    # ---- TRAIN ----
    model.train()
    train_loss = 0
    correct = 0
    for imgs, labels in tqdm(train_loader, desc="Training", ncols=100):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    train_acc = correct / len(train_dataset)
    print(f"Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f}")

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0
    val_correct = 0

    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc="Validating", ncols=100):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            val_correct += (outputs.argmax(1) == labels).sum().item()

    val_acc = val_correct / len(val_dataset)
    print(f"Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.4f}")

    # ---- Scheduler ----
    scheduler.step(val_acc)

    # ---- Unfreeze backbone sau 3 epoch ----
    if epoch == 3:
        print(" Unfreeze backbone, giảm lr để fine-tune")
        for param in model.features.parameters():
            param.requires_grad = True
        optimizer = torch.optim.Adam(model.parameters(), lr=lr/10)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

# ---- Save cuối cùng ----
model_path = os.path.join(model_dir, "lan6.pth")
torch.save(model.state_dict(), model_path)
print(f"\n Model saved: {model_path}")
