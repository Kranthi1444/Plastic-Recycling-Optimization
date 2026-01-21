import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
import random
import shutil

# -------------------------------
# Paths
# -------------------------------
data_dir = "Dataset_Type"
train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "val")
model_save_path = "models/plastic_type_6classes.pth"

# -------------------------------
# Hyperparameters
# -------------------------------
num_classes = 6
batch_size = 32
epochs = 10
lr = 1e-3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Automatic train/val split if val folder doesn't exist
# -------------------------------
if not os.path.exists(val_dir):
    print("Validation folder not found. Creating val split from train...")
    os.makedirs(val_dir, exist_ok=True)
    for cls in os.listdir(train_dir):
        cls_path = os.path.join(train_dir, cls)
        if os.path.isdir(cls_path):
            val_cls_path = os.path.join(val_dir, cls)
            os.makedirs(val_cls_path, exist_ok=True)
            images = os.listdir(cls_path)
            random.shuffle(images)
            n_val = int(0.2 * len(images))  # 20% for validation
            for img in images[:n_val]:
                shutil.move(os.path.join(cls_path, img), os.path.join(val_cls_path, img))

# -------------------------------
# Transforms
# -------------------------------
train_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -------------------------------
# Datasets & Loaders
# -------------------------------
train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# -------------------------------
# Model
# -------------------------------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)  # updated warning fix
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# -------------------------------
# Class names for display (strip numeric prefixes)
# -------------------------------
classes = ["PET","HDPE","PVC","LDPE","PP","PS"]

# -------------------------------
# Training loop
# -------------------------------
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    train_acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(train_loader):.4f} | Acc: {train_acc:.2f}%")

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    val_acc = 100 * val_correct / val_total
    print(f"Validation Acc: {val_acc:.2f}%")

# -------------------------------
# Save model
# -------------------------------
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), model_save_path)
print(f"Model saved at {model_save_path}")
