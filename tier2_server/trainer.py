import os
import json
import time
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

DATASET_DIR = "tier2_server/dataset"
REGISTRY_DIR = "tier2_server/registry"
REGISTRY_META = os.path.join(REGISTRY_DIR, "registry.json")

def get_next_version():
    if not os.path.exists(REGISTRY_META):
        return 1, []
    with open(REGISTRY_META, "r") as f:
        history = json.load(f)
    return len(history) + 1, history

def train_and_export(epochs=5):
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

    train_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "train"), transform=train_transform)
    val_ds = datasets.ImageFolder(os.path.join(DATASET_DIR, "val"), transform=val_transform)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    num_classes = len(train_ds.classes)

    # Load pre-trained MobileNetV2 and freeze feature extractor
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier head
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.003)

    # Train
    model.train()
    for epoch in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    # Evaluate validation accuracy
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = round(correct / total, 4) if total > 0 else 0.0
    train_duration = round(time.time() - start_time, 2)

    # Export to ONNX for Tier 1 Edge deployment
    version, history = get_next_version()
    model_filename = f"model_v{version}.onnx"
    model_path = os.path.join(REGISTRY_DIR, model_filename)

    model.cpu()
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy_input, model_path,
        input_names=["input"], output_names=["output"],
        dynamo=False
    )

    # Update central registry
    entry = {
        "version": version,
        "filename": model_filename,
        "classes": train_ds.classes,
        "val_accuracy": val_acc,
        "train_samples": len(train_ds),
        "train_time_sec": train_duration,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    history.append(entry)
    with open(REGISTRY_META, "w") as f:
        json.dump(history, f, indent=2)

    return entry

if __name__ == "__main__":
    print("Training initial v1 model...")
    print(train_and_export())