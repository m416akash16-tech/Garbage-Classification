#!/usr/bin/env python3
"""
train_single.py

Train a single model (baseline or mobilenet_v2) from scratch, write per-epoch CSV log,
and save best checkpoint as checkpoints/<model>/best_<model>.pt

Usage example:
python train_single.py --model baseline --data_dir /content/drive/MyDrive/waste-classification/data \
    --out_root /content/drive/MyDrive/waste-classification/checkpoints --epochs 12 --batch_size 32 --img_size 224 --workers 2
"""
import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# -------------------------
# Baseline CNN (same as before)
# -------------------------
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.BatchNorm2d(128), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128,256),
            nn.ReLU(),
            nn.Linear(256,1)  # placeholder, will be replaced
        )

    def forward(self,x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# -------------------------
# Helpers
# -------------------------
def get_loaders(data_dir, img_size=224, batch_size=32, workers=2, pin_memory=False):
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tfms = transforms.Compose([
        transforms.Resize(int(img_size*1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir,'train'), transform=train_tfms)
    val_ds = datasets.ImageFolder(os.path.join(data_dir,'val'), transform=val_tfms)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin_memory)
    return train_loader, val_loader, train_ds.classes

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0; correct = 0; total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return running_loss/total, correct/total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0; correct = 0; total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device); labels = labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
    return running_loss/total, correct/total

# -------------------------
# model factory (only baseline and mobilenet_v2)
# -------------------------
def get_model_by_name(name, num_classes, device):
    name = name.lower()
    if name == 'baseline':
        model = BaselineCNN(num_classes=num_classes)
        # replace last linear to match num_classes
        model.classifier[-1] = nn.Linear(256, num_classes)
        return model.to(device)
    elif name == 'mobilenet_v2' or name == 'mobilenet':
        try:
            m = models.mobilenet_v2(weights=None)
        except Exception:
            m = models.mobilenet_v2(pretrained=False)
        m.classifier[1] = nn.Linear(m.last_channel, num_classes)
        return m.to(device)
    else:
        raise ValueError("Unsupported model. Use 'baseline' or 'mobilenet_v2'.")

# -------------------------
# main trainer
# -------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="baseline | mobilenet_v2")
    p.add_argument("--data_dir", required=True, help="path to data with train/val subfolders")
    p.add_argument("--out_root", required=True, help="checkpoints root folder")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    print("Device:", device)
    train_loader, val_loader, classes = get_loaders(args.data_dir, img_size=args.img_size,
                                                     batch_size=args.batch_size, workers=args.workers,
                                                     pin_memory=(device.type=='cuda'))
    num_classes = len(classes)
    model = get_model_by_name(args.model, num_classes, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out_dir = os.path.join(args.out_root, args.model)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{args.model}_log.csv")
    # write header (overwrite any existing file)
    with open(log_path, 'w') as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

    best_val = 0.0
    best_ckpt = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        elapsed = time.time() - t0
        print(f"[{args.model}] Epoch {epoch}/{args.epochs} time:{elapsed:.1f}s train_loss:{train_loss:.4f} train_acc:{train_acc:.4f} val_loss:{val_loss:.4f} val_acc:{val_acc:.4f}")
        # append to CSV
        with open(log_path, 'a') as f:
            f.write(f"{epoch},{train_loss:.6f},{train_acc:.6f},{val_loss:.6f},{val_acc:.6f}\n")
        # save best checkpoint
        if val_acc > best_val:
            best_val = val_acc
            ckpt = {'model_state': model.state_dict(), 'classes': classes, 'epoch': epoch}
            best_ckpt = os.path.join(out_dir, f"best_{args.model}.pt")
            torch.save(ckpt, best_ckpt)
            print("Saved best checkpoint:", best_ckpt, "val_acc:", best_val)
    print("Training finished. Best val_acc:", best_val)
    print("Log file:", log_path)
    if best_ckpt:
        print("Best checkpoint:", best_ckpt)

if __name__ == "__main__":
    main()
