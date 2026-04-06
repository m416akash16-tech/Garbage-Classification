import os, time, argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# -------------------------
# Data loaders
# -------------------------
def get_loaders(data_dir, img_size=224, batch_size=32, workers=4):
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
    train_ds = datasets.ImageFolder(os.path.join(data_dir,"train"), transform=train_tfms)
    val_ds = datasets.ImageFolder(os.path.join(data_dir,"val"), transform=val_tfms)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, train_ds.classes

# -------------------------
# Model
# -------------------------
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=6):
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
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    def forward(self,x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# -------------------------
# Training utilities
# -------------------------
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss=0.0; correct=0; total=0
    for imgs, labels in loader:
        imgs=imgs.to(device); labels=labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward(); optimizer.step()
        running_loss += loss.item()*imgs.size(0)
        preds = out.argmax(1)
        correct += (preds==labels).sum().item()
        total += imgs.size(0)
    return running_loss/total, correct/total

def eval_model(model, loader, criterion, device):
    model.eval()
    running_loss=0.0; correct=0; total=0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs=imgs.to(device); labels=labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            running_loss += loss.item()*imgs.size(0)
            preds = out.argmax(1)
            correct += (preds==labels).sum().item()
            total += imgs.size(0)
    return running_loss/total, correct/total

# -------------------------
# Main
# -------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, classes = get_loaders(args.data_dir, img_size=args.img_size,
                                                    batch_size=args.batch_size, workers=args.workers)
    num_classes = len(classes)
    model = BaselineCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        t0=time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        print(f"[Epoch {epoch}] train_loss:{train_loss:.4f} train_acc:{train_acc:.4f} val_loss:{val_loss:.4f} val_acc:{val_acc:.4f} time:{time.time()-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model_state':model.state_dict(), 'classes':classes}, os.path.join(args.output_dir, "best_baseline.pt"))
    print("Best val acc:", best_acc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    args=p.parse_args()
    main(args)
