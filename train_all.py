import os
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import timm

# --------------------------
# Data loaders
# --------------------------
def get_loaders(data_dir, img_size=224, batch_size=32, workers=4, pin_memory=True):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Expected train/val folders under {data_dir}. Got: {os.listdir(data_dir)}")

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tfms = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=pin_memory)
    return train_loader, val_loader, train_ds.classes

# --------------------------
# Training utilities
# --------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return running_loss / total, correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
    return running_loss / total, correct / total

# --------------------------
# Attention module used by EfficientNet wrapper
# --------------------------
class SimpleAttentionModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(4, channels // reduction)),
            nn.ReLU(),
            nn.Linear(max(4, channels // reduction), channels),
            nn.Sigmoid()
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.shape
        ch = self.mlp(x).view(b, c, 1, 1)
        x = x * ch
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True)[0]
        sp = torch.cat([avg, mx], dim=1)
        sp = self.spatial_conv(sp)
        x = x * sp
        return x

# --------------------------
# Model factory (no pretrained weights)
# --------------------------
def get_model(name, num_classes, device, backbone='efficientnetv2_s', img_size=224):
    name = name.lower()
    if name == 'vit':
        # try to create ViT with provided img_size if timm supports it
        try:
            model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes, img_size=img_size)
        except Exception:
            # fallback: create default 224 model (may require input 224)
            model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)
        return model.to(device)

    if name == 'efficientnetv2_attention' or name == 'effnet':
        # build backbone (try efficientnetv2_s, fall back to efficientnet_b0)
        try:
            backbone_model = timm.create_model(backbone, pretrained=False, num_classes=0)
        except Exception:
            backbone_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
        in_ch = getattr(backbone_model, 'num_features', None)
        if in_ch is None:
            # try alternative attribute name
            in_ch = backbone_model.num_features if hasattr(backbone_model, 'num_features') else backbone_model.feature_info.channels()[-1]
        class EffWrapper(nn.Module):
            def __init__(self, backbone_mod, in_ch, ncls):
                super().__init__()
                self.backbone = backbone_mod
                self.att = SimpleAttentionModule(in_ch)
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Linear(in_ch, ncls)
            def forward(self, x):
                feats = self.backbone.forward_features(x)
                feats = self.att(feats)
                pooled = self.pool(feats).flatten(1)
                return self.fc(pooled)
        model = EffWrapper(backbone_model, in_ch, num_classes)
        return model.to(device)

    if name == 'modular':
        # ResNet50-based modular head, no pretrained
        res = models.resnet50(pretrained=False)
        feat_dim = res.fc.in_features
        res.fc = nn.Identity()
        class ModularNet(nn.Module):
            def __init__(self, backbone, feat_dim, num_classes):
                super().__init__()
                self.backbone = backbone
                self.shared_bn = nn.BatchNorm1d(feat_dim)
                self.heads = nn.ModuleDict({'head_0': nn.Linear(feat_dim, num_classes)})
                self.active = 'head_0'
            def forward(self, x):
                feats = self.backbone(x)
                feats = self.shared_bn(feats)
                out = self.heads[self.active](feats)
                return out
            def add_head(self, name, out_dim):
                self.heads[name] = nn.Linear(feat_dim, out_dim)
        model = ModularNet(res, feat_dim, num_classes)
        return model.to(device)

    raise ValueError(f"Unsupported model name: {name}")

# --------------------------
# Runner for a single model
# --------------------------
def run_training(model_name, data_dir, out_dir, epochs=12, batch_size=32, img_size=224, lr=3e-4, workers=4, backbone='efficientnetv2_s'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Running {model_name} | img_size={img_size} batch_size={batch_size}")
    train_loader, val_loader, classes = get_loaders(data_dir, img_size=img_size, batch_size=batch_size, workers=workers, pin_memory=(device.type=='cuda'))
    num_classes = len(classes)
    model = get_model(model_name, num_classes, device, backbone=backbone, img_size=img_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{model_name}_log.csv")
    with open(log_path, 'w') as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

    best_val = 0.0
    for epoch in range(1, epochs+1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        elapsed = time.time() - t0
        print(f"[{model_name}] Epoch {epoch}/{epochs} time:{elapsed:.1f}s train_loss:{train_loss:.4f} train_acc:{train_acc:.4f} val_loss:{val_loss:.4f} val_acc:{val_acc:.4f}")
        with open(log_path, 'a') as f:
            f.write(f"{epoch},{train_loss:.6f},{train_acc:.6f},{val_loss:.6f},{val_acc:.6f}\n")
        if val_acc > best_val:
            best_val = val_acc
            ckpt = {'model_state': model.state_dict(), 'classes': classes, 'epoch': epoch}
            ckpt_path = os.path.join(out_dir, f"best_{model_name}.pt")
            torch.save(ckpt, ckpt_path)
            print(f"Saved best checkpoint to {ckpt_path} (val_acc={best_val:.4f})")
    print(f"[{model_name}] Done. Best val_acc: {best_val:.4f}. Logs & checkpoint in {out_dir}")

# --------------------------
# CLI
# --------------------------
def parse_models_arg(s):
    # comma separated or space separated
    parts = [p.strip() for p in s.replace(',', ' ').split() if p.strip()]
    return parts

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="Root data folder with train/val subfolders")
    p.add_argument("--out_root", required=True, help="Folder to store checkpoints/logs")
    p.add_argument("--models", default="vit,efficientnetv2_attention,modular", help="Comma-separated list of models to run")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone", type=str, default="efficientnetv2_s")
    args = p.parse_args()

    MODELS = parse_models_arg(args.models)

    for m in MODELS:
        out_dir = os.path.join(args.out_root, m)
        os.makedirs(out_dir, exist_ok=True)
        print("=== Starting training for model:", m)
        run_training(m, args.data_dir, out_dir, epochs=args.epochs, batch_size=args.batch_size, img_size=args.img_size, lr=args.lr, workers=args.workers, backbone=args.backbone)
    print("All requested models completed.")