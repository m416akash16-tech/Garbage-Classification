# efficientnetv2_attention.py
"""
EfficientNetV2 backbone + simple attention module.
Requires timm.
Usage:
python efficientnetv2_attention.py --data_dir ./data --epochs 15 --pretrained
"""
import os, time, argparse
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm

# -------------------------
# Attention module (CBAM-like simplified)
# -------------------------
class SimpleAttentionModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels//reduction),
            nn.ReLU(),
            nn.Linear(channels//reduction, channels),
            nn.Sigmoid()
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2,1,kernel_size=7,padding=3),
            nn.Sigmoid()
        )
    def forward(self,x):
        b,c,h,w = x.shape
        ch = self.mlp(x).view(b,c,1,1)
        x = x * ch
        avg = x.mean(dim=1,keepdim=True)
        mx = x.max(dim=1,keepdim=True)[0]
        sp = torch.cat([avg,mx], dim=1)
        sp = self.spatial_conv(sp)
        x = x * sp
        return x

# -------------------------
# Model wrapper
# -------------------------
class EffNetV2Att(nn.Module):
    def __init__(self, backbone_name='efficientnetv2_s', pretrained=True, num_classes=6):
        super().__init__()
        backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        self.backbone = backbone
        in_ch = backbone.num_features
        self.att = SimpleAttentionModule(in_ch)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, num_classes)
    def forward(self,x):
        feats = self.backbone.forward_features(x)  # timm API
        feats = self.att(feats)
        pooled = self.pool(feats).flatten(1)
        return self.fc(pooled)

# -------------------------
# Data + train loops (similar to previous scripts)
# -------------------------
def get_loaders(data_dir, img_size=224, batch_size=32, workers=4):
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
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
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True), \
           DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True), train_ds.classes

def train_epoch(model, loader, criterion, optimizer, device):
    model.train(); running_loss=0.0; correct=0; total=0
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
    model.eval(); running_loss=0.0; correct=0; total=0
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

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, classes = get_loaders(args.data_dir, img_size=args.img_size,
                                                    batch_size=args.batch_size, workers=args.workers)
    num_classes = len(classes)
    model = EffNetV2Att(backbone_name=args.backbone, pretrained=args.pretrained, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_acc=0.0; os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        t0=time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        print(f"[Epoch {epoch}] train_acc:{train_acc:.4f} val_acc:{val_acc:.4f} time:{time.time()-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model_state':model.state_dict(), 'classes':classes}, os.path.join(args.output_dir, "best_effnetv2_att.pt"))
    print("Best val acc:", best_acc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--backbone", default="efficientnetv2_s", help="timm backbone (efficientnetv2_s recommended)")
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--pretrained", action='store_true')
    p.add_argument("--workers", type=int, default=4)
    args=p.parse_args()
    main(args)
