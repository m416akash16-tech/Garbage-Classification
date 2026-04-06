# modular_adaptive.py
"""
Modular/adaptive classifier demo.
ResNet50 backbone provides shared features; classifier has a ModuleDict of heads.
You can add a new head during runtime (simulated here).
Usage:
python modular_adaptive.py --data_dir ./data --epochs 12
"""
import os, time, argparse
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, SubsetRandomSampler
import numpy as np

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

class ModularNet(nn.Module):
    def __init__(self, backbone, feat_dim, initial_classes):
        super().__init__()
        self.backbone = backbone
        self.shared_bn = nn.BatchNorm1d(feat_dim)
        # heads: start with a single head
        self.heads = nn.ModuleDict({
            'head_0': nn.Linear(feat_dim, initial_classes)
        })
        self.active_head = 'head_0'
    def forward(self, x):
        feats = self.backbone(x)  # backbone should output features
        feats = self.shared_bn(feats)
        out = self.heads[self.active_head](feats)
        return out
    def add_head(self, name, out_dim):
        # add a new head (random init)
        self.heads[name] = nn.Linear(self.heads[self.active_head].in_features, out_dim)

def create_feature_backbone(pretrained=True):
    res = models.resnet50(pretrained=pretrained)
    feat_dim = res.fc.in_features
    res.fc = nn.Identity()  # now returns feature vector
    return res, feat_dim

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
    backbone, feat_dim = create_feature_backbone(pretrained=args.pretrained)
    model = ModularNet(backbone, feat_dim, initial_classes=num_classes).to(device)

    # We will simulate an incoming new class dataset after some epochs:
    simulate_new_class = args.simulate_new_class

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_acc=0.0; os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        t0=time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        print(f"[Epoch {epoch}] train_acc:{train_acc:.4f} val_acc:{val_acc:.4f} time:{time.time()-t0:.1f}s")
        if epoch==args.head_add_epoch and simulate_new_class:
            # Simulate adding a new head for a new class (demo)
            print(">>> Simulating new class arrival: adding new head 'head_new' for 1 extra class")
            model.add_head('head_new', out_dim=num_classes+1)
            # set new head active for training on new data in a real system
            model.active_head = 'head_new'
            # re-create optimizer to include new parameters
            optimizer = optim.AdamW(model.parameters(), lr=args.lr)
            # NOTE: in production you'd fine-tune on new labeled data. Here we just show how to add head.
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model_state':model.state_dict(), 'classes':classes}, os.path.join(args.output_dir, "best_modular.pt"))
    print("Best val acc:", best_acc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--pretrained", action='store_true')
    p.add_argument("--simulate_new_class", action='store_true', help="demo adding a new head mid-training")
    p.add_argument("--head_add_epoch", type=int, default=6, help="epoch to add head when simulating")
    p.add_argument("--workers", type=int, default=4)
    args=p.parse_args()
    main(args)
