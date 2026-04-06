
import os, time, argparse
import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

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

def train_epoch(...):
    # same pattern as baseline but copy/paste minimal to keep script compact
    pass

# To avoid duplicating too much, implement succinctly:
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
    model = models.mobilenet_v2(pretrained=args.pretrained)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model = model.to(device)

    # optionally freeze backbone for a few epochs:
    if args.freeze_backbone:
        for name, p in model.features.named_parameters():
            p.requires_grad = False
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)

    best_acc=0.0; os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        t0=time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        print(f"[Epoch {epoch}] train_acc:{train_acc:.4f} val_acc:{val_acc:.4f} time:{time.time()-t0:.1f}s")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'model_state':model.state_dict(), 'classes':classes}, os.path.join(args.output_dir, "best_mobilenetv2.pt"))
    print("Best val acc:", best_acc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--pretrained", action='store_true')
    p.add_argument("--freeze_backbone", action='store_true', help="freeze mobilenet features initially")
    p.add_argument("--workers", type=int, default=4)
    args=p.parse_args()
    main(args)
