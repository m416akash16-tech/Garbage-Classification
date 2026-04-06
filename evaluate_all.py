
import os
import argparse
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import timm
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------
# Helper: build model same as training
# --------------------------
def build_model_for_name(model_name, num_classes, img_size=224, backbone='efficientnetv2_s', device='cpu'):
    model_name = model_name.lower()
    if model_name == 'baseline':
        from baseline_cnn import BaselineCNN
        model = BaselineCNN(num_classes=num_classes)
    elif model_name in ('mobilenet','mobilenet_v2','mobilenet_v2_finetune','mobilenetv2'):
        try:
            m = models.mobilenet_v2(weights=None)
        except:
            m = models.mobilenet_v2(pretrained=False)
        m.classifier[1] = torch.nn.Linear(m.last_channel, num_classes)
        model = m
    elif model_name == 'vit':
        # try to create with img_size param
        try:
            model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes, img_size=img_size)
        except Exception:
            model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)
    elif model_name in ('efficientnetv2_attention','effnet','efficientnetv2'):
        # build wrapper like training
        try:
            backbone_model = timm.create_model(backbone, pretrained=False, num_classes=0)
        except Exception:
            backbone_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
        in_ch = getattr(backbone_model, 'num_features', None)
        if in_ch is None:
            in_ch = backbone_model.num_features if hasattr(backbone_model,'num_features') else backbone_model.feature_info.channels()[-1]
        class EffWrapper(torch.nn.Module):
            def __init__(self, backbone_mod, in_ch, ncls):
                super().__init__()
                self.backbone = backbone_mod
                # simple attention copied from training
                self.att = torch.nn.Sequential(
                    torch.nn.AdaptiveAvgPool2d(1),
                    torch.nn.Flatten(),
                    torch.nn.Linear(in_ch, max(4, in_ch//16)),
                    torch.nn.ReLU(),
                    torch.nn.Linear(max(4, in_ch//16), in_ch),
                    torch.nn.Sigmoid()
                )
                self.spatial_conv = torch.nn.Sequential(torch.nn.Conv2d(2,1,7,padding=3), torch.nn.Sigmoid())
                self.pool = torch.nn.AdaptiveAvgPool2d(1)
                self.fc = torch.nn.Linear(in_ch, ncls)
            def forward(self,x):
                feats = self.backbone.forward_features(x)
                b,c,h,w = feats.shape
                ch = self.att(feats).view(b,c,1,1)
                feats = feats * ch
                avg = feats.mean(dim=1,keepdim=True)
                mx = feats.max(dim=1,keepdim=True)[0]
                sp = torch.cat([avg,mx],dim=1)
                sp = self.spatial_conv(sp)
                feats = feats * sp
                pooled = self.pool(feats).flatten(1)
                return self.fc(pooled)
        model = EffWrapper(backbone_model, in_ch, num_classes)
    elif model_name == 'modular':
        # ResNet50-based modular head
        res = models.resnet50(pretrained=False)
        feat_dim = res.fc.in_features
        res.fc = torch.nn.Identity()
        class ModularNet(torch.nn.Module):
            def __init__(self, backbone, feat_dim, num_classes):
                super().__init__()
                self.backbone = backbone
                self.shared_bn = torch.nn.BatchNorm1d(feat_dim)
                self.heads = torch.nn.ModuleDict({'head_0': torch.nn.Linear(feat_dim, num_classes)})
                self.active = 'head_0'
            def forward(self,x):
                feats = self.backbone(x)
                feats = self.shared_bn(feats)
                return self.heads[self.active](feats)
        model = ModularNet(res, feat_dim, num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return model.to(device)

# --------------------------
# Evaluate single checkpoint
# --------------------------
def evaluate_checkpoint(checkpoint_path, model_name, data_dir, img_size=224, batch_size=64, device='cpu', backbone='efficientnetv2_s', workers=4, out_dir=None):
    device = torch.device(device)
    # data loader
    tfm = transforms.Compose([
        transforms.Resize(int(img_size*1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_ds = datasets.ImageFolder(os.path.join(data_dir,'val'), transform=tfm)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    classes = val_ds.classes
    num_classes = len(classes)

    # build model and load checkpoint
    model = build_model_for_name(model_name, num_classes, img_size=img_size, backbone=backbone, device=device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    # checkpoint format used earlier: {'model_state': ..., 'classes':..., 'epoch':...}
    if 'model_state' in ckpt:
        model.load_state_dict(ckpt['model_state'])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    ys = []
    preds = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            p = out.argmax(dim=1).cpu().numpy()
            preds.extend(p.tolist())
            ys.extend(labels.numpy().tolist())

    ys = np.array(ys); preds = np.array(preds)
    acc = (ys==preds).mean()
    # per-class metrics
    report = classification_report(ys, preds, target_names=classes, output_dict=True, zero_division=0)
    # confusion matrix
    cm = confusion_matrix(ys, preds)
    # save numeric outputs
    results = {
        'model': model_name,
        'checkpoint': checkpoint_path,
        'n_samples': int(len(ys)),
        'accuracy': float(acc),
        'macro_f1': float(f1_score(ys, preds, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(ys, preds, average='weighted', zero_division=0))
    }
    # create out_dir for model if needed
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    # save class-level report to CSV
    perclass_df = pd.DataFrame(report).transpose()
    if out_dir:
        perclass_df.to_csv(os.path.join(out_dir, f"eval_{model_name}_perclass.csv"))
    # save confusion matrix image
    if out_dir:
        plt.figure(figsize=(10,8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
        plt.xlabel('Predicted'); plt.ylabel('True'); plt.title(f'Confusion matrix: {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"confusion_{model_name}.png"))
        plt.close()
    # also save a simple csv of predictions
    if out_dir:
        df_pred = pd.DataFrame({'y': ys, 'pred': preds})
        df_pred['y_name'] = df_pred['y'].map(lambda x: classes[x])
        df_pred['pred_name'] = df_pred['pred'].map(lambda x: classes[x])
        df_pred.to_csv(os.path.join(out_dir, f"eval_{model_name}_preds.csv"), index=False)
    return results, perclass_df, cm

# --------------------------
# Collect training logs (optional)
# --------------------------
def read_log_csv(model_dir):
    # expects <model_dir>/<model>_log.csv
    # find first csv containing 'log' in name
    for fn in os.listdir(model_dir):
        if fn.endswith('.csv') and 'log' in fn:
            return pd.read_csv(os.path.join(model_dir,fn))
    return None

# --------------------------
# CLI
# --------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt_root", required=True, help="root folder containing per-model checkpoint folders")
    p.add_argument("--out_root", required=True, help="where to write evaluation CSVs & images (often same as ckpt_root)")
    p.add_argument("--models", default="", help="comma-separated model folder names to evaluate. If empty, will scan ckpt_root for subfolders.")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backbone", default="efficientnetv2_s")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    # determine model folders
    if args.models.strip():
        model_folders = [m.strip() for m in args.models.replace(',', ' ').split()]
    else:
        model_folders = sorted([d for d in os.listdir(args.ckpt_root) if os.path.isdir(os.path.join(args.ckpt_root,d))])
    summary_rows = []
    for mf in model_folders:
        model_folder = os.path.join(args.ckpt_root, mf)
        # find best checkpoint file in that folder (best_*.pt) or any .pt
        ckpts = [f for f in os.listdir(model_folder) if f.endswith('.pt')]
        if not ckpts:
            print("No .pt files in", model_folder, " — skipping")
            continue
        # prefer file starting with best_
        ckpt_file = None
        for c in ckpts:
            if c.startswith('best_'):
                ckpt_file = c; break
        if ckpt_file is None:
            ckpt_file = ckpts[0]
        ckpt_path = os.path.join(model_folder, ckpt_file)
        print("Evaluating model folder:", mf, "checkpoint:", ckpt_path)
        out_dir = os.path.join(args.out_root, mf)
        res, perclass_df, cm = evaluate_checkpoint(ckpt_path, mf, args.data_dir, img_size=args.img_size,
                                                  batch_size=args.batch_size, device=args.device, backbone=args.backbone, workers=args.workers, out_dir=out_dir)
        summary_rows.append(res)
        # try to attach training log last values
        log_df = read_log_csv(model_folder)
        if log_df is not None:
            last = log_df.iloc[-1].to_dict()
            res.update({'last_train_loss': last.get('train_loss', None),
                        'last_val_loss': last.get('val_loss', None),
                        'last_train_acc': last.get('train_acc', None),
                        'last_val_acc': last.get('val_acc', None)})
    # write summary
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(args.out_root, 'summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print("Saved summary to", summary_csv)
    print(summary_df)
    # Optionally plot a bar chart of accuracy
    try:
        plt.figure(figsize=(8,4)); sns.barplot(x='model', y='accuracy', data=summary_df); plt.title('Validation Accuracy by model'); plt.tight_layout()
        plt.savefig(os.path.join(args.out_root,'accuracy_comparison.png')); plt.close()
        print("Saved accuracy_comparison.png")
    except Exception as e:
        print("Could not save plot:", e)

if __name__ == "__main__":
    main()
