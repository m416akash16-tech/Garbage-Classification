import torch
from torchvision import datasets, transforms
from PIL import Image
import os
import argparse

# -------------------------
# 1. Define function to load model
# -------------------------
def load_model(model_name, checkpoint_path, num_classes):
    if model_name == "baseline":
        from baseline_cnn import BaselineCNN
        model = BaselineCNN(num_classes)
    elif model_name == "mobilenet":
        from torchvision import models
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
    elif model_name == "vit":
        import timm
        model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)
    elif model_name == "effnet":
        import timm
        model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=num_classes)
    elif model_name == "modular":
        from modular_adaptive import create_feature_backbone, ModularNet
        backbone, feat_dim = create_feature_backbone(pretrained=False)
        model = ModularNet(backbone, feat_dim, initial_classes=num_classes)
    else:
        raise ValueError("Unknown model name")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model

# -------------------------
# 2. Test on a single image
# -------------------------
def predict_image(model, image_path, class_names):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()
    return class_names[pred_idx], confidence

# -------------------------
# 3. Main script
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--test_image", required=True)
    args = parser.parse_args()

    # get classes
    class_names = sorted(os.listdir(os.path.join(args.data_dir, "train")))

    model = load_model(args.model_name, args.checkpoint, len(class_names))

    label, conf = predict_image(model, args.test_image, class_names)
    print(f"Predicted class: {label}  (confidence: {conf*100:.2f}%)")
