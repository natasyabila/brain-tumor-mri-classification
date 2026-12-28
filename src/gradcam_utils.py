"""Grad-CAM untuk Custom CNN dan MobileNetV2 (hanya PyTorch, tanpa library tambahan)."""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
from PIL import Image

from src.preprocessing import IMG_SIZE, get_eval_transform


def get_target_layer(model, arch):
    """Layer konvolusi terakhir (peta fitur 7x7) sebagai target Grad-CAM."""
    if arch == "custom_cnn":
        return model.features[-1][2]      # ReLU blok ke-5 (256 x 7 x 7)
    if arch == "mobilenetv2":
        return model.features[-1]         # Conv 1x1 + BN + ReLU6 terakhir (1280 x 7 x 7)
    raise ValueError(f"arch tidak dikenal: {arch}")


class GradCAM:
    """Grad-CAM: bobot kanal = rata-rata gradien, peta = ReLU(sum(bobot * aktivasi))."""

    def __init__(self, model, target_layer):
        self.model = model
        self.acts, self.grads = None, None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.acts = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad.detach()

    def remove(self):
        self._handle.remove()

    def __call__(self, x, class_idx=None):
        """x: tensor (1, 3, 224, 224). Mengembalikan (cam 224x224 [0-1], probabilitas, kelas target)."""
        assert x.shape[0] == 1, "Grad-CAM memproses satu gambar per panggilan"
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), probs, class_idx


def load_image(path, device, transform=None):
    """Mengembalikan tensor (1,3,224,224) ternormalisasi dan gambar RGB 224x224 (uint8) untuk tampilan."""
    transform = transform or get_eval_transform()
    with Image.open(path) as im:
        im = im.convert("RGB")
        rgb = np.asarray(im.resize((IMG_SIZE, IMG_SIZE)))
        x = transform(im).unsqueeze(0).to(device)
    return x, rgb


def overlay_cam(rgb, cam, alpha=0.4):
    """Menempelkan heatmap (colormap jet) di atas gambar RGB."""
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * (rgb / 255.0) + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def explain(model, arch, path, device, class_idx=None, alpha=0.4):
    """Satu panggilan: muat gambar, hitung Grad-CAM, lepas hook, kembalikan hasil."""
    x, rgb = load_image(path, device)
    cam_engine = GradCAM(model, get_target_layer(model, arch))
    try:
        cam, probs, target = cam_engine(x, class_idx)
    finally:
        cam_engine.remove()
    return {"rgb": rgb, "cam": cam, "overlay": overlay_cam(rgb, cam, alpha),
            "probs": probs, "pred": int(probs.argmax()), "target": target}
