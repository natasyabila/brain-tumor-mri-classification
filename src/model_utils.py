"""Model Custom CNN dan fungsi training/evaluasi (PyTorch) untuk Brain Tumor MRI."""
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def _block(c_in, c_out):
    # ReLU inplace=False agar aman untuk hook Grad-CAM nanti
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """5 blok Conv-BN-ReLU-MaxPool -> GlobalAvgPool -> FC -> Dropout -> FC (4 kelas).

    Input 3x224x224. Layer target Grad-CAM: model.features[-1][2] (ReLU blok terakhir).
    """

    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()
        chans = [3, 16, 32, 64, 128, 256]
        self.features = nn.Sequential(*[_block(chans[i], chans[i + 1]) for i in range(5)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EarlyStopping:
    """Berhenti jika val_loss tidak membaik selama `patience` epoch."""

    def __init__(self, patience=4, min_delta=1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter, self.should_stop = float("inf"), 0, False

    def step(self, val_loss):
        if val_loss < self.best - self.min_delta:
            self.best, self.counter = val_loss, 0
            return True
        self.counter += 1
        self.should_stop = self.counter >= self.patience
        return False


def run_epoch(model, loader, criterion, device, optimizer=None, log_every=0, tag="", bn_eval=False):
    """Satu epoch. Jika optimizer ada -> training, jika tidak -> evaluasi."""
    train = optimizer is not None
    model.train(train)
    if train and bn_eval:
        keep_bn_eval(model)
    tot_loss, correct, n = 0.0, 0, 0
    preds, trues = [], []
    t0 = time.time()
    with (torch.enable_grad() if train else torch.no_grad()):
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            if train:
                loss.backward()
                optimizer.step()
            bs = y.size(0)
            tot_loss += loss.item() * bs
            p = out.argmax(1)
            correct += (p == y).sum().item()
            n += bs
            preds.extend(p.cpu().tolist())
            trues.extend(y.cpu().tolist())
            if log_every and (i + 1) % log_every == 0:
                print(f"  {tag} batch {i + 1}/{len(loader)} | loss {tot_loss / n:.4f} "
                      f"| acc {correct / n:.4f} | {time.time() - t0:.0f} dtk")
    return tot_loss / n, correct / n, f1_score(trues, preds, average="macro")


def fit(model, train_loader, val_loader, criterion, optimizer, device, ckpt_path,
        max_epochs=15, patience=4, scheduler=None, history_csv=None, log_every=250,
        arch="custom_cnn", bn_eval=False, init_best=None):
    """Training + Early Stopping. Hanya checkpoint TERBAIK (val_loss) yang disimpan."""
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    es, rows = EarlyStopping(patience), []
    if init_best is not None:       # checkpoint hanya ditimpa jika val_loss lebih baik dari nilai ini
        es.best = init_best
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer, log_every, "train", bn_eval)
        va = run_epoch(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(va[0])
        improved = es.step(va[0])
        if improved:
            torch.save({"model_state": model.state_dict(), "arch": arch, "classes": CLASSES,
                        "epoch": epoch, "val_loss": float(va[0]), "val_acc": float(va[1]),
                        "val_f1_macro": float(va[2])}, ckpt_path)
        rows.append({"epoch": epoch, "train_loss": tr[0], "train_acc": tr[1], "train_f1": tr[2],
                     "val_loss": va[0], "val_acc": va[1], "val_f1": va[2],
                     "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0,
                     "best": improved})
        print(f"Epoch {epoch:02d}/{max_epochs} | train loss {tr[0]:.4f} acc {tr[1]:.4f} | "
              f"val loss {va[0]:.4f} acc {va[1]:.4f} f1 {va[2]:.4f} | "
              f"{(time.time() - t0) / 60:.1f} menit {'<- terbaik, disimpan' if improved else ''}")
        if history_csv:
            pd.DataFrame(rows).to_csv(history_csv, index=False)
        if es.should_stop:
            print(f"Early stopping: val_loss tidak membaik {patience} epoch berturut-turut.")
            break
    return pd.DataFrame(rows)


def load_checkpoint(path, model, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    return ckpt


# ---------------------------------------------------------------- MobileNetV2
def keep_bn_eval(model):
    """Menjaga semua BatchNorm di mode eval (statistik ImageNet tetap, stabil untuk batch kecil)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def build_mobilenetv2(num_classes=4, pretrained=True, dropout=0.3):
    """MobileNetV2 torchvision (bobot ImageNet) dengan classifier baru 4 kelas.

    Layer target Grad-CAM: model.features[-1].
    """
    from torchvision import models
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v2(weights=weights)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, num_classes))
    return m


def set_trainable(model, unfreeze_from=None):
    """Fase 1: unfreeze_from=None -> hanya classifier dilatih.
    Fase 2: unfreeze_from=k -> blok features[k:] ikut di-fine-tune."""
    for p in model.features.parameters():
        p.requires_grad = False
    if unfreeze_from is not None:
        for blk in model.features[unfreeze_from:]:
            for p in blk.parameters():
                p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True
