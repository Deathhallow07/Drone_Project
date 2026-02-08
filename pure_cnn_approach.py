import argparse
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as T

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def yolo_to_xyxy(cx, cy, w, h):
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return x1, y1, x2, y2


def xyxy_to_yolo(x1, y1, x2, y2):
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1)
    h = (y2 - y1)
    return cx, cy, w, h


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def clip_xyxy(x1, y1, x2, y2):
    x1 = clamp01(x1)
    y1 = clamp01(y1)
    x2 = clamp01(x2)
    y2 = clamp01(y2)
    if x2 <= x1:
        x2 = min(1.0, x1 + 1e-3)
    if y2 <= y1:
        y2 = min(1.0, y1 + 1e-3)
    return x1, y1, x2, y2


def iou_xyxy(a, b, eps=1e-6):
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    ix1 = torch.maximum(ax1, bx1)
    iy1 = torch.maximum(ay1, by1)
    ix2 = torch.minimum(ax2, bx2)
    iy2 = torch.minimum(ay2, by2)

    iw = torch.clamp(ix2 - ix1, min=0.0)
    ih = torch.clamp(iy2 - iy1, min=0.0)
    inter = iw * ih

    area_a = torch.clamp(ax2 - ax1, min=0.0) * torch.clamp(ay2 - ay1, min=0.0)
    area_b = torch.clamp(bx2 - bx1, min=0.0) * torch.clamp(by2 - by1, min=0.0)

    union = area_a + area_b - inter + eps
    return inter / union


class HandBboxYoloDataset(Dataset):
    def __init__(self, root_dir, img_size=224, train=True):
        self.root = Path(root_dir)
        self.img_dir = self.root / "images"
        self.lab_dir = self.root / "labels"
        self.img_size = img_size
        self.train = train

        if not self.img_dir.exists():
            raise RuntimeError(f"Missing: {self.img_dir}")
        if not self.lab_dir.exists():
            raise RuntimeError(f"Missing: {self.lab_dir}")

        self.images = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        if not self.images:
            raise RuntimeError(f"No images in {self.img_dir}")

        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.images)

    def _read_label(self, img_path: Path):
        lab_path = self.lab_dir / (img_path.stem + ".txt")
        if not lab_path.exists():
            raise RuntimeError(f"Missing label: {lab_path}")

        lines = [ln.strip() for ln in lab_path.read_text().splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError(f"Empty label file: {lab_path}")

        parts = lines[0].split()
        if len(parts) < 5:
            raise RuntimeError(f"Bad label line in {lab_path}: {lines[0]}")

        cx, cy, w, h = map(float, parts[1:5])
        x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h)
        return clip_xyxy(x1, y1, x2, y2)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert("RGB")
        x1, y1, x2, y2 = self._read_label(img_path)

        if self.train:
            if random.random() < 0.5:
                img = TF.hflip(img)
                x1, x2 = (1.0 - x2), (1.0 - x1)

            if random.random() < 0.6:
                img = T.ColorJitter(0.2, 0.2, 0.2, 0.05)(img)

        img = TF.resize(img, (self.img_size, self.img_size), interpolation=TF.InterpolationMode.BILINEAR)
        img = TF.to_tensor(img)
        img = self.normalize(img)

        box = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
        return img, box


class AlexNetBbox(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),

            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((6, 6))

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Linear(512, 4)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        b = torch.sigmoid(self.head(x))

        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        x1 = torch.clamp(x1, 0, 1)
        y1 = torch.clamp(y1, 0, 1)
        x2 = torch.clamp(torch.maximum(x2, x1 + 1e-3), 0, 1)
        y2 = torch.clamp(torch.maximum(y2, y1 + 1e-3), 0, 1)
        return torch.stack([x1, y1, x2, y2], dim=1)


def train_one_epoch(model, loader, opt, device):
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x)
        loss = F.smooth_l1_loss(pred, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_iou += iou_xyxy(pred.detach(), y).mean().item() * bs
        n += bs

    return total_loss / n, total_iou / n


@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x)
        loss = F.smooth_l1_loss(pred, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_iou += iou_xyxy(pred, y).mean().item() * bs
        n += bs

    return total_loss / n, total_iou / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_root", type=str, default="bbox_dataset/train")
    ap.add_argument("--val_root", type=str, default="bbox_dataset/val")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default="alexnet_bbox_best.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = HandBboxYoloDataset(args.train_root, img_size=args.img_size, train=True)
    val_ds = HandBboxYoloDataset(args.val_root, img_size=args.img_size, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = AlexNetBbox().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)

    best_iou = -1.0
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_iou = train_one_epoch(model, train_loader, opt, device)
        va_loss, va_iou = eval_one_epoch(model, val_loader, device)

        if va_iou > best_iou:
            best_iou = va_iou
            torch.save({"model": model.state_dict(), "img_size": args.img_size}, args.out)

        print(
            f"epoch {ep:02d} | "
            f"train loss {tr_loss:.4f} iou {tr_iou:.3f} | "
            f"val loss {va_loss:.4f} iou {va_iou:.3f} | "
            f"best {best_iou:.3f}"
        )

    print("saved:", args.out)


if __name__ == "__main__":
    main()
