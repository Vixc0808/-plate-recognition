# -*- coding: utf-8 -*-
"""
车牌字符识别 — CRNN + CTC 训练 v2
===================================
数据源: CCPD蓝牌 + CCPD绿牌 + CLPD多省份
自动从 train_labels.json 加载并拆分 train/val

用法:
  python ocr_train_v2.py --data_dir D:/ocr_combined
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import json
import random
import argparse
from collections import Counter

# ============================================================
# 字符映射
# ============================================================
provinces = [
    "皖","沪","津","渝","冀","晋","蒙","辽","吉","黑",
    "苏","浙","京","闽","赣","鲁","豫","鄂","湘","粤",
    "桂","琼","川","贵","云","藏","陕","甘","青","宁",
    "新","警","学","O"
]
alphabets = [
    'A','B','C','D','E','F','G','H','J','K',
    'L','M','N','P','Q','R','S','T','U','V',
    'W','X','Y','Z','O'
]
CHARS = provinces + alphabets + list("0123456789")
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
IDX2CHAR[0] = '<blank>'

IMG_W, IMG_H = 220, 70
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001


def imread_zh(path):
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


class PlateDataset(Dataset):
    def __init__(self, img_dir, annotations):
        self.img_dir = img_dir
        self.annotations = annotations

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_path = os.path.join(self.img_dir, ann["image"])
        label = ann["label"]

        img = imread_zh(img_path)
        if img is None:
            img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)

        img = cv2.resize(img, (IMG_W, IMG_H))
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = torch.FloatTensor(img).unsqueeze(0)

        target = [CHAR2IDX[ch] for ch in label if ch in CHAR2IDX]
        if len(target) == 0:
            target = [0]
        target = torch.LongTensor(target)

        return img, target, len(target)


def collate_fn(batch):
    imgs, targets, lengths = zip(*batch)
    imgs = torch.stack(imgs, 0)
    targets = torch.cat(targets, 0)
    return imgs, targets, torch.LongTensor(lengths)


class PlateCRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(512, 512, 2),
            nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.lstm = nn.LSTM(512, 256, num_layers=2,
                            bidirectional=True, batch_first=False)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.cnn(x)
        features = features.mean(dim=2)
        features = features.permute(2, 0, 1)
        lstm_out, _ = self.lstm(features)
        return self.fc(lstm_out)


def decode_predictions(output, idx2char):
    _, max_indices = torch.max(output, dim=2)
    max_indices = max_indices.permute(1, 0)
    results = []
    for indices in max_indices:
        chars = []
        prev = -1
        for idx in indices.tolist():
            if idx != prev and idx != 0:
                if idx in idx2char:
                    chars.append(idx2char[idx])
            prev = idx
        results.append("".join(chars))
    return results


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for imgs, targets, lengths in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        optimizer.zero_grad()
        output = model(imgs)
        input_lengths = torch.full((imgs.size(0),), output.size(0), dtype=torch.long)
        loss = criterion(output, targets, input_lengths, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_correct = 0
    total_samples = 0
    for imgs, targets, lengths in loader:
        imgs = imgs.to(device)
        output = model(imgs)
        preds = decode_predictions(output, IDX2CHAR)

        start = 0
        for i, length in enumerate(lengths):
            target_chars = []
            for j in range(start, start + length):
                idx = targets[j].item()
                if idx in IDX2CHAR and idx != 0:
                    target_chars.append(IDX2CHAR[idx])
            target_str = "".join(target_chars)
            start += length

            if preds[i] == target_str:
                total_correct += 1
            total_samples += 1

    return total_correct / total_samples if total_samples > 0 else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="D:/ocr_combined")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--output", default="plate_ocr_v2_best.pth")
    args = parser.parse_args()

    labels_path = os.path.join(args.data_dir, "train_labels.json")
    if not os.path.exists(labels_path):
        print(f"[ERROR] 标注文件不存在: {labels_path}")
        return

    with open(labels_path, "r", encoding="utf-8") as f:
        all_annotations = json.load(f)

    random.seed(42)
    random.shuffle(all_annotations)
    n_val = int(len(all_annotations) * args.val_split)
    val_annotations = all_annotations[:n_val]
    train_annotations = all_annotations[n_val:]

    train_prov = Counter(a["label"][0] for a in train_annotations)
    val_prov = Counter(a["label"][0] for a in val_annotations)

    print(f"数据集: {len(all_annotations)} 张")
    print(f"  训练: {len(train_annotations)} | 验证: {len(val_annotations)}")
    print(f"  训练省份: {len(train_prov)} | 验证省份: {len(val_prov)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    train_dataset = PlateDataset(args.data_dir, train_annotations)
    val_dataset = PlateDataset(args.data_dir, val_annotations)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = PlateCRNN(NUM_CLASSES).to(device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\n开始训练 ({args.epochs} epochs, batch={args.batch_size})...")
    print("-" * 60)

    best_acc = -1
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.output)
            print(f"  >> 保存最佳模型: {args.output} (acc={best_acc:.4f})", flush=True)

    print("-" * 60)
    print(f"训练完成！最佳验证准确率: {best_acc:.4f}")
    print(f"模型文件: {args.output}")


if __name__ == "__main__":
    main()
