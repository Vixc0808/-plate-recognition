# -*- coding: utf-8 -*-
"""
车牌字符识别模型 — CRNN + CTC 训练脚本
=========================================
模型架构: CNN backbone → BiLSTM → CTC Loss
数据集: CCPD2020 透视矫正后的车牌图片 + 文本标签
"""

import os
# 必须在 import torch 之前设置，解决 Windows 下 torch + opencv 的 OpenMP 冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import json
import sys


# ============================================================
# 字符映射（与 extract_plate_labels.py 保持一致）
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
# 字符索引从 1 开始，0 留给 CTC blank，避免"皖"(index 0) 与 blank 冲突
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # index 0 = CTC blank, 1..N = 字符
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
IDX2CHAR[0] = '<blank>'

# 超参数
IMG_W, IMG_H = 220, 70   # 车牌标准尺寸
BATCH_SIZE = 32
EPOCHS = 20               # 训练轮数
LEARNING_RATE = 0.001


# ============================================================
# 数据集
# ============================================================
def imread_zh(path):
    """OpenCV 中文路径兼容读取（灰度模式）"""
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception:
        return None


class PlateDataset(Dataset):
    def __init__(self, img_dir, labels_json):
        with open(labels_json, "r", encoding="utf-8") as f:
            self.annotations = json.load(f)
        self.img_dir = img_dir

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_path = os.path.join(self.img_dir, ann["image"])
        label = ann["label"]

        # 读取图片，转灰度（使用 imread_zh 兼容中文路径）
        img = imread_zh(img_path)
        if img is None:
            img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)

        # 统一尺寸
        img = cv2.resize(img, (IMG_W, IMG_H))

        # 归一化
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5  # [-1, 1]

        # 转为 (1, H, W) 用于 CNN
        img = torch.FloatTensor(img).unsqueeze(0)

        # 标签编码为数字序列
        target = []
        for ch in label:
            if ch in CHAR2IDX:
                target.append(CHAR2IDX[ch])
        # 防御: 如果标签为空（字符全不识别），放入空白符避免 CTCLoss 崩溃
        if len(target) == 0:
            target = [0]  # CTC blank
        target = torch.LongTensor(target)

        return img, target, len(target)


def collate_fn(batch):
    """不定长序列的 batch 处理"""
    imgs, targets, lengths = zip(*batch)
    imgs = torch.stack(imgs, 0)

    # 拼接所有 target
    targets = torch.cat(targets, 0)

    return imgs, targets, torch.LongTensor(lengths)


# ============================================================
# 模型: 轻量 CRNN
# ============================================================
class PlateCRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # CNN backbone
        self.cnn = nn.Sequential(
            # (1, 70, 220)
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),          # (64, 35, 110)

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),          # (128, 17, 55)

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)), # (256, 8, 55)

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)), # (512, 4, 55)

            nn.Conv2d(512, 512, 2),       # (512, 3, 54)
            nn.BatchNorm2d(512),
            nn.ReLU(True),
        )

        # BiLSTM (CNN 输出 512 通道)
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=False
        )

        # 输出层
        self.fc = nn.Linear(512, num_classes)  # 512 = 256*2 (bidirectional)

    def forward(self, x):
        # x: (B, 1, H, W)
        features = self.cnn(x)  # (B, 512, 3, 54)
        # 对高度维取均值，压缩为 (B, 512, W')
        features = features.mean(dim=2)  # (B, 512, 54)
        features = features.permute(2, 0, 1)  # (54, B, 512) for LSTM

        lstm_out, _ = self.lstm(features)  # (54, B, 512)
        output = self.fc(lstm_out)  # (54, B, num_classes)

        return output  # CTC 需要 (seq_len, batch, num_classes)


# ============================================================
# 训练函数
# ============================================================
def decode_predictions(output, idx2char):
    """CTC greedy decode"""
    _, max_indices = torch.max(output, dim=2)
    max_indices = max_indices.permute(1, 0)  # (B, T)
    results = []
    for indices in max_indices:
        chars = []
        prev = -1
        for idx in indices.tolist():
            if idx != prev and idx != 0:  # skip CTC blank (0) and repeated chars
                if idx in idx2char:       # safe dict lookup (idx 1..N)
                    chars.append(idx2char[idx])
            prev = idx
        results.append("".join(chars))
    return results


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for imgs, targets, lengths in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        # 前向传播
        output = model(imgs)  # (T, B, num_classes)
        input_lengths = torch.full(
            (imgs.size(0),), output.size(0), dtype=torch.long
        )

        # CTC loss
        loss = criterion(output, targets, input_lengths, lengths)
        loss.backward()

        # 梯度裁剪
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

        # 解码 target
        start = 0
        for i, length in enumerate(lengths):
            target_chars = []
            for j in range(start, start + length):
                idx = targets[j].item()
                if idx in IDX2CHAR and idx != 0:  # skip CTC blank
                    target_chars.append(IDX2CHAR[idx])
            target_str = "".join(target_chars)
            start += length

            if preds[i] == target_str:
                total_correct += 1
            total_samples += 1

    return total_correct / total_samples if total_samples > 0 else 0


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    # 数据目录（相对于脚本所在目录）
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(SCRIPT_DIR)  # CCPD2020/
    DATA_DIR = os.path.join(PROJECT_DIR, "plate_recognition")

    train_dir = os.path.join(DATA_DIR, "train")
    val_dir = os.path.join(DATA_DIR, "val")

    train_labels = os.path.join(DATA_DIR, "train", "train_labels.json")
    val_labels = os.path.join(DATA_DIR, "val", "val_labels.json")

    if not os.path.exists(train_labels) or not os.path.exists(val_labels):
        print("[ERROR] 标注文件不存在！请先运行 extract_plate_labels.py")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"字符集大小: {NUM_CLASSES} (含 CTC blank)")

    # 数据集
    train_dataset = PlateDataset(train_dir, train_labels)
    val_dataset = PlateDataset(val_dir, val_labels)
    print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )

    # 模型
    model = PlateCRNN(NUM_CLASSES).to(device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数和优化器
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 训练循环
    print(f"\n开始训练 ({EPOCHS} epochs)...")
    print("-" * 60)

    best_acc = -1
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch}/{EPOCHS} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            save_path = "plate_ocr_best.pth"
            torch.save(model.state_dict(), save_path)
            print(f"  >> 保存最佳模型: {save_path} (acc={best_acc:.4f})")

    print("-" * 60)
    print(f"训练完成！最佳验证准确率: {best_acc:.4f}")
    print(f"模型文件: plate_ocr_best.pth")
