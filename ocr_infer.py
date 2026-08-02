# -*- coding: utf-8 -*-
"""
车牌字符识别 — OCR 推理脚本
================================
加载训练好的 CRNN+CTC 模型，对矫正后的车牌图片进行字符识别。

用法：
  python ocr_infer.py  plate.jpg                  # 单张图片
  python ocr_infer.py  plate_dir/                 # 批量处理目录
  python ocr_infer.py  plate.jpg  --save          # 保存标注结果图
  python ocr_infer.py  plate.jpg  --model my.pth  # 指定模型路径
"""
import os
import sys

# 必须在 import torch 之前设置，解决 Windows 下 torch + opencv 的 OpenMP 冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import cv2
import numpy as np

# ============================================================
# 尝试从 ocr_train 导入模型定义（保证与训练时一致）
# ============================================================
try:
    from ocr_train import (
        PlateCRNN, CHAR2IDX, IDX2CHAR, NUM_CLASSES,
        IMG_W, IMG_H, decode_predictions
    )
    _IMPORT_OK = True
    print("[INFO] 从 ocr_train 导入模型定义成功")
except ImportError:
    _IMPORT_OK = False
    print("[WARNING] 无法从 ocr_train 导入，使用内置后备定义")
    print("          建议确保 ocr_train.py 在同一目录下以获得最佳一致性")

# ============================================================
# Fallback 定义（仅在 ocr_train.py 不可用时使用）
# ============================================================
if not _IMPORT_OK:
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
    NUM_CLASSES = len(CHARS) + 1  # index 0 = CTC blank
    IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
    IDX2CHAR[0] = '<blank>'
    IMG_W, IMG_H = 220, 70

    def decode_predictions(output, idx2char):
        """CTC greedy decode"""
        _, max_indices = torch.max(output, dim=2)
        max_indices = max_indices.permute(1, 0)  # (B, T)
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

    import torch.nn as nn

    class PlateCRNN(nn.Module):
        """CRNN 模型（与 ocr_train.py 架构完全一致）"""
        def __init__(self, num_classes):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(True),
                nn.MaxPool2d(2, 2),

                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(True),
                nn.MaxPool2d(2, 2),

                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(True),
                nn.Conv2d(256, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(True),
                nn.MaxPool2d((2, 1), (2, 1)),

                nn.Conv2d(256, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(True),
                nn.Conv2d(512, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(True),
                nn.MaxPool2d((2, 1), (2, 1)),

                nn.Conv2d(512, 512, 2),
                nn.BatchNorm2d(512),
                nn.ReLU(True),
            )
            self.lstm = nn.LSTM(
                input_size=512, hidden_size=256, num_layers=2,
                bidirectional=True, batch_first=False
            )
            self.fc = nn.Linear(512, num_classes)

        def forward(self, x):
            features = self.cnn(x)
            features = features.mean(dim=2)
            features = features.permute(2, 0, 1)
            lstm_out, _ = self.lstm(features)
            return self.fc(lstm_out)


# ============================================================
# 工具函数
# ============================================================
def imread_zh(path):
    """OpenCV 中文路径兼容读取"""
    try:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ============================================================
# 模型加载
# ============================================================
def load_model(model_path, device):
    """
    加载训练好的 CRNN 车牌识别模型。

    参数：
        model_path : .pth 文件路径
        device     : torch 设备
    返回：
        model : 已加载权重并设为 eval 模式的 PlateCRNN
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] OCR 模型文件不存在: {model_path}")
        print("请先完成以下步骤：")
        print("  1. python extract_plate_labels.py   # 提取矫正车牌图片和标签")
        print("  2. python ocr_train.py              # 训练 CRNN 模型")
        print("训练完成后会在当前目录生成 plate_ocr_best.pth")
        sys.exit(1)

    print(f"[加载OCR模型] {model_path}")
    model = PlateCRNN(NUM_CLASSES).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  字符集大小: {NUM_CLASSES} (含 CTC blank)")
    return model


# ============================================================
# 预处理
# ============================================================
def preprocess_plate(img):
    """
    将车牌图片预处理为模型输入格式。
    与 ocr_train.py 中 PlateDataset.__getitem__ 的预处理完全一致。

    处理流程:
      1. 若为3通道 → 转灰度
      2. resize 到 (IMG_W, IMG_H) = (220, 70)
      3. 归一化: /255 → [0,1]; (x-0.5)/0.5 → [-1,1]
      4. 转为 (1, 1, H, W) tensor

    参数：
        img : OpenCV 图片 (H,W) 灰度 或 (H,W,3) BGR
    返回：
        tensor : (1, 1, 70, 220) FloatTensor，值域 [-1, 1]
    """
    # 转灰度
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # resize 到标准尺寸
    img = cv2.resize(img, (IMG_W, IMG_H))

    # 归一化（与训练时完全一致）
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5

    # 转为 tensor: (H, W) → (1, 1, H, W)
    img = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)
    return img


# ============================================================
# 推理
# ============================================================
@torch.no_grad()
def infer_single(model, img_path, device):
    """
    对单张车牌图片进行 OCR 识别。

    参数：
        model    : 加载好的 PlateCRNN
        img_path : 图片路径
        device   : torch 设备
    返回：
        plate_text : 识别出的车牌号字符串，失败返回 "[读取失败]"
    """
    img = imread_zh(img_path)
    if img is None:
        print(f"[WARNING] 无法读取图片: {img_path}")
        return "[读取失败]"

    # 预处理
    tensor = preprocess_plate(img).to(device)

    # 推理
    output = model(tensor)  # (T, 1, num_classes)

    # 解码
    texts = decode_predictions(output, IDX2CHAR)
    plate_text = texts[0] if texts else ""

    return plate_text if plate_text else "[识别失败]"


def process_directory(model, dir_path, device):
    """
    批量处理目录下的所有图片（支持 .jpg / .png / .bmp）。

    参数：
        model    : 加载好的 PlateCRNN
        dir_path : 图片目录路径
        device   : torch 设备
    返回：
        results : [(filename, plate_text), ...] 列表
    """
    if not os.path.isdir(dir_path):
        print(f"[ERROR] 目录不存在: {dir_path}")
        return []

    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    files = sorted([
        f for f in os.listdir(dir_path)
        if os.path.splitext(f)[1].lower() in exts
    ])

    if not files:
        print(f"[WARNING] 目录中未找到图片文件: {dir_path}")
        return []

    results = []
    total = len(files)
    print(f"\n共 {total} 张图片待识别\n")

    for i, filename in enumerate(files):
        img_path = os.path.join(dir_path, filename)
        text = infer_single(model, img_path, device)

        # 简洁显示
        status = "✓" if text and text != "[识别失败]" and text != "[读取失败]" else "✗"
        print(f"  [{i+1:3d}/{total}] {status} {filename:40s} → {text}")

        results.append((filename, text))

    return results


# ============================================================
# 结果保存
# ============================================================
def save_annotated_image(img, plate_text, out_path):
    """
    将识别出的车牌号叠加到图片上并保存。

    参数：
        img        : 原始图片 (numpy array)
        plate_text : 识别出的车牌号
        out_path   : 输出文件路径
    """
    h, w = img.shape[:2]
    annotated = img.copy()

    # 如果原图是灰度图，转 BGR 以便画彩色文字
    if len(annotated.shape) == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    # 底部半透明条
    bar_h = 36
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)

    # 文字
    font_scale = min(w / 220.0, 1.0)
    thickness = 2 if w > 200 else 1
    text_size = cv2.getTextSize(plate_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
    text_x = (w - text_size[0]) // 2
    text_y = h - 8
    cv2.putText(annotated, plate_text, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)

    cv2.imencode('.jpg', annotated)[1].tofile(out_path)


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "plate_ocr_best.pth")

    # ---- 解析命令行参数 ----
    args = sys.argv[1:]
    if not args or "-h" in args or "--help" in args:
        print("=" * 55)
        print("  车牌字符识别 — OCR 推理")
        print("=" * 55)
        print()
        print("用法:")
        print("  python ocr_infer.py  <图片路径或目录>  [选项]")
        print()
        print("选项:")
        print("  --model PATH   指定模型路径（默认: plate_ocr_best.pth）")
        print("  --save         保存带标注的结果图")
        print("  -h, --help     显示帮助信息")
        print()
        print("示例:")
        print("  python ocr_infer.py  plate.jpg")
        print("  python ocr_infer.py  plate_dir/")
        print("  python ocr_infer.py  plate.jpg  --save")
        print("  python ocr_infer.py  plate.jpg  --model my_model.pth")
        sys.exit(0)

    input_path = args[0]
    save_flag = "--save" in args
    show_flag = "--show" in args

    # 模型路径
    model_path = DEFAULT_MODEL
    for i, a in enumerate(args):
        if a == "--model" and i + 1 < len(args):
            model_path = args[i + 1]
            break

    # ---- 设备选择 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 加载模型 ----
    model = load_model(model_path, device)

    # ---- 推理 ----
    if os.path.isfile(input_path):
        # ===== 单图模式 =====
        print(f"\n{'='*55}")
        print(f"  单图识别")
        print(f"{'='*55}")
        print(f"  图片: {input_path}")

        img = imread_zh(input_path)
        if img is None:
            print(f"[ERROR] 无法读取图片: {input_path}")
            sys.exit(1)

        plate_text = infer_single(model, input_path, device)
        print(f"  结果: {plate_text}")

        if save_flag:
            out_name = f"ocr_{os.path.basename(input_path)}"
            out_path = os.path.join(SCRIPT_DIR, out_name)
            save_annotated_image(img, plate_text, out_path)
            print(f"  保存: {out_path}")

    elif os.path.isdir(input_path):
        # ===== 目录模式 =====
        print(f"\n{'='*55}")
        print(f"  批量识别")
        print(f"{'='*55}")
        print(f"  目录: {input_path}")

        results = process_directory(model, input_path, device)

        # 统计
        ok = sum(1 for _, t in results if t and t not in ("[识别失败]", "[读取失败]"))
        print(f"\n{'='*55}")
        print(f"  完成: {ok}/{len(results)} 张识别成功")
        if ok < len(results):
            print(f"  失败: {len(results) - ok} 张")
        print(f"{'='*55}")

    else:
        print(f"[ERROR] 路径不存在: {input_path}")
        print("请提供有效的图片文件路径或目录路径。")
        sys.exit(1)
