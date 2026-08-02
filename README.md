# 🚗 车牌检测与识别系统

基于 **YOLOv8 + CRNN-CTC** 的端到端车牌检测与字符识别系统。输入一张包含车辆的图片，自动检测车牌位置并识别车牌号。

> 📍 数据集: CCPD2020 (ccpd_green) | 🧠 框架: PyTorch | 🎯 检测: YOLOv8n | 🔤 识别: CRNN + BiLSTM + CTC

---

## ✨ 功能亮点

- 🔍 **YOLOv8 目标检测** — 精准定位图片中的车牌位置
- 🔤 **CRNN 字符识别** — CNN 提取特征 → BiLSTM 序列建模 → CTC 解码，支持不定长车牌号
- 📐 **透视矫正** — 多策略角点检测（Canny + 轮廓 / CCPD 标注），自动矫正倾斜车牌
- 📷 **实时摄像头** — 支持摄像头实时检测+识别，带 OCR 缓存和跳帧优化
- 🔗 **端到端 Pipeline** — 检测→矫正→识别一气呵成

---

## 📁 项目结构

```
├── train.py                          # YOLOv8 车牌检测训练
├── gen_yolo_labels.py                # CCPD 标注 → YOLO 格式转换
├── detect_demo.py                    # 单图检测演示
├── extract_plate_labels.py           # CCPD → 矫正车牌图片 + 标签提取
├── ocr_train.py                      # CRNN 字符识别模型训练
├── ocr_infer.py                      # OCR 单图推理
├── plate_recognition_pipeline.py     # ⭐ 端到端检测+识别 Pipeline
├── camera_realtime.py                # 📷 摄像头实时检测+识别
├── visualize_correction.py           # 透视矫正效果可视化
├── test_carPlate.py                  # 综合测试脚本
├── plate_ocr_best.pth                # 训练好的 CRNN 模型权重
├── runs/detect/train-3/weights/      # YOLOv8 训练权重
│   └── best.pt                       # 最佳检测模型
└── pipeline_results/                 # Pipeline 输出结果
```

---

## 🧩 技术架构

### 整体流程

```
输入图片 → YOLOv8 检测车牌位置 → 裁剪 ROI
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                  ▼
            轮廓检测角点        CCPD 文件名角点      直接缩放
                    │                 │                  │
                    ▼                 ▼                  │
             透视矫正 ←─────────────────────────────────┘
                    │
                    ▼
            CRNN + CTC 字符识别
                    │
                    ▼
              输出车牌号 + 标注结果图
```

### CRNN 模型结构

| 组件 | 配置 |
|------|------|
| CNN Backbone | 5层卷积 (1→64→128→256→512) + BatchNorm + MaxPool |
| 序列层 | 2层 BiLSTM (hidden=256) |
| 输出层 | Linear(512 → 75类) + CTC Loss |
| 参数量 | ~6.5M |

### 字符集

- 34 个省份简称 (皖沪津渝…)
- 25 个英文字母 (A-Z，去掉 I/O)
- 10 个数字 (0-9)
- 1 个 CTC blank
- **共计 70 类**

---

## 🚀 快速开始

### 环境要求

```bash
pip install ultralytics torch torchvision opencv-python pillow numpy
```

### 1. 训练检测模型

```bash
python train.py
```

使用 YOLOv8n 预训练模型在 CCPD2020 上微调，训练结果保存在 `runs/detect/train/`。

### 2. 准备识别数据

```bash
python extract_plate_labels.py
```

从 CCPD 文件名解析车牌号和四角点坐标，透视矫正后输出标准化的车牌图片。

### 3. 训练识别模型

```bash
python ocr_train.py
```

### 4. 端到端推理

```bash
# 单张图片
python plate_recognition_pipeline.py car.jpg --show

# 批量处理
python plate_recognition_pipeline.py car.jpg --padding 10
```

### 5. 摄像头实时识别

```bash
python camera_realtime.py                    # 默认摄像头
python camera_realtime.py --camera 1         # 指定摄像头 ID
python camera_realtime.py --width 1280 --height 720
```

**控制键：** `Q` 退出 | `S` 截图 | `空格` 暂停

---

## 📊 训练结果

| 指标 | YOLOv8 检测 | CRNN 识别 |
|------|------------|----------|
| 模型 | YOLOv8n | PlateCRNN |
| 参数量 | ~3M | ~6.5M |
| 输入尺寸 | 640×640 | 220×70 |
| 训练轮数 | 1 (快速验证) | 20 |
| Batch Size | 4 | 32 |
| 优化器 | Adam | Adam + CosineAnnealing |
| 损失函数 | YOLO Loss | CTC Loss |

---

## 🛠 关键技术点

### 多策略透视矫正

1. **轮廓检测** — Canny 边缘检测 + 多边形逼近，在 ROI 内寻找四边形角点
2. **CCPD 标注** — 从文件名解析真值角点，精度最高
3. **缩放降级** — 角点检测失败时 resize 到标准尺寸作为 fallback

### OCR 缓存 (摄像头模式)

使用 IoU 匹配跟踪画面中的同一车牌，避免重复 OCR，大幅降低计算开销。

### Windows 兼容处理

- `KMP_DUPLICATE_LIB_OK=TRUE` — 解决 PyTorch + OpenCV OpenMP 冲突
- `imread_zh()` — 使用 `np.frombuffer` + `cv2.imdecode` 绕过 cv2 中文路径问题
- `workers=0` — 避免 Windows 多进程 DataLoader 问题

---

## 📝 用法参考

### detect_demo.py — 检测单图

```bash
python detect_demo.py test.jpg          # 指定图片
python detect_demo.py test.jpg --show   # 显示结果
python detect_demo.py                   # 交互输入路径
```

### ocr_infer.py — 识别单张车牌

```bash
python ocr_infer.py plate_cropped.jpg
```

### visualize_correction.py — 对比矫正效果

```bash
python visualize_correction.py
```

---

## 🗂 数据说明

本项目使用 **CCPD2020** 数据集的 `ccpd_green` 子集。数据目录结构：

```
CCPD2020/
├── ccpd_green/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── plate_recognition/        # extract_plate_labels.py 输出
    ├── train/
    ├── val/
    ├── test/
    └── char_mapping.json
```

CCPD 文件名自带车牌号、四角点坐标等标注信息，无需额外标注文件。

---

## 👤 作者

**袁鑫程** — 信科2302 第三组

《人工智能》课程项目三 · 2024-2025 学年

---
> 💡 本项目同时包含课程优化记录中涉及的各类问题修复（CNN维度不匹配、OpenMP 冲突、中文路径读取、坐标错位等），详见 `项目优化记录.docx`。
