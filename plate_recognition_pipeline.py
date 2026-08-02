# -*- coding: utf-8 -*-
"""
端到端车牌检测+识别 Pipeline
================================
串联 YOLOv8 检测 → 透视矫正 → CRNN+CTC 字符识别，
输入一张车辆图片，输出带标注的结果图 + 车牌号。

Pipeline 流程:
  输入车图 → YOLO检测车牌位置 → 裁剪ROI → 四边形角点检测(Canny+轮廓)
    → 成功: 透视矫正 → OCR识别
    → 失败: resize(220,70) fallback → OCR识别
  → 在原图画框+标注车牌号 → 保存结果

用法:
  python plate_recognition_pipeline.py  car.jpg
  python plate_recognition_pipeline.py  car.jpg  --show
  python plate_recognition_pipeline.py  car.jpg  --padding 10
"""
import os
import sys

# 必须在 import torch 之前设置，解决 Windows 下 torch + opencv 的 OpenMP 冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 导入 OCR 模型定义（从 ocr_train.py）
# ============================================================
from ocr_train import (
    PlateCRNN, CHAR2IDX, IDX2CHAR, NUM_CLASSES,
    IMG_W, IMG_H, decode_predictions
)



# ============================================================
# 路径配置
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(SCRIPT_DIR, "runs", "detect", "plate_blue_green_v3", "weights", "best.pt")
OCR_MODEL_PATH  = os.path.join(SCRIPT_DIR, "plate_ocr_v2_best.pth")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "pipeline_results")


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
def load_yolo_model(model_path):
    """
    加载 YOLOv8 检测模型。

    参数：
        model_path : best.pt 文件路径
    返回：
        model : YOLO 实例
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] YOLO 模型文件不存在: {model_path}")
        print("请先运行 train.py 完成训练，生成 best.pt。")
        print("训练命令: python train.py")
        sys.exit(1)

    from ultralytics import YOLO
    print(f"[加载YOLO模型] {model_path}")
    model = YOLO(model_path, task='detect')
    print("  YOLO 模型就绪")
    return model


def load_ocr_model(model_path, device):
    """
    加载 CRNN 车牌识别模型。

    参数：
        model_path : plate_ocr_best.pth 文件路径
        device     : torch 设备
    返回：
        model : PlateCRNN(eval)
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] OCR 模型文件不存在: {model_path}")
        print("请先完成以下步骤：")
        print("  1. python extract_plate_labels.py   # 提取矫正车牌图片和标签")
        print("  2. python ocr_train.py              # 训练 CRNN 模型")
        sys.exit(1)

    print(f"[加载OCR模型] {model_path}")
    model = PlateCRNN(NUM_CLASSES).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"  OCR 模型就绪 (参数量: {sum(p.numel() for p in model.parameters()):,})")
    return model


# ============================================================
# 预处理
# ============================================================
def preprocess_plate(img):
    """
    将车牌图片预处理为 OCR 模型输入格式。
    与 ocr_train.py 训练时的预处理完全一致。

    参数：
        img : OpenCV 图片 (H,W) 灰度 或 (H,W,3) BGR
    返回：
        tensor : (1, 1, 70, 220) FloatTensor，值域 [-1, 1]
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(img, (IMG_W, IMG_H))
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    img = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)
    return img


# ============================================================
# 车牌 ROI 裁剪
# ============================================================
def crop_plate_roi(img, box, padding=5):
    """
    根据 YOLO 检测框裁剪车牌 ROI 区域（带边距）。

    参数：
        img     : 原始图片 (H, W, 3) BGR
        box     : (4,) tensor/list [x1, y1, x2, y2]，xyxy 格式
        padding : 向外扩展的像素数
    返回：
        roi   : 裁剪出的车牌区域 (np.ndarray)
        coords: (x1, y1, x2, y2) 实际裁剪坐标（clamp 后）
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]

    # 加边距并 clamp 到图片边界
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    roi = img[y1:y2, x1:x2]
    return roi, (x1, y1, x2, y2)


# ============================================================
# 车牌角点检测
# ============================================================
def preprocess_for_corners(roi):
    """
    图像预处理，提取用于轮廓检测的边缘图。
    多策略级联：直方图均衡 → 双边滤波(保边) → 多级Canny → 形态学闭运算连接断边。

    参数：
        roi : 车牌 ROI 区域 (H, W, 3) BGR
    返回：
        edges : 二值边缘图 (H, W) uint8
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 直方图均衡增强对比度（对暗光/小图特别有效）
    gray = cv2.equalizeHist(gray)

    # 双边滤波：去噪同时保留边缘（比 GaussianBlur 更适合找四边形边框）
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)

    # 多级 Canny：宽阈值捕获强边，窄阈值捕获弱边，二者取并集
    median_val = np.median(blurred)
    low1 = int(max(5, 0.3 * median_val))
    high1 = int(min(255, 0.9 * median_val))
    edges_wide = cv2.Canny(blurred, low1, high1)

    low2 = int(max(10, 0.5 * median_val))
    high2 = int(min(255, 1.5 * median_val))
    edges_narrow = cv2.Canny(blurred, low2, high2)

    # 合并两组边缘
    edges = cv2.bitwise_or(edges_wide, edges_narrow)

    # 形态学闭运算：连接车牌边框的断边
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return edges


def order_corners(pts):
    """
    将 4 个角点排序为 [左上, 右上, 右下, 左下]（OpenCV 标准顺序）。

    排序算法:
      1. 按 y 坐标排序
      2. 前两个（y 较小）是顶部点，按 x 排序确定左/右
      3. 后两个（y 较大）是底部点，按 x 排序确定左/右

    参数：
        pts : (4, 2) 无序角点
    返回：
        ordered : (4, 2) 排序后角点 [TL, TR, BR, BL]
    """
    pts = pts.reshape(4, 2)

    # 按 y 坐标排序
    y_sorted = pts[np.argsort(pts[:, 1])]

    # 顶部两个按 x 排序 → TL, TR
    top = y_sorted[:2]
    top = top[np.argsort(top[:, 0])]
    tl, tr = top[0], top[1]

    # 底部两个按 x 排序 → BR, BL
    bottom = y_sorted[2:]
    bottom = bottom[np.argsort(bottom[:, 0])]
    bl, br = bottom[0], bottom[1]

    return np.array([tl, tr, br, bl], dtype=np.float32)


def find_plate_contour(edges, roi_area):
    """
    在边缘图中寻找最可能是车牌边框的四边形。

    策略（改进版，对小 ROI 更友好）:
      1. findContours 同时获取外轮廓和内轮廓（RETR_LIST）
      2. 按面积降序排列
      3. approxPolyDP 多精度逼近：先用粗精度 (0.03) 再用细精度 (0.015)
      4. 找恰好 4 个顶点且面积合理的轮廓
      5. 对特别小的 ROI 进一步放宽限制
      6. 排序角点并返回

    参数：
        edges    : 二值边缘图
        roi_area : ROI 区域的像素面积，用于过滤退化四边形
    返回：
        corners : (4, 2) 排序后角点 [TL, TR, BR, BL]，失败返回 None
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # 按面积降序排列
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # 小 ROI 放宽阈值
    is_small = roi_area < 5000  # 约 70×70
    min_area_ratio = 0.03 if is_small else 0.08   # 最小面积占比
    min_quad_ratio = 0.12 if is_small else 0.20   # 四边形面积占比
    min_abs_area = 30 if is_small else 100         # 绝对最小面积

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < max(roi_area * min_area_ratio, min_abs_area):
            continue

        peri = cv2.arcLength(cnt, True)

        # 多精度逼近：先粗后细
        for epsilon_ratio in [0.03, 0.02, 0.015]:
            approx = cv2.approxPolyDP(cnt, epsilon_ratio * peri, True)
            if len(approx) == 4:
                rect_area = cv2.contourArea(approx)
                if rect_area >= roi_area * min_quad_ratio:
                    corners = order_corners(approx)
                    # 验证：角点应在图像边界内，且四边形宽高比合理
                    if _validate_corners(corners, edges.shape[1], edges.shape[0]):
                        return corners
                break  # 找到四边形就不再尝试更细精度

    return None


def _validate_corners(corners, img_w, img_h):
    """
    验证角点是否合理：
    - 所有角点在图像边界内（允许小幅溢出）
    - 宽度 > 高度（车牌横向）
    - 最小边长 > 10px
    """
    margin = 15
    for pt in corners:
        if pt[0] < -margin or pt[0] > img_w + margin:
            return False
        if pt[1] < -margin or pt[1] > img_h + margin:
            return False

    # 计算四边形大致宽高
    tl, tr, br, bl = corners
    top_w = np.linalg.norm(tr - tl)
    bot_w = np.linalg.norm(br - bl)
    avg_w = (top_w + bot_w) / 2
    left_h = np.linalg.norm(bl - tl)
    right_h = np.linalg.norm(br - tr)
    avg_h = (left_h + right_h) / 2

    if avg_w < 15 or avg_h < 8:
        return False
    if avg_w < avg_h * 1.2:  # 车牌必须横向（宽至少是高的 1.2 倍）
        return False

    return True


def extract_corners_from_ccpd_filename(img_path):
    """
    从 CCPD 文件名中解析四个角点坐标（用于透视校正）。
    CCPD 文件名格式: ...-x1&y1_x2&y2_x3&y3_x4&y4-其他信息
    角点顺序: 右下, 左下, 左上, 右上 → 转为 OpenCV [TL, TR, BR, BL]

    参数：
        img_path : 图片路径
    返回：
        corners : (4, 2) [TL, TR, BR, BL] 或 None
    """
    import re
    basename = os.path.basename(img_path)
    # 匹配四组 x&y 坐标: 数字&数字_数字&数字_数字&数字_数字&数字
    m = re.search(r'(\d+)&(\d+)_(\d+)&(\d+)_(\d+)&(\d+)_(\d+)&(\d+)', basename)
    if not m:
        return None
    try:
        coords = [(int(m.group(i)), int(m.group(i + 1))) for i in range(1, 9, 2)]
        if len(coords) != 4:
            return None
        # CCPD 顺序: [右下, 左下, 左上, 右上]
        br, bl, tl, tr = coords
        corners = np.array([tl, tr, br, bl], dtype=np.float32)
        # 验证坐标在合理范围
        if np.all(corners >= 0) and np.all(corners < 10000):
            return corners
    except Exception:
        return None
    return None


# ============================================================
# 透视矫正
# ============================================================
def perspective_correct(img, corners, plate_w=220, plate_h=70):
    """
    透视变换：将倾斜车牌矫正为正面标准视图。

    参数：
        img     : 包含车牌的图片 (原始图或 ROI)
        corners : (4, 2) 排序后角点 [TL, TR, BR, BL]
        plate_w : 输出宽度 (默认 220)
        plate_h : 输出高度 (默认 70)
    返回：
        corrected : (plate_h, plate_w, 3) BGR 矫正后图片
    """
    dst = np.array([
        [0, 0],
        [plate_w - 1, 0],
        [plate_w - 1, plate_h - 1],
        [0, plate_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst)
    corrected = cv2.warpPerspective(img, M, (plate_w, plate_h))
    return corrected


# ============================================================
# OCR 识别
# ============================================================
@torch.no_grad()
def ocr_recognize(model, plate_tensor, device):
    """
    对预处理后的车牌 tensor 进行 OCR 字符识别。

    参数：
        model        : PlateCRNN
        plate_tensor : (1, 1, 70, 220) FloatTensor
        device       : torch 设备
    返回：
        plate_text : 识别出的车牌号字符串
    """
    plate_tensor = plate_tensor.to(device)
    output = model(plate_tensor)  # (T, 1, num_classes)
    texts = decode_predictions(output, IDX2CHAR)
    plate_text = texts[0] if texts else ""
    return plate_text if plate_text else "[识别失败]"


# ============================================================
# 结果可视化
# ============================================================
def _get_font(size):
    """获取中文字体，按优先级查找。"""
    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",     # 黑体
        "C:/Windows/Fonts/msyh.ttc",       # 微软雅黑
        "C:/Windows/Fonts/simsun.ttc",     # 宋体
        "C:/Windows/Fonts/simkai.ttf",     # 楷体
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    # 最终 fallback：PIL 默认字体（不支持中文，但不崩溃）
    return ImageFont.load_default()


def draw_results(img, boxes, texts, confs, methods):
    """
    在原图上绘制检测框和识别结果（支持中文）。

    PIL 处理中文渲染，OpenCV 画框，最终合成。
    """
    h, w = img.shape[:2]
    # OpenCV BGR → PIL RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)

    colors_bgr = [
        (0, 255, 0), (255, 191, 0), (0, 191, 255), (255, 0, 255),
    ]

    for i, (box, text, conf, method) in enumerate(zip(boxes, texts, confs, methods)):
        b, g, r = colors_bgr[i % len(colors_bgr)]
        color_rgb = (r, g, b)
        x1, y1, x2, y2 = [int(v) for v in box]

        # 计算字体大小
        box_h = y2 - y1
        font_size = max(14, min(int(box_h * 0.45), 36))
        font = _get_font(font_size)

        label = f"{text} ({conf:.0%})" if text != "[识别失败]" else f"?? ({conf:.0%})"

        # 测量文字尺寸
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        # 标签放在框上方，空间不够则放框内
        label_y = y1 - th - 8
        if label_y < 0:
            label_y = y1 + 4
        label_x = x1 + 4

        # 半透明背景
        bg_x1 = max(0, x1)
        bg_x2 = min(w, x1 + tw + 12)
        bg_y1 = max(0, label_y - 2)
        bg_y2 = min(h, label_y + th + 6)
        overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        overlay_draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(*color_rgb, 165))
        pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay).convert('RGB')
        draw = ImageDraw.Draw(pil_img)

        # 白色文字
        draw.text((label_x + 2, label_y + 1), label, font=font, fill=(255, 255, 255))

        # 矫正方法小标
        small_font = _get_font(max(12, font_size - 6))
        method_map = {"perspective": "透视(轮廓)", "perspective_ccpd": "透视(CCPD)", "resize_fallback": "缩放"}
        method_str = method_map.get(method, method)
        draw.text((x1 + 4, y2 - font_size - 4), f"[{method_str}]", font=small_font, fill=(180, 180, 180))

    # PIL RGB → OpenCV BGR
    annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 画矩形框（用 OpenCV，避免 PIL 画线锯齿）
    for i, (box, _, _, _) in enumerate(zip(boxes, texts, confs, methods)):
        c = colors_bgr[i % len(colors_bgr)]
        cv2.rectangle(annotated, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), c, 2)

    return annotated


# ============================================================
# Pipeline 主流程
# ============================================================
def pipeline_process(img_path, yolo_model, ocr_model, device,
                     output_dir="pipeline_results", padding=5, show=False):
    """
    端到端车牌检测+识别的核心流程。

    Pipeline:
      YOLO检测 → 裁剪ROI → 角点检测 → 透视矫正(或resize fallback) → OCR识别
      → 可视化结果 → 保存

    参数：
        img_path    : 待处理图片路径
        yolo_model  : YOLO 实例
        ocr_model   : PlateCRNN 实例
        device      : torch 设备
        output_dir  : 结果保存目录
        padding     : ROI 裁剪边距（像素）
        show        : 是否显示结果窗口
    返回：
        summary : dict {
            'image': str,
            'detections': [{'box', 'confidence', 'plate_text', 'corners_found', 'method'}],
            'total': int
        }
    """
    os.makedirs(output_dir, exist_ok=True)

    summary = {
        'image': img_path,
        'detections': [],
        'total': 0
    }

    # ---- Step 1: 读取图片 ----
    print(f"\n[Step 1] 读取图片: {img_path}")
    img = imread_zh(img_path)
    if img is None:
        print(f"[ERROR] 无法读取图片: {img_path}")
        return summary

    h_orig, w_orig = img.shape[:2]
    print(f"  尺寸: {w_orig} x {h_orig}")

    # ---- Step 2: YOLO 检测 ----
    print(f"\n[Step 2] YOLO 检测车牌...")
    results = yolo_model(img, conf=0.2, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        print("  >> 未检测到车牌！")
        # 保存原图（标注无检测结果）
        out_name = os.path.join(output_dir, f"nodetect_{os.path.basename(img_path)}")
        cv2.imencode('.jpg', img)[1].tofile(out_name)
        print(f"  已保存原图: {out_name}")
        return summary

    boxes_tensor = result.boxes.xyxy
    confs_tensor = result.boxes.conf
    n_detections = len(boxes_tensor)
    print(f"  >> 检测到 {n_detections} 个车牌候选")

    # ---- Step 3-6: 逐个处理车牌 ----
    boxes = []
    texts = []
    confs = []
    methods = []

    for i in range(n_detections):
        box = boxes_tensor[i]
        conf = float(confs_tensor[i])
        print(f"\n{'─'*50}")
        print(f"[车牌 {i+1}/{n_detections}] 置信度: {conf:.2%}")

        # ---- Step 3: 裁剪 ROI ----
        roi, crop_coords = crop_plate_roi(img, box, padding=padding)
        roi_h, roi_w = roi.shape[:2]
        print(f"  ROI 尺寸: {roi_w} x {roi_h}")

        # 过滤过小的 ROI
        if roi_w < 20 or roi_h < 20:
            print(f"  [跳过] ROI 过小 ({roi_w}x{roi_h})，无法识别")
            continue

        # ---- Step 4: 角点检测 + 矫正 ----
        corrected = None
        corners = None
        method = "resize_fallback"

        # 策略1：轮廓检测（ROI 内寻找四边形边框）
        edges = preprocess_for_corners(roi)
        corners = find_plate_contour(edges, roi_w * roi_h)

        if corners is not None:
            try:
                corrected = perspective_correct(roi, corners)
                method = "perspective"
                print(f"  [矫正] 透视变换成功（轮廓检测到四角点）")
            except cv2.error:
                print(f"  [矫正] 透视变换失败，尝试下一策略")
                corrected = None
                corners = None

        # 策略2：CCPD 文件名角点（在原图上做透视变换，精度最高）
        if corrected is None:
            ccpd_corners = extract_corners_from_ccpd_filename(img_path)
            if ccpd_corners is not None:
                try:
                    corrected = perspective_correct(img, ccpd_corners)
                    method = "perspective_ccpd"
                    corners = ccpd_corners
                    print(f"  [矫正] 透视变换成功（CCPD文件名角点）")
                except cv2.error:
                    print(f"  [矫正] CCPD 透视变换失败，降级到缩放")

        # 策略3：直接缩放
        if corrected is None:
            corrected = cv2.resize(roi, (IMG_W, IMG_H))
            method = "resize_fallback"
            print(f"  [矫正] 使用简单缩放（角点检测 & CCPD 均失败）")

        # ---- Step 5: OCR 识别 ----
        plate_tensor = preprocess_plate(corrected)
        plate_text = ocr_recognize(ocr_model, plate_tensor, device)
        print(f"  [OCR] 识别结果: {plate_text}")

        boxes.append(crop_coords)
        texts.append(plate_text)
        confs.append(conf)
        methods.append(method)

        # 保存矫正后的车牌图片（调试用）
        plate_out = os.path.join(output_dir, f"plate_{i+1:02d}_{plate_text}.jpg")
        cv2.imencode('.jpg', corrected)[1].tofile(plate_out)

    # ---- Step 6: 可视化 ----
    print(f"\n{'─'*50}")
    print(f"[可视化] 绘制结果...")

    if boxes:
        annotated = draw_results(img, boxes, texts, confs, methods)

        out_name = f"result_{os.path.basename(img_path)}"
        out_path = os.path.join(output_dir, out_name)
        cv2.imencode('.jpg', annotated)[1].tofile(out_path)
        print(f"  结果保存: {out_path}")

        if show:
            cv2.imshow("Plate Recognition Pipeline", annotated)
            print("  按任意键关闭窗口...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # 构建 summary
        for box, text, conf, method in zip(boxes, texts, confs, methods):
            summary['detections'].append({
                'box': [int(v) for v in box],
                'confidence': round(conf, 4),
                'plate_text': text,
                'method': method
            })
        summary['total'] = len(boxes)

    return summary


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    # ---- 参数解析 ----
    if len(sys.argv) < 2 or "-h" in sys.argv or "--help" in sys.argv:
        print("=" * 60)
        print("  端到端车牌检测 + 识别 Pipeline")
        print("=" * 60)
        print()
        print("用法:")
        print("  python plate_recognition_pipeline.py  <图片路径>  [选项]")
        print()
        print("选项:")
        print("  --padding N     ROI 裁剪边距像素（默认: 5）")
        print("  --show          检测完弹出窗口显示结果")
        print("  -h, --help      显示帮助信息")
        print()
        print("示例:")
        print("  python plate_recognition_pipeline.py  car.jpg")
        print("  python plate_recognition_pipeline.py  car.jpg  --show")
        print("  python plate_recognition_pipeline.py  car.jpg  --padding 10")
        print()
        print("依赖:")
        print(f"  YOLO模型: {YOLO_MODEL_PATH}")
        print(f"  OCR模型:  {OCR_MODEL_PATH}")
        sys.exit(0)

    img_path = sys.argv[1]

    # 检查图片是否存在
    if not os.path.exists(img_path):
        print(f"[ERROR] 图片不存在: {img_path}")
        sys.exit(1)

    show_flag = "--show" in sys.argv
    padding = 25
    for i, a in enumerate(sys.argv):
        if a == "--padding" and i + 1 < len(sys.argv):
            try:
                padding = int(sys.argv[i + 1])
            except ValueError:
                print("[WARNING] --padding 参数无效，使用默认值 25")

    # ---- 设备 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"YOLO模型: {YOLO_MODEL_PATH}")
    print(f"OCR模型:  {OCR_MODEL_PATH}")

    # ---- 加载模型 ----
    yolo_model = load_yolo_model(YOLO_MODEL_PATH)
    ocr_model = load_ocr_model(OCR_MODEL_PATH, device)

    # ---- 运行 Pipeline ----
    print(f"\n{'='*60}")
    print(f"  Pipeline 开始处理")
    print(f"{'='*60}")

    summary = pipeline_process(
        img_path=img_path,
        yolo_model=yolo_model,
        ocr_model=ocr_model,
        device=device,
        output_dir=OUTPUT_DIR,
        padding=padding,
        show=show_flag
    )

    # ---- 输出总结 ----
    print(f"\n{'='*60}")
    print(f"  处理完成")
    print(f"{'='*60}")
    print(f"  图片: {summary['image']}")
    print(f"  检测到车牌: {summary['total']} 个")

    for i, det in enumerate(summary['detections']):
        print(f"\n  ── 车牌 [{i+1}] ──")
        print(f"    车牌号:   {det['plate_text']}")
        print(f"    置信度:   {det['confidence']:.2%}")
        print(f"    位置:     ({det['box'][0]}, {det['box'][1]}) → ({det['box'][2]}, {det['box'][3]})")
        print(f"    矫正方式: {det['method']}")

    if summary['total'] == 0:
        print(f"\n  (未检测到车牌，请检查输入图片)")

    print(f"\n  结果保存在: {OUTPUT_DIR}")
    print(f"{'='*60}")
