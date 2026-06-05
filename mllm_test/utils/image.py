"""
RSAgent 图像处理工具
包含：图片加载、保存、叠加、遮罩提取、IoU计算等

论文参考：
- 图片预处理和尺寸统一
- 遮罩叠加生成视觉反馈
- RGB history pool 渲染
"""
from typing import Tuple, Optional, List
import numpy as np
import cv2
import base64
import io


# =========================================================
# 图片加载与保存
# =========================================================

def load_image(path: str) -> np.ndarray:
    """
    加载图片 (BGR格式，OpenCV默认)
    
    输入: 文件路径 (支持 jpg, png, bmp, tiff 等)
    输出: numpy array (H, W, 3) uint8, BGR格式
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法加载图片: {path}")
    return img


def load_image_rgb(path: str) -> np.ndarray:
    """
    加载图片 (RGB格式)
    
    输入: 文件路径
    输出: numpy array (H, W, 3) uint8, RGB格式
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法加载图片: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(path: str) -> np.ndarray:
    """
    加载遮罩（灰度格式）
    
    输入: 文件路径
    输出: numpy array (H, W) uint8, 0-255
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"无法加载遮罩: {path}")
    return mask


def save_image(image: np.ndarray, path: str) -> None:
    """
    保存图片
    
    输入:
        image: numpy array (BGR格式)
        path: 保存路径
    输出: None（写入文件）
    """
    cv2.imwrite(path, image)


def save_mask(mask: np.ndarray, path: str) -> None:
    """
    保存遮罩
    
    输入: 遮罩数组 (任意格式，自动归一化到0-255)
    """
    if mask.dtype != np.uint8:
        if mask.max() <= 1.0:
            mask = (mask * 255).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)
    cv2.imwrite(path, mask)


# =========================================================
# 图片尺寸处理
# =========================================================

def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    interpolation: int = cv2.INTER_LANCZOS4
) -> np.ndarray:
    """
    调整图片尺寸
    
    输入:
        image: 原图
        target_size: (width, height)
        interpolation: 插值方法
    输出: 调整后的图片
    """
    if image.shape[:2][::-1] == target_size:
        return image
    return cv2.resize(image, target_size, interpolation=interpolation)


def resize_mask(
    mask: np.ndarray,
    target_size: Tuple[int, int]
) -> np.ndarray:
    """
    调整遮罩尺寸（使用最近邻插值保持二值性）
    
    输入:
        mask: 遮罩
        target_size: (width, height)
    输出: 调整后的遮罩
    """
    if mask.shape[:2][::-1] == target_size:
        return mask
    return cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)


def crop_image(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int]
) -> np.ndarray:
    """
    裁剪图片
    
    输入:
        image: 原图
        bbox: (x1, y1, x2, y2) 像素坐标
    输出: 裁剪后的图片
    """
    x1, y1, x2, y2 = bbox
    h, w = image.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    return image[y1:y2, x1:x2]


# =========================================================
# 图片编码（Base64）
# =========================================================

def image_to_base64(
    image: np.ndarray,
    format: str = ".jpg",
    quality: int = 85
) -> str:
    """
    图片转 base64 字符串
    
    输入:
        image: numpy array (BGR格式)
        format: 编码格式 '.jpg' 或 '.png'
        quality: JPEG质量 (1-100)
    输出: base64字符串（不含data URL前缀）
    
    使用场景: 发送给VLM API
    """
    if format == ".jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif format == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    else:
        params = []
    
    success, buffer = cv2.imencode(format, image, params)
    if not success:
        raise RuntimeError("图片编码失败")
    
    return base64.b64encode(buffer).decode("utf-8")


def image_to_data_url(
    image: np.ndarray,
    format: str = ".jpg",
    quality: int = 85
) -> str:
    """
    图片转 data URL（可直接用于HTML或API）
    
    输入: 同上
    输出: "data:image/jpeg;base64,..." 格式
    """
    b64 = image_to_base64(image, format, quality)
    mime = "image/jpeg" if format == ".jpg" else "image/png"
    return f"data:{mime};base64,{b64}"


def base64_to_image(b64_string: str) -> np.ndarray:
    """
    base64字符串转图片
    
    输入: base64字符串（可带data URL前缀）
    输出: numpy array (BGR格式)
    """
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    
    buffer = base64.b64decode(b64_string)
    nparr = np.frombuffer(buffer, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise RuntimeError("base64解码失败")
    return img


# =========================================================
# 遮罩叠加（用于VLM视觉反馈）
# =========================================================

def overlay_mask_on_image(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.4
) -> np.ndarray:
    """
    将单个遮罩叠加到图片上（半透明彩色层）
    
    输入:
        image: 原图 (BGR, H, W, 3)
        mask: 遮罩 (H, W)，值域 0-255 或 0/1 或 bool
        color: 叠加颜色 (B, G, R)，默认红色
        alpha: 透明度 0.0-1.0
    输出: 叠加后的图片 (BGR, H, W, 3)
    """
    # 标准化遮罩为 0/1
    if mask.dtype == np.float32 or mask.dtype == np.float64:
        mask_bin = (mask > 0.5).astype(np.uint8)
    elif mask.max() > 1:
        mask_bin = (mask > 127).astype(np.uint8)
    else:
        mask_bin = mask.astype(np.uint8)
    
    # 创建彩色层
    color_layer = np.zeros_like(image)
    color_layer[mask_bin == 1] = color
    
    # 混合
    result = cv2.addWeighted(image, 1 - alpha, color_layer, alpha, 0)
    return result


def overlay_multiple_masks(
    image: np.ndarray,
    masks: List[np.ndarray],
    colors: Optional[List[Tuple[int, int, int]]] = None,
    alpha: float = 0.4
) -> np.ndarray:
    """
    将多个遮罩叠加到论文的"history pool"可视化
    
    输入:
        image: 原图
        masks: 遮罩列表
        colors: 颜色列表（每个遮罩一种颜色），默认自动生成
        alpha: 透明度
    输出: 叠加后的图片
    
    论文参考: RGB pixel-wise history pool visualization
    """
    if not masks:
        return image.copy()
    
    # 默认颜色（确保视觉可区分）
    if colors is None:
        default_colors = [
            (0, 0, 255),    # 红
            (0, 255, 0),    # 绿
            (255, 0, 0),    # 蓝
            (0, 255, 255),  # 黄
            (255, 0, 255),  # 紫
            (255, 255, 0),  # 青
            (0, 165, 255),  # 橙
            (128, 0, 255),  # 粉
        ]
        colors = [default_colors[i % len(default_colors)] for i in range(len(masks))]
    
    result = image.copy()
    for mask, color in zip(masks, colors):
        result = overlay_mask_on_image(result, mask, color, alpha)
    
    return result


# =========================================================
# 遮罩提取（从叠加图中还原遮罩）
# =========================================================

def extract_red_mask_from_overlay(
    overlay: np.ndarray,
    original: Optional[np.ndarray] = None,
    color_space: str = "auto"
) -> np.ndarray:
    """
    从叠加图中提取红色遮罩区域
    
    输入:
        overlay: 叠加图 (BGR)
        original: 原图（可选，用于差分法）
        color_space: "auto", "hsv", 或 "bgr"
    输出: 二值遮罩 (H, W) 0-255
    
    两种策略:
        1. 差分法（有原图时）：overlay - original = 遮罩区域
        2. 阈值法（无原图时）：直接检测红色通道
    """
    if original is not None:
        # 策略1：差分法（更鲁棒）
        diff = cv2.absdiff(overlay, original)
        hsv_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2HSV)
        
        # 红色在HSV跨越0度，需要两个范围
        lower1 = np.array([0, 50, 50])
        upper1 = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv_diff, lower1, upper1)
        
        lower2 = np.array([170, 50, 50])
        upper2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv_diff, lower2, upper2)
        
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        # 策略2：颜色阈值法
        if color_space == "hsv":
            hsv = cv2.cvtColor(overlay, cv2.COLOR_BGR2HSV)
            lower1 = np.array([0, 50, 50])
            upper1 = np.array([10, 255, 255])
            lower2 = np.array([170, 50, 50])
            upper2 = np.array([180, 255, 255])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            # BGR空间：红色特征 R >> G 且 R >> B
            b, g, r = cv2.split(overlay)
            mask = ((r > 150) & (r > g + 30) & (r > b + 30)).astype(np.uint8) * 255
    
    # 清理噪声
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask


def extract_mask_by_color(
    image: np.ndarray,
    target_color: Tuple[int, int, int],
    tolerance: int = 30
) -> np.ndarray:
    """
    按颜色提取遮罩区域
    
    输入:
        image: 图片 (BGR)
        target_color: 目标颜色 (B, G, R)
        tolerance: 颜色容差
    输出: 二值遮罩
    """
    lower = np.array([max(0, c - tolerance) for c in target_color])
    upper = np.array([min(255, c + tolerance) for c in target_color])
    mask = cv2.inRange(image, lower, upper)
    
    # 清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# =========================================================
# 遮罩合并与计算
# =========================================================

def merge_masks_or(masks: List[np.ndarray]) -> np.ndarray:
    """
    合并多个遮罩（并集）
    
    输入: 遮罩列表
    输出: 合并后的遮罩
    
    论文参考: accumulative mask updates
    """
    if not masks:
        raise ValueError("Empty mask list")
    
    result = np.zeros_like(masks[0], dtype=np.uint8)
    for mask in masks:
        m = (mask > 0).astype(np.uint8)
        result = np.clip(result + m, 0, 1)
    
    return (result * 255).astype(np.uint8)


def merge_masks_and(masks: List[np.ndarray]) -> np.ndarray:
    """
    合并多个遮罩（交集）
    
    输入: 遮罩列表
    输出: 合并后的遮罩
    """
    if not masks:
        raise ValueError("Empty mask list")
    
    result = np.ones_like(masks[0], dtype=np.uint8)
    for mask in masks:
        m = (mask > 0).astype(np.uint8)
        result = result & m
    
    return (result * 255).astype(np.uint8)


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    计算两个遮罩的 IoU（Intersection over Union）
    
    输入: 两个遮罩 (任意格式)
    输出: IoU 值 0.0-1.0
    
    论文参考: reward based on IoU improvement
    """
    m1 = (mask1 > 0).astype(np.uint8)
    m2 = (mask2 > 0).astype(np.uint8)
    
    intersection = np.sum(m1 & m2)
    union = np.sum(m1 | m2)
    
    if union == 0:
        return 0.0
    
    return float(intersection) / float(union)


def compute_iou_batch(pred_masks: List[np.ndarray], gt_mask: np.ndarray) -> List[float]:
    """
    批量计算 IoU
    
    输入:
        pred_masks: 预测遮罩列表
        gt_mask: 真实遮罩
    输出: IoU 列表
    """
    return [compute_iou(pred, gt_mask) for pred in pred_masks]


def compute_mask_area(mask: np.ndarray) -> int:
    """计算遮罩面积（前景像素数）"""
    return int(np.sum(mask > 128))


def compute_mask_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """
    计算遮罩质心
    
    输入: 遮罩
    输出: (cx, cy) 质心坐标
    """
    ys, xs = np.where(mask > 128)
    if len(xs) == 0:
        return (0.0, 0.0)
    return (float(np.mean(xs)), float(np.mean(ys)))


def compute_mask_bbox(mask: np.ndarray, padding: int = 0) -> Tuple[int, int, int, int]:
    """
    计算遮罩的边界框
    
    输入:
        mask: 遮罩
        padding: 边距扩展（像素）
    输出: (x1, y1, x2, y2)
    """
    ys, xs = np.where(mask > 128)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    
    h, w = mask.shape[:2]
    x1 = max(0, int(np.min(xs)) - padding)
    y1 = max(0, int(np.min(ys)) - padding)
    x2 = min(w, int(np.max(xs)) + padding)
    y2 = min(h, int(np.max(ys)) + padding)
    
    return (x1, y1, x2, y2)


# =========================================================
# 遮罩可视化辅助
# =========================================================

def draw_point(
    image: np.ndarray,
    point: Tuple[int, int],
    radius: int = 5,
    color: Tuple[int, int, int] = (0, 255, 0),
    label: Optional[int] = None
) -> np.ndarray:
    """
    在图片上画点提示
    
    输入:
        image: 原图
        point: (x, y) 像素坐标
        radius: 点的半径
        color: 点的颜色
        label: 标签（1=前景绿色，0=红色）
    输出: 绘制后的图片
    """
    result = image.copy()
    
    if label is not None:
        color = (0, 255, 0) if label == 1 else (0, 0, 255)
    
    cv2.circle(result, point, radius, color, -1)
    cv2.circle(result, point, radius + 2, (255, 255, 255), 2)
    
    return result


def draw_box(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    在图片上画框提示
    
    输入:
        image: 原图
        box: (x1, y1, x2, y2)
        color: 框的颜色
        thickness: 线宽
    输出: 绘制后的图片
    """
    result = image.copy()
    cv2.rectangle(result, (box[0], box[1]), (box[2], box[3]), color, thickness)
    return result


def draw_text(
    image: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font_scale: float = 0.6,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2
) -> np.ndarray:
    """
    在图片上绘制文字
    
    输入:
        image: 原图
        text: 文字内容
        position: (x, y) 位置
    输出: 绘制后的图片
    """
    result = image.copy()
    cv2.putText(result, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return result


# =========================================================
# History Pool 渲染（论文核心可视化）
# =========================================================

def render_history_pool_overlay(
    image: np.ndarray,
    masks: List[np.ndarray],
    colors: Optional[List[Tuple[int, int, int]]] = None,
    alpha: float = 0.35,
    target_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    渲染 history pool 叠加图（论文中的 RGB pixel-wise visualization）
    
    输入:
        image: 原图
        masks: 历史池中所有遮罩
        colors: 每个遮罩的颜色
        alpha: 透明度
        target_size: 输出尺寸 (默认保持原图尺寸)
    输出: 渲染后的叠加图
    
    论文参考:
        The RGB pixel-wise history pool serves as a long-term memory...
        compressed to 384×384 pixels to reduce token consumption
    """
    if not masks:
        return image.copy()
    
    # 自动分配颜色
    if colors is None:
        default_colors = [
            (0, 0, 255), (0, 255, 0), (255, 0, 0),
            (0, 255, 255), (255, 0, 255), (255, 255, 0),
            (0, 165, 255), (128, 0, 255), (255, 128, 0),
            (0, 128, 255), (128, 255, 0), (255, 0, 128),
        ]
        colors = [default_colors[i % len(default_colors)] for i in range(len(masks))]
    
    # 渲染
    result = image.copy()
    for mask, color in zip(masks, colors):
        result = overlay_mask_on_image(result, mask, color, alpha)
    
    # 调整尺寸
    if target_size is not None:
        result = resize_image(result, target_size)
    
    return result


# =========================================================
# 工具函数
# =========================================================

def create_blank_image(width: int, height: int, color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """创建空白图片"""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = color
    return img


def create_blank_mask(height: int, width: int) -> np.ndarray:
    """创建空白遮罩"""
    return np.zeros((height, width), dtype=np.uint8)


def ensure_3channel(image: np.ndarray) -> np.ndarray:
    """确保图片是3通道"""
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """
    标准化遮罩到 0-255 二值格式
    
    输入: 任意格式的遮罩
    输出: uint8 二值遮罩 (0 或 255)
    """
    if mask.dtype == np.float32 or mask.dtype == np.float64:
        mask = (mask > 0.5).astype(np.uint8) * 255
    elif mask.max() <= 1:
        mask = (mask > 0).astype(np.uint8) * 255
    else:
        mask = (mask > 127).astype(np.uint8) * 255
    return mask


# =========================================================
# 调试辅助
# =========================================================

def display_image_info(image: np.ndarray, name: str = "image") -> None:
    """打印图片信息（用于调试）"""
    print(f"[{name}] shape={image.shape}, dtype={image.dtype}, "
          f"min={image.min()}, max={image.max()}")


def display_mask_info(mask: np.ndarray, name: str = "mask") -> None:
    """打印遮罩信息（用于调试）"""
    area = compute_mask_area(mask)
    print(f"[{name}] shape={mask.shape}, dtype={mask.dtype}, "
          f"area={area}, centroid={compute_mask_centroid(mask)}")