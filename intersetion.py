import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def get_original_image_size(original_image_path):
    """
    读取原始图片，获取其尺寸
    
    Args:
        original_image_path: 原始图片路径
    
    Returns:
        (height, width): 原始图片的尺寸
    """
    img = cv2.imread(original_image_path)
    if img is None:
        raise ValueError(f"无法读取原始图片: {original_image_path}")
    
    height, width = img.shape[:2]
    return height, width

def resize_mask_to_target(mask_path, target_size):
    """
    将遮罩图片调整到目标尺寸
    如果图片小于目标尺寸，补充黑边；如果大于，则裁剪
    
    Args:
        mask_path: 遮罩图片路径
        target_size: 目标尺寸 (height, width)
    
    Returns:
        调整后的二值遮罩
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"无法读取遮罩图片: {mask_path}")
    
    # 二值化：大于127的设为255，否则为0
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    target_h, target_w = target_size
    current_h, current_w = binary_mask.shape
    
    # 如果尺寸已经匹配，直接返回
    if current_h == target_h and current_w == target_w:
        return binary_mask
    
    # 创建目标尺寸的黑色画布
    resized_mask = np.zeros((target_h, target_w), dtype=np.uint8)
    
    # 计算需要复制或裁剪的区域
    copy_h = min(current_h, target_h)
    copy_w = min(current_w, target_w)
    
    # 将原始图片的有效区域复制到画布上（左上角对齐）
    resized_mask[:copy_h, :copy_w] = binary_mask[:copy_h, :copy_w]
    
    # 记录调整信息
    if current_h != target_h or current_w != target_w:
        action = []
        if current_h < target_h:
            action.append(f"高度不足: 补充 {target_h - current_h} 像素黑边")
        elif current_h > target_h:
            action.append(f"高度超出: 裁剪 {current_h - target_h} 像素")
        if current_w < target_w:
            action.append(f"宽度不足: 补充 {target_w - current_w} 像素黑边")
        elif current_w > target_w:
            action.append(f"宽度超出: 裁剪 {current_w - target_w} 像素")
        print(f"  尺寸调整: {current_h}x{current_w} -> {target_h}x{target_w} ({', '.join(action)})")
    
    return resized_mask

def compute_intersection(clothing_mask, skin_mask):
    """
    计算两个遮罩的交集
    """
    # 确保两个遮罩尺寸相同
    if clothing_mask.shape != skin_mask.shape:
        raise ValueError(f"遮罩尺寸不匹配: clothing {clothing_mask.shape} vs skin {skin_mask.shape}")
    
    # 转换为布尔类型便于计算
    clothing_bool = clothing_mask > 127
    skin_bool = skin_mask > 127
    
    # 计算交集
    intersection = np.logical_and(clothing_bool, skin_bool)
    
    # 转换回0-255的图像
    result = np.zeros_like(clothing_mask)
    result[intersection] = 255
    
    return result

def compute_skin_minus_intersection(skin_mask, intersection_mask):
    """
    计算 skin 减去 intersection 的部分（skin 中不属于 clothing 的区域）
    
    Args:
        skin_mask: skin遮罩
        intersection_mask: 交集遮罩
    
    Returns:
        skin_only 遮罩
    """
    # 确保两个遮罩尺寸相同
    if skin_mask.shape != intersection_mask.shape:
        raise ValueError(f"遮罩尺寸不匹配: skin {skin_mask.shape} vs intersection {intersection_mask.shape}")
    
    # 转换为布尔类型
    skin_bool = skin_mask > 127
    intersection_bool = intersection_mask > 127
    
    # 计算差集：skin 且 非 intersection
    skin_only = np.logical_and(skin_bool, ~intersection_bool)
    
    # 转换回0-255的图像
    result = np.zeros_like(skin_mask)
    result[skin_only] = 255
    
    return result

def process_masks(input_folder, output_folder, images_folder=None, start_idx=1, end_idx=100):
    """
    处理指定范围内的遮罩图片
    
    Args:
        input_folder: 输入文件夹路径（存放遮罩图片）
        output_folder: 输出文件夹路径（存放交集结果）
        images_folder: 原始图片文件夹路径（用于获取尺寸信息）
        start_idx: 起始序号（默认1）
        end_idx: 结束序号（默认100）
    """
    # 创建输出文件夹
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # 创建 skin_only 子文件夹
    skin_only_folder = os.path.join(output_folder, "skin_only")
    Path(skin_only_folder).mkdir(parents=True, exist_ok=True)
    
    # 如果没有指定images_folder，则使用input_folder
    if images_folder is None:
        images_folder = input_folder
    
    success_count = 0
    failed_count = 0
    failed_indices = []
    
    print(f"原始图片文件夹: {images_folder}")
    print(f"遮罩文件夹: {input_folder}")
    print(f"输出文件夹: {output_folder}")
    print(f"Skin Only 输出文件夹: {skin_only_folder}")
    print("-" * 50)
    
    for idx in range(start_idx, end_idx + 1):
        # 构建文件名（使用3位数字格式）
        idx_str = f"{idx:03d}"
        
        # 原始图片路径
        original_image_path = os.path.join(images_folder, f"{idx_str}_image.png")
        
        # 遮罩文件路径
        clothing_path = os.path.join(input_folder, f"{idx_str}_mask_clothing.png")
        skin_path = os.path.join(input_folder, f"{idx_str}_mask_skin.png")
        
        # 检查原始图片是否存在
        if not os.path.exists(original_image_path):
            print(f"\n警告: 序号 {idx:03d} - 找不到原始图片 {idx_str}_image.png")
            failed_count += 1
            failed_indices.append((idx, "missing_original_image"))
            continue
        
        # 检查遮罩文件是否存在
        if not os.path.exists(clothing_path):
            print(f"\n警告: 序号 {idx:03d} - 找不到文件 {idx_str}_mask_clothing.png")
            failed_count += 1
            failed_indices.append((idx, "missing_clothing"))
            continue
            
        if not os.path.exists(skin_path):
            print(f"\n警告: 序号 {idx:03d} - 找不到文件 {idx_str}_mask_skin.png")
            failed_count += 1
            failed_indices.append((idx, "missing_skin"))
            continue
        
        try:
            print(f"\n处理序号 {idx:03d}:")
            
            # 获取原始图片尺寸
            target_size = get_original_image_size(original_image_path)
            target_h, target_w = target_size
            print(f"  原始图片尺寸: {target_h} x {target_w}")
            
            # 加载并调整遮罩到目标尺寸
            clothing_mask = resize_mask_to_target(clothing_path, target_size)
            skin_mask = resize_mask_to_target(skin_path, target_size)
            
            # 计算交集 (clothing ∩ skin)
            intersection_mask = compute_intersection(clothing_mask, skin_mask)
            
            # 计算 skin - intersection (skin中不属于clothing的部分)
            skin_only_mask = compute_skin_minus_intersection(skin_mask, intersection_mask)
            
            # 保存交集结果
            intersection_filename = f"{idx_str}_mask_intersection.png"
            intersection_path = os.path.join(output_folder, intersection_filename)
            cv2.imwrite(intersection_path, intersection_mask)
            
            # 保存 skin_only 结果
            skin_only_filename = f"{idx_str}_mask_skin_only.png"
            skin_only_path = os.path.join(skin_only_folder, skin_only_filename)
            cv2.imwrite(skin_only_path, skin_only_mask)
            
            # 统计白色像素数量
            intersection_pixels = np.sum(intersection_mask > 0)
            skin_only_pixels = np.sum(skin_only_mask > 0)
            total_pixels = target_h * target_w
            
            intersection_ratio = intersection_pixels / total_pixels * 100
            skin_only_ratio = skin_only_pixels / total_pixels * 100
            
            print(f"  ✓ 成功保存")
            print(f"    交集 (clothing∩skin): {intersection_pixels} 像素 ({intersection_ratio:.2f}%)")
            print(f"    Skin Only (skin - clothing): {skin_only_pixels} 像素 ({skin_only_ratio:.2f}%)")
            
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ 处理失败: {str(e)}")
            failed_count += 1
            failed_indices.append((idx, str(e)))
    
    # 输出处理结果统计
    print("\n" + "="*50)
    print(f"处理完成！")
    print(f"成功: {success_count} 张")
    print(f"失败: {failed_count} 张")
    
    if failed_indices:
        print("\n失败的图片序号:")
        for idx, reason in failed_indices:
            print(f"  {idx:03d}: {reason}")
    
    return success_count, failed_count

def main():
    """
    主函数 - 你可以在这里修改路径和参数
    """
    # ===== 请在这里修改路径 =====
    input_folder = "/root/autodl-tmp/clothing_data/valid"      # 遮罩文件夹路径（存放 _mask_clothing.png 和 _mask_skin.png）
    output_folder = "./intersection/valid"    # 输出文件夹路径（存放交集结果和skin_only子文件夹）
    images_folder = "/root/autodl-tmp/clothing_data/valid"  # 原始图片文件夹路径（存放 _image.png）
    
    # 处理序号范围
    START_IDX = 1      # 起始序号
    END_IDX = 100      # 结束序号
    # ===============================
    
    # 检查文件夹是否存在
    if not os.path.exists(input_folder):
        print(f"错误: 遮罩文件夹不存在: {input_folder}")
        print("请修改代码中的 input_folder 变量为正确的路径")
        return
    
    if not os.path.exists(images_folder):
        print(f"错误: 原始图片文件夹不存在: {images_folder}")
        print("请修改代码中的 images_folder 变量为正确的路径")
        return
    
    print("="*50)
    print("遮罩交集计算程序 - 基于原始图片尺寸版本")
    print("支持生成交集和skin_only遮罩")
    print("="*50)
    print(f"原始图片文件夹: {images_folder}")
    print(f"遮罩文件夹: {input_folder}")
    print(f"输出文件夹: {output_folder}")
    print(f"处理范围: {START_IDX:03d} - {END_IDX:03d}")
    print("="*50)
    
    # 处理遮罩
    process_masks(input_folder, output_folder, images_folder, START_IDX, END_IDX)

if __name__ == "__main__":
    main()