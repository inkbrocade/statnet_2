import cv2
import numpy as np
from PIL import Image
import os

def guided_filter(I, p, r, eps):
    """
    导向滤波核心算法
    
    Args:
        I: 引导图像（原图RGB）
        p: 待滤波图像（粗糙遮罩）
        r: 滤波半径（建议5-15）
        eps: 正则化参数（建议0.01-0.1）
    
    Returns:
        q: 优化后的遮罩
    """
    # 关键修复：在处理前确保数据是uint8类型
    # 如果已经是float64，先转回uint8
    if I.dtype == np.float64:
        I = (I * 255).astype(np.uint8)
    elif I.dtype != np.uint8:
        I = I.astype(np.uint8)
    
    if p.dtype == np.float64:
        p = (p * 255).astype(np.uint8)
    elif p.dtype != np.uint8:
        p = p.astype(np.uint8)
    
    # 确保是3通道RGB
    if len(I.shape) == 2:
        I = cv2.cvtColor(I, cv2.COLOR_GRAY2RGB)
    
    # 转为浮点数进行计算
    I_float = I.astype(np.float64) / 255.0
    
    if len(p.shape) == 3:
        p = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    p_float = p.astype(np.float64) / 255.0
    
    # 引导图转为灰度（用原始uint8图像转换）
    if len(I.shape) == 3:
        guide = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)
    else:
        guide = I
    guide_float = guide.astype(np.float64) / 255.0
    
    # 计算均值
    mean_guide = cv2.boxFilter(guide_float, cv2.CV_64F, (r, r))
    mean_p = cv2.boxFilter(p_float, cv2.CV_64F, (r, r))
    mean_guide_p = cv2.boxFilter(guide_float * p_float, cv2.CV_64F, (r, r))
    mean_guide_guide = cv2.boxFilter(guide_float * guide_float, cv2.CV_64F, (r, r))
    
    # 计算系数
    cov_guide_p = mean_guide_p - mean_guide * mean_p
    var_guide = mean_guide_guide - mean_guide * mean_guide
    
    a = cov_guide_p / (var_guide + eps)
    b = mean_p - a * mean_guide
    
    # 均值滤波
    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))
    
    # 输出
    q = mean_a * guide_float + mean_b
    
    return (q * 255).astype(np.uint8)


def create_edge_mask(image, edge_dilation=3):
    """
    创建边缘区域遮罩（保护边缘不被过度平滑）
    
    Args:
        image: 原始图像
        edge_dilation: 边缘扩张像素
    
    Returns:
        边缘区域的遮罩
    """
    # 确保图像是uint8类型
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # 检测边缘
    edges = cv2.Canny(gray, 50, 150)
    
    # 扩张边缘区域
    kernel = np.ones((edge_dilation, edge_dilation), np.uint8)
    edge_mask = cv2.dilate(edges, kernel, iterations=1)
    
    return edge_mask


def generate_rough_mask_from_image(image_path, method="threshold"):
    """
    如果只有原图，自动生成粗糙遮罩
    
    Args:
        image_path: 原图路径
        method: 生成方法 ("rembg", "threshold", "edge")
    
    Returns:
        rough_mask: 生成的遮罩
    """
    print(f"🎭 尝试从原图生成遮罩 (方法: {method})...")
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法加载图像: {image_path}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if method == "rembg":
        try:
            from rembg import remove
            input_img = Image.open(image_path)
            output_img = remove(input_img)
            mask = np.array(output_img.split()[-1])
            print("✅ 使用 rembg 生成遮罩成功")
            return mask
        except ImportError:
            print("⚠️ rembg 未安装，切换到 threshold 方法")
            return generate_rough_mask_from_image(image_path, method="threshold")
        except Exception as e:
            print(f"⚠️ rembg 失败: {e}，切换到 threshold 方法")
            return generate_rough_mask_from_image(image_path, method="threshold")
    
    elif method == "threshold":
        # 简单的阈值分割
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 使用Otsu自动阈值
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        print("✅ 使用阈值分割生成遮罩成功")
        return mask
    
    elif method == "edge":
        # 边缘检测+填充
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.dilate(edges, kernel, iterations=3)
        mask = cv2.erode(mask, kernel, iterations=2)
        # 填充内部空洞
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, contours, -1, 255, -1)
        print("✅ 使用边缘检测生成遮罩成功")
        return mask
    
    else:
        raise ValueError(f"未知的方法: {method}")


def refine_mask_with_guided_filter(image_path, rough_mask_path=None, 
                                   r=8, eps=0.05,
                                   preserve_edges=True,
                                   auto_generate_mask=True):
    """
    使用导向滤波优化人物遮罩
    
    Args:
        image_path: 原图路径
        rough_mask_path: 粗糙遮罩路径（如果为None，则自动生成）
        r: 导向滤波半径（越大边缘越柔和）
        eps: 平滑参数（越小边缘保持越好）
        preserve_edges: 是否保留边缘细节
        auto_generate_mask: 是否自动生成遮罩（当遮罩文件不存在时）
    
    Returns:
        refined_mask: 优化后的遮罩
    """
    
    print(f"📷 加载图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法加载图像: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 处理遮罩
    if rough_mask_path is None or not os.path.exists(rough_mask_path):
        if auto_generate_mask:
            print(f"⚠️ 遮罩不存在，自动生成...")
            rough_mask = generate_rough_mask_from_image(image_path)
        else:
            raise FileNotFoundError(f"遮罩文件不存在: {rough_mask_path}")
    else:
        print(f"🎭 加载遮罩: {rough_mask_path}")
        rough_mask = cv2.imread(rough_mask_path, cv2.IMREAD_GRAYSCALE)
        if rough_mask is None:
            raise ValueError(f"无法加载遮罩: {rough_mask_path}")
    
    # 确保尺寸一致
    if image.shape[:2] != rough_mask.shape:
        print(f"⚠️ 尺寸不一致，调整遮罩尺寸...")
        rough_mask = cv2.resize(rough_mask, (image.shape[1], image.shape[0]))
    
    print(f"🔧 参数: 半径={r}, 平滑度={eps}")
    print(f"📐 图像尺寸: {image.shape[:2]}, 遮罩尺寸: {rough_mask.shape}")
    
    # 应用导向滤波
    refined = guided_filter(image, rough_mask, r, eps)
    
    # 可选：保护边缘区域
    if preserve_edges:
        print("✨ 保护边缘细节...")
        edge_mask = create_edge_mask(image, edge_dilation=3)
        # 在边缘区域保留更多原始遮罩信息
        refined = np.where(edge_mask > 0, rough_mask, refined)
    
    return refined


if __name__ == "__main__":
    
    print("🎯 导向滤波人物遮罩优化工具")
    print("=" * 50)
    
    # ========== 请修改这里的路径 ==========
    image_path = "/root/autodl-tmp/005_image.png"
    mask_path = "/root/autodl-tmp/ComfyUI_temp_pcrbn_00001_.png"
    
    # 检查图像是否存在
    if not os.path.exists(image_path):
        print(f"❌ 图像不存在: {image_path}")
        exit(1)
    
    # 模式选择
    if os.path.exists(mask_path):
        print("✅ 找到遮罩文件，使用标准模式处理\n")
        
        # 推荐参数配置
        params_list = [
            (3, 0.02, "轻柔边缘"),
        ]
        
        for r, eps, name in params_list:
            print(f"\n🔧 测试参数: {name}")
            print("-" * 40)
            try:
                result = refine_mask_with_guided_filter(
                    image_path, mask_path,
                    r=r, eps=eps,
                    preserve_edges=True
                )
                
                output = f"refined_mask_{name}.png"
                Image.fromarray(result).save(output)
                print(f"✅ 保存: {output}")
            except Exception as e:
                print(f"❌ 错误: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"\n{'='*50}")
        print("✅ 处理完成！")
        
    else:
        print(f"⚠️ 遮罩不存在: {mask_path}")
        print("🔄 切换到自动模式：将自动生成遮罩并优化\n")
        
        # 自动模式
        try:
            result = refine_mask_with_guided_filter(
                image_path, 
                rough_mask_path=None,
                r=8, 
                eps=0.05,
                preserve_edges=True,
                auto_generate_mask=True
            )
            
            output = "auto_refined_mask.png"
            Image.fromarray(result).save(output)
            print(f"\n✅ 最终结果已保存: {output}")
            
        except Exception as e:
            print(f"❌ 自动处理失败: {e}")
            import traceback
            traceback.print_exc()