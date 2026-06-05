import cv2
import numpy as np

# ====== 全局配置 ======
CONFIG = {
    'min_area': 5   ,                # 最小连通面积（像素）
    'max_distance_to_skin': 5,    # 与原始皮肤的最大欧氏距离（像素）
    'lower_skin': np.array([0, 50, 50]),      # 肤色下限 HSV
    'upper_skin': np.array([10, 110, 210])    # 肤色上限 HSV
}

def reclaim_misclassified_skin(image_bgr, skin_mask, hair_mask,
                               min_area=None,
                               max_distance_to_skin=None,
                               return_visualization=False,
                               return_full_crop=False,
                               debug=False):
    if min_area is None:
        min_area = CONFIG['min_area']
    if max_distance_to_skin is None:
        max_distance_to_skin = CONFIG['max_distance_to_skin']

    # 统一为 0/255
    if skin_mask.max() <= 1:
        skin_mask = (skin_mask * 255).astype(np.uint8)
    if hair_mask.max() <= 1:
        hair_mask = (hair_mask * 255).astype(np.uint8)

    # 1. 生成肤色掩膜
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_skin = CONFIG['lower_skin']
    upper_skin = CONFIG['upper_skin']
    skin_color_mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # 2. 在 hair_mask 区域中找肤色像素
    reclaim_candidates = cv2.bitwise_and(hair_mask, skin_color_mask)
    
    # 3. 连通域分析
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(reclaim_candidates, connectivity=8)

    # 4. 距离图（原始皮肤，不膨胀）
    skin_mask_binary = (skin_mask > 0).astype(np.uint8)
    distance_to_skin = cv2.distanceTransform(skin_mask_binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    # 5. 过滤候选块
    final_candidates = np.zeros_like(reclaim_candidates)
    kept_blocks = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        mask_label = (labels == label).astype(np.uint8)
        dist_values = distance_to_skin[mask_label == 1]
        if len(dist_values) == 0:
            continue
        min_dist = np.min(dist_values)
        if area >= min_area and min_dist <= max_distance_to_skin:
            final_candidates[mask_label == 1] = 255
            kept_blocks.append((label, area, min_dist))


    # ====== 7. 先清理原始 skin_mask：只保留最大连通域 ======
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin_mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_label = np.argmax(areas) + 1
        skin_mask = (labels == max_label).astype(np.uint8) * 255

    # ====== 8. 合并皮肤遮罩 ======
    updated_skin_mask = cv2.bitwise_or(skin_mask, final_candidates)

    # ====== 9. 再次保留最大连通域（确保最终只有主区域） ======
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(updated_skin_mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_label = np.argmax(areas) + 1
        updated_skin_mask = (labels == max_label).astype(np.uint8) * 255

    # 10. 生成完整皮肤抠图
    full_skin_crop = np.zeros_like(image_bgr)
    full_skin_crop[updated_skin_mask > 0] = image_bgr[updated_skin_mask > 0]

    # 11. 按需返回（新增区域使用修正后的 skin_mask 计算）
    if not return_visualization and not return_full_crop:
        return updated_skin_mask
    elif return_visualization and not return_full_crop:
        new_area_mask = cv2.bitwise_and(updated_skin_mask, cv2.bitwise_not(skin_mask))
        new_area_image = np.zeros_like(image_bgr)
        new_area_image[new_area_mask > 0] = image_bgr[new_area_mask > 0]
        return updated_skin_mask, new_area_image, new_area_mask
    elif not return_visualization and return_full_crop:
        return updated_skin_mask, full_skin_crop
    else:
        new_area_mask = cv2.bitwise_and(updated_skin_mask, cv2.bitwise_not(skin_mask))
        new_area_image = np.zeros_like(image_bgr)
        new_area_image[new_area_mask > 0] = image_bgr[new_area_mask > 0]
        return updated_skin_mask, new_area_image, new_area_mask, full_skin_crop


if __name__ == "__main__":
    # ====== 加载图像 ======
    image = cv2.imread('/root/autodl-tmp/new/048_image.png')
    skin_mask = cv2.imread('/root/autodl-tmp/48_face.png', cv2.IMREAD_GRAYSCALE)
    hair_mask = cv2.imread('/root/autodl-tmp/48_hair.png', cv2.IMREAD_GRAYSCALE)

    # 确保为 0/255
    skin_mask = ((skin_mask > 127) * 255).astype(np.uint8)
    hair_mask = ((hair_mask > 127) * 255).astype(np.uint8)

    # ====== 1. 仅返回修正遮罩 + 完整抠图 ======
    updated_skin, full_crop = reclaim_misclassified_skin(
        image, skin_mask, hair_mask,
        return_visualization=False,
        return_full_crop=True,
    )
    cv2.imwrite('updated_skin_mask_v1.png', updated_skin)
    cv2.imwrite('full_skin_crop_v1.png', full_crop)

    # ====== 2. 返回新增区域可视化 + 完整抠图 ======
    updated_skin, new_area_img, new_area_mask, full_crop = reclaim_misclassified_skin(
        image, skin_mask, hair_mask,
        return_visualization=True,
        return_full_crop=True,
    )
    cv2.imwrite('updated_skin_mask_v2.png', updated_skin)
    cv2.imwrite('new_area_mask_v2.png', new_area_mask)
    cv2.imwrite('new_area_visualization_v2.png', new_area_img)
    cv2.imwrite('full_skin_crop_v2.png', full_crop)

    print("处理完成！已保存：")
    print("  - updated_skin_mask_v1.png")
    print("  - full_skin_crop_v1.png")
    print("  - updated_skin_mask_v2.png")
    print("  - new_area_mask_v2.png")
    print("  - new_area_visualization_v2.png")
    print("  - full_skin_crop_v2.png")