import cv2
import numpy as np

# ====== 全局配置 ======
CONFIG = {
    'min_area': 5,
    'max_distance_to_hair': 20,   # 候选块到头发区域的最大距离
    'lower_hair': np.array([0, 0, 0]),        # 头发颜色下限（暗色）
    'upper_hair': np.array([180, 180, 80])     # 头发颜色上限（V<=80）
}

def reclaim_misclassified_hair(image_bgr, skin_mask, hair_mask,
                             min_area=None,
                             max_distance_to_hair=None,
                             return_visualization=False,
                             return_full_crop=False,
                             debug=False):
    """
    在 skin_mask（face）区域中找回被误判为皮肤的头发像素，合并到 hair_mask。
    最后只保留 hair_mask 中面积最大的连通域。
    """
    if min_area is None:
        min_area = CONFIG['min_area']
    if max_distance_to_hair is None:
        max_distance_to_hair = CONFIG['max_distance_to_hair']

    # 统一为 0/255
    if skin_mask.max() <= 1:
        skin_mask = (skin_mask * 255).astype(np.uint8)
    if hair_mask.max() <= 1:
        hair_mask = (hair_mask * 255).astype(np.uint8)

    # 1. 生成头发颜色掩膜（暗色/低亮度）
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hair_color_mask = cv2.inRange(hsv, CONFIG['lower_hair'], CONFIG['upper_hair'])

    # 2. 在 skin_mask 区域中找像头发的像素
    reclaim_candidates = cv2.bitwise_and(skin_mask, hair_color_mask)

    # 3. 连通域分析
    num_labels_cand, labels_cand, stats_cand, _ = cv2.connectedComponentsWithStats(
        reclaim_candidates, connectivity=8
    )

    # 4. 距离图：非头发区域到最近头发区域的距离
    hair_bin = (hair_mask > 0).astype(np.uint8)
    distance_to_hair = cv2.distanceTransform(hair_bin, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    # 5. 过滤候选块：保留靠近已有头发区域的块
    final_candidates = np.zeros_like(reclaim_candidates)
    kept_blocks = []
    for label in range(1, num_labels_cand):
        area = stats_cand[label, cv2.CC_STAT_AREA]
        mask_label = (labels_cand == label).astype(np.uint8)
        dist_values = distance_to_hair[mask_label == 1]
        if len(dist_values) == 0:
            continue
        min_dist = np.min(dist_values)
        if area >= min_area and min_dist <= max_distance_to_hair:
            final_candidates[mask_label == 1] = 255
            kept_blocks.append((label, area, min_dist))

    # 6. 调试信息
    if debug:
        print("=" * 50)
        print("【在皮肤中找头发 - 调试信息】")
        print(f"候选区域像素总数: {np.sum(reclaim_candidates > 0)}")
        print(f"连通块数量: {num_labels_cand - 1}")
        print(f"保留的连通块数量: {len(kept_blocks)}")
        print(f"max_distance_to_hair: {max_distance_to_hair}, min_area: {min_area}")
        if num_labels_cand > 1:
            print("各连通块信息 (标签, 面积, 到头发最小距离):")
            for label in range(1, num_labels_cand):
                area = stats_cand[label, cv2.CC_STAT_AREA]
                mask_label = (labels_cand == label).astype(np.uint8)
                dist_values = distance_to_hair[mask_label == 1]
                min_dist = np.min(dist_values) if len(dist_values) > 0 else float('inf')
                status = "保留" if (area >= min_area and min_dist <= max_distance_to_hair) else "过滤"
                print(f"  块{label}: 面积={area}, 距离={min_dist:.2f} {status}")
        else:
            print("没有找到任何候选块")
        print("=" * 50)

    # 7. 清理原始 hair_mask：只保留最大连通域（可选，根据需求）
    num_labels_hair, labels_hair, stats_hair, _ = cv2.connectedComponentsWithStats(
        hair_mask, connectivity=8
    )
    if num_labels_hair > 1:
        areas = stats_hair[1:, cv2.CC_STAT_AREA]
        max_label = np.argmax(areas) + 1
        hair_mask = (labels_hair == max_label).astype(np.uint8) * 255

    # 8. 合并到 hair_mask
    updated_hair_mask = cv2.bitwise_or(hair_mask, final_candidates)

    # 9. 再次保留最大连通域（确保最终只有主头发区域）
    num_labels_final, labels_final, stats_final, _ = cv2.connectedComponentsWithStats(
        updated_hair_mask, connectivity=8
    )
    if num_labels_final > 1:
        areas = stats_final[1:, cv2.CC_STAT_AREA]
        max_label = np.argmax(areas) + 1
        updated_hair_mask = (labels_final == max_label).astype(np.uint8) * 255

    # 10. 生成完整头发抠图
    full_hair_crop = np.zeros_like(image_bgr)
    full_hair_crop[updated_hair_mask > 0] = image_bgr[updated_hair_mask > 0]

    # 11. 按需返回
    if not return_visualization and not return_full_crop:
        return updated_hair_mask
    elif return_visualization and not return_full_crop:
        new_area_mask = cv2.bitwise_and(updated_hair_mask, cv2.bitwise_not(hair_mask))
        new_area_image = np.zeros_like(image_bgr)
        new_area_image[new_area_mask > 0] = image_bgr[new_area_mask > 0]
        return updated_hair_mask, new_area_image, new_area_mask
    elif not return_visualization and return_full_crop:
        return updated_hair_mask, full_hair_crop
    else:
        new_area_mask = cv2.bitwise_and(updated_hair_mask, cv2.bitwise_not(hair_mask))
        new_area_image = np.zeros_like(image_bgr)
        new_area_image[new_area_mask > 0] = image_bgr[new_area_mask > 0]
        return updated_hair_mask, new_area_image, new_area_mask, full_hair_crop


if __name__ == "__main__":
    image = cv2.imread('/root/autodl-tmp/new/048_image.png')
    # 命名与内容一致
    skin_mask = cv2.imread('/root/autodl-tmp/48_face.png', cv2.IMREAD_GRAYSCALE)
    hair_mask = cv2.imread('/root/autodl-tmp/48_hair.png', cv2.IMREAD_GRAYSCALE)

    skin_mask = ((skin_mask > 127) * 255).astype(np.uint8)
    hair_mask = ((hair_mask > 127) * 255).astype(np.uint8)

    updated_hair, full_crop = reclaim_misclassified_hair(
        image, skin_mask, hair_mask,
        return_visualization=False,
        return_full_crop=True,
        debug=True
    )
    cv2.imwrite('updated_hair_mask.png', updated_hair)
    cv2.imwrite('full_hair_crop.png', full_crop)

    updated_hair, new_area_img, new_area_mask, full_crop = reclaim_misclassified_hair(
        image, skin_mask, hair_mask,
        return_visualization=True,
        return_full_crop=True,
        debug=True
    )
    cv2.imwrite('updated_hair_mask_v2.png', updated_hair)
    cv2.imwrite('new_hair_mask.png', new_area_mask)
    cv2.imwrite('new_hair_visualization.png', new_area_img)
    cv2.imwrite('full_hair_crop_v2.png', full_crop)

    print("处理完成！")