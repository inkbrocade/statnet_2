import os
import cv2
import numpy as np

from scipy.ndimage import (
    distance_transform_edt,
    label,
)

# =========================================================
# CONFIG
# =========================================================

IMAGE_PATH = "image.png"
HUMAN_MASK_PATH = "human_alpha.png"

MASK_PATHS = {
    "hair": "hair.png",
    "eyebrow": "eyebrow.png",
    "eye": "eye.png",
    "lip": "lip.png",
    "skin": "skin.png",
    "cloth": "cloth.png",
}

OUTPUT_DIR = "output"

# ---------------------------------------------------------
# GAP REPAIR CONTROL
# ---------------------------------------------------------

# 最大允许修复距离（像素）
DIST_THRESHOLD = 6

# reclaim连通域最大面积
# 超过该面积认为是真实others
MAX_COMPONENT_AREA = 120

# uncovered最小alpha
MIN_UNCOVERED_ALPHA = 0.01

# layer有效区域阈值
MASK_BIN_THRESHOLD = 0.05

# ---------------------------------------------------------
# SCORE WEIGHTS
# ---------------------------------------------------------

# 距离项权重
DIST_WEIGHT = 1.0

# 颜色项权重
COLOR_WEIGHT = 1.8

# 梯度项权重
GRADIENT_WEIGHT = 1.2

# ---------------------------------------------------------
# COLOR / GRADIENT CONTROL
# ---------------------------------------------------------

# 颜色sigma
COLOR_SIGMA = 25.0

# 梯度sigma
GRADIENT_SIGMA = 20.0

# =========================================================
# IO
# =========================================================

def load_mask(path):
    """
    Load grayscale alpha mask [0,1]
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(path)

    return mask.astype(np.float32) / 255.0


def save_mask(path, mask):
    mask = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, mask)


# =========================================================
# UTILS
# =========================================================

def build_union_mask(layers):
    stack = np.stack(list(layers.values()), axis=0)
    return np.max(stack, axis=0)


def compute_gradient_magnitude(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    grad = np.sqrt(gx * gx + gy * gy)
    return grad


# =========================================================
# LOAD IMAGE
# =========================================================

print("Loading image...")

image_bgr = cv2.imread(IMAGE_PATH)

if image_bgr is None:
    raise FileNotFoundError(IMAGE_PATH)

# 使用LAB更适合颜色距离
image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
image_lab = image_lab.astype(np.float32)

gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float32)

gradient_mag = compute_gradient_magnitude(gray)

# =========================================================
# LOAD MASKS
# =========================================================

print("Loading masks...")

human_alpha = load_mask(HUMAN_MASK_PATH)

layers = {}

for name, path in MASK_PATHS.items():
    layers[name] = load_mask(path)

# =========================================================
# STEP 1
# INITIAL COVERAGE
# =========================================================

print("Building union mask...")

union_mask = build_union_mask(layers)

# uncovered region
uncovered = np.clip(
    human_alpha - union_mask,
    0.0,
    1.0
)

# =========================================================
# STEP 2
# FIND ONLY SMALL GAP COMPONENTS
# =========================================================

print("Finding suspicious gaps...")

uncovered_binary = (
    uncovered > MIN_UNCOVERED_ALPHA
).astype(np.uint8)

# 连通域分析
cc_map, cc_count = label(uncovered_binary)

small_gap_mask = np.zeros_like(uncovered_binary)

for cc_id in range(1, cc_count + 1):

    region = (cc_map == cc_id)

    area = region.sum()

    # 只修复小区域
    if area <= MAX_COMPONENT_AREA:
        small_gap_mask[region] = 1

# =========================================================
# STEP 3
# ONLY REPAIR BOUNDARY BAND
# =========================================================

distance_to_union = distance_transform_edt(
    1 - (union_mask > MASK_BIN_THRESHOLD).astype(np.uint8)
)

boundary_gap = (
    small_gap_mask
    &
    (distance_to_union < DIST_THRESHOLD)
)

repair_y, repair_x = np.where(boundary_gap)

print(f"Repair pixels: {len(repair_y)}")

# =========================================================
# STEP 4
# BUILD DISTANCE MAPS
# =========================================================

print("Building distance maps...")

distance_maps = {}
nearest_indices = {}

for name, mask in layers.items():

    binary = (
        mask > MASK_BIN_THRESHOLD
    ).astype(np.uint8)

    dist, indices = distance_transform_edt(
        1 - binary,
        return_indices=True
    )

    distance_maps[name] = dist
    nearest_indices[name] = indices

# =========================================================
# STEP 5
# OWNERSHIP RECLAIM
# =========================================================

print("Running ownership reclaim...")

for y, x in zip(repair_y, repair_x):

    pixel_color = image_lab[y, x]

    pixel_gradient = gradient_mag[y, x]

    best_layer = None
    best_score = -1e9

    for name in layers.keys():

        dist = distance_maps[name][y, x]

        # 距离太远
        if dist > DIST_THRESHOLD:
            continue

        # 最近点
        indices = nearest_indices[name]

        ny = indices[0, y, x]
        nx = indices[1, y, x]

        # -------------------------------------------------
        # COLOR TERM
        # -------------------------------------------------

        neighbor_color = image_lab[ny, nx]

        color_diff = np.linalg.norm(
            pixel_color - neighbor_color
        )

        color_score = np.exp(
            -(color_diff ** 2)
            / (2 * COLOR_SIGMA * COLOR_SIGMA)
        )

        # -------------------------------------------------
        # DISTANCE TERM
        # -------------------------------------------------

        distance_score = np.exp(-dist)

        # -------------------------------------------------
        # GRADIENT TERM
        # -------------------------------------------------

        neighbor_gradient = gradient_mag[ny, nx]

        gradient_diff = abs(
            pixel_gradient - neighbor_gradient
        )

        gradient_score = np.exp(
            -(gradient_diff ** 2)
            / (2 * GRADIENT_SIGMA * GRADIENT_SIGMA)
        )

        # -------------------------------------------------
        # FINAL SCORE
        # -------------------------------------------------

        score = (
            (distance_score ** DIST_WEIGHT)
            *
            (color_score ** COLOR_WEIGHT)
            *
            (gradient_score ** GRADIENT_WEIGHT)
        )

        if score > best_score:
            best_score = score
            best_layer = name

    # -----------------------------------------------------
    # RECLAIM
    # -----------------------------------------------------

    if best_layer is not None:

        reclaim_alpha = uncovered[y, x]

        layers[best_layer][y, x] = max(
            layers[best_layer][y, x],
            reclaim_alpha
        )

# =========================================================
# STEP 6
# FINAL OTHERS
# =========================================================

print("Building final others...")

repaired_union = build_union_mask(layers)

others = np.clip(
    human_alpha - repaired_union,
    0.0,
    1.0
)

# =========================================================
# STEP 7
# OPTIONAL EDGE FEATHER
# =========================================================

print("Applying feather...")

for name in layers.keys():

    layers[name] = cv2.GaussianBlur(
        layers[name],
        (3, 3),
        0
    )

others = cv2.GaussianBlur(
    others,
    (3, 3),
    0
)

# =========================================================
# SAVE
# =========================================================

print("Saving results...")

os.makedirs(OUTPUT_DIR, exist_ok=True)

for name, mask in layers.items():

    save_mask(
        os.path.join(
            OUTPUT_DIR,
            f"{name}_repaired.png"
        ),
        mask
    )

save_mask(
    os.path.join(
        OUTPUT_DIR,
        "others_repaired.png"
    ),
    others
)

print("Done.")