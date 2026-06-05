"""
历史池管理模块（History Pool）
对应论文 Section 3.3: RGB pixel-wise history as long-term memory

论文原文：
"The RGB pixel-wise history pool serves as a long-term memory, 
accumulating all previously proposed sub-mask candidates in a 
single visual token sequence."
"""
import time
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field

import numpy as np
import cv2

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HISTORY_POOL_SIZE, OUTPUT_DIR, SAVE_INTERMEDIATE
from utils.image import (
    resize_image, resize_mask, overlay_mask_on_image, 
    save_image, normalize_mask, merge_masks_or
)
from models.action import MaskCandidate, HistoryEntry, MaskSource


# =========================================================
# 预定义颜色（论文中使用不同颜色区分不同遮罩）
# =========================================================

MASK_COLORS = [
    (0, 0, 255),      # 红
    (0, 255, 0),      # 绿  
    (255, 0, 0),      # 蓝
    (0, 255, 255),    # 黄
    (255, 0, 255),    # 紫
    (255, 255, 0),    # 青
    (0, 165, 255),    # 橙
    (128, 0, 255),    # 粉
    (0, 128, 255),    # 浅橙
    (128, 255, 0),    # 浅绿
    (255, 0, 128),    # 玫红
    (0, 255, 128),    # 青绿
]


# =========================================================
# 历史池类
# =========================================================

class HistoryPool:
    """
    历史池管理器
    
    职责：
    1. 存储所有候选遮罩（按创建轮数分组）
    2. 管理遮罩ID分配
    3. 生成叠加渲染图（用于VLM视觉反馈）
    4. 压缩到固定尺寸（384x384）
    5. 支持遮罩合并和选择
    
    论文参考：
    "compressed to 384×384 pixels to reduce token consumption"
    """
    
    def __init__(
        self,
        pool_size: int = HISTORY_POOL_SIZE,
        target_size: Tuple[int, int] = (1024, 1024)
    ):
        """
        输入:
            pool_size: history pool 压缩尺寸（论文默认384）
            target_size: 主图片工作尺寸
        """
        self.pool_size = pool_size
        self.target_size = target_size
        
        # 存储结构
        self._entries: List[HistoryEntry] = []          # 历史条目列表
        self._masks: Dict[int, MaskCandidate] = {}      # mask_id -> MaskCandidate
        self._next_mask_id: int = 0                      # 自增ID
        
        # 缓存
        self._overlay_cache = None                       # 渲染缓存
        self._cache_valid = False                        # 缓存是否有效
        
        # 时间戳
        self._created_at = time.time()
    
    @property
    def size(self) -> int:
        """当前遮罩数量"""
        return len(self._entries)
    
    @property
    def next_id(self) -> int:
        """下一个可用的mask_id"""
        return self._next_mask_id
    
    @property
    def all_mask_ids(self) -> List[int]:
        """所有遮罩ID列表"""
        return [entry.mask_id for entry in self._entries]
    
    # =========================================================
    # 遮罩添加
    # =========================================================
    
    def add_mask(
        self,
        mask: np.ndarray,
        turn: int,
        source: MaskSource = MaskSource.POINT_POSITIVE,
        source_detail: str = "",
        score: float = 0.0
    ) -> int:
        """
        添加新遮罩到历史池
        
        输入:
            mask: 二值遮罩 (H, W), 0-255 或 0/1
            turn: 创建该遮罩的轮数
            source: 遮罩来源
            source_detail: 来源详情描述
            score: SAM置信度分数
        
        输出:
            mask_id: 新遮罩的唯一标识符
        """
        mask_id = self._next_mask_id
        self._next_mask_id += 1
        
        # 标准化遮罩
        mask_normalized = normalize_mask(mask)
        
        # 压缩到 pool_size
        mask_resized = resize_mask(mask_normalized, (self.pool_size, self.pool_size))
        
        # 分配颜色
        color = MASK_COLORS[mask_id % len(MASK_COLORS)]
        
        # 创建候选对象
        candidate = MaskCandidate(
            mask_id=mask_id,
            mask=mask_normalized,
            score=score,
            source=source,
            source_detail=source_detail,
            turn_created=turn
        )
        
        # 创建历史条目
        entry = HistoryEntry(
            turn=turn,
            mask_id=mask_id,
            mask=mask_resized,
            overlay=None,  # 延迟渲染
            color=color
        )
        
        # 存储
        self._masks[mask_id] = candidate
        self._entries.append(entry)
        
        # 标记缓存失效
        self._cache_valid = False
        
        return mask_id
    
    def add_masks_batch(
        self,
        masks: List[np.ndarray],
        turn: int,
        source: MaskSource = MaskSource.POINT_POSITIVE,
        source_detail: str = "",
        scores: Optional[List[float]] = None
    ) -> List[int]:
        """
        批量添加遮罩
        
        输入:
            masks: 遮罩列表
            turn: 创建轮数
            source: 来源
            source_detail: 详情
            scores: 置信度列表
        
        输出:
            mask_ids: 新遮罩ID列表
        """
        mask_ids = []
        for i, mask in enumerate(masks):
            score = scores[i] if scores and i < len(scores) else 0.0
            detail = f"{source_detail} (candidate {i+1})" if source_detail else f"candidate {i+1}"
            mid = self.add_mask(mask, turn, source, detail, score)
            mask_ids.append(mid)
        
        return mask_ids
    
    # =========================================================
    # 遮罩查询
    # =========================================================
    
    def get_mask(self, mask_id: int) -> Optional[MaskCandidate]:
        """
        获取候选遮罩
        
        输入: mask_id
        输出: MaskCandidate 或 None
        """
        return self._masks.get(mask_id)
    
    def get_mask_array(self, mask_id: int) -> Optional[np.ndarray]:
        """
        获取遮罩数组
        
        输入: mask_id
        输出: numpy array 或 None
        """
        candidate = self._masks.get(mask_id)
        return candidate.mask if candidate else None
    
    def get_masks_by_turn(self, turn: int) -> List[int]:
        """
        获取指定轮数创建的所有遮罩ID
        
        输入: turn
        输出: 该轮数创建的 mask_id 列表
        """
        return [entry.mask_id for entry in self._entries if entry.turn == turn]
    
    def get_all_candidates(self) -> List[MaskCandidate]:
        """获取所有候选遮罩"""
        return list(self._masks.values())
    
    # =========================================================
    # 叠加渲染（论文核心可视化）
    # =========================================================
    
    def render_overlay(
        self,
        image: np.ndarray,
        alpha: float = 0.35,
        target_size: Optional[Tuple[int, int]] = None,
        force_refresh: bool = False
    ) -> np.ndarray:
        """
        渲染所有遮罩的叠加图（论文中的 RGB pixel-wise history visualization）
        
        输入:
            image: 原始图片 (BGR)
            alpha: 透明度
            target_size: 输出尺寸（默认使用 target_size）
            force_refresh: 强制刷新缓存
        
        输出:
            叠加后的图片
        
        论文参考：
        "The RGB pixel-wise history pool serves as a long-term memory, 
        accumulating all previously proposed sub-mask candidates"
        """
        output_size = target_size or self.target_size
        
        # 检查缓存
        if self._cache_valid and not force_refresh and self._overlay_cache is not None:
            if self._overlay_cache.shape[:2][::-1] == output_size:
                return self._overlay_cache
        
        # 调整图片尺寸
        resized_image = resize_image(image, output_size)
        
        # 逐个遮罩叠加
        result = resized_image.copy()
        
        for entry in self._entries:
            # 调整遮罩到输出尺寸
            mask_resized = resize_mask(entry.mask, output_size)
            
            # 叠加
            result = overlay_mask_on_image(
                result, mask_resized, entry.color, alpha
            )
        
        # 更新缓存
        self._overlay_cache = result
        self._cache_valid = True
        
        return result
    
    def render_for_vlm(
        self,
        image: np.ndarray,
        alpha: float = 0.35
    ) -> np.ndarray:
        """
        生成VLM可用的叠加图（压缩到pool_size）
        
        输入:
            image: 原始图片
            alpha: 透明度
        
        输出:
            渲染图 (pool_size x pool_size)
        
        论文参考：
        "compressed to 384×384 pixels to reduce token consumption"
        """
        return self.render_overlay(
            image, alpha, 
            target_size=(self.pool_size, self.pool_size)
        )
    
    # =========================================================
    # 遮罩合并与选择
    # =========================================================
    
    def merge_masks(self, mask_ids: List[int]) -> Optional[np.ndarray]:
        """
        合并多个遮罩（并集）
        
        输入: mask_id 列表
        输出: 合并后的遮罩
        
        论文参考：
        "multi-selective via mask indices"
        """
        masks = []
        for mid in mask_ids:
            mask = self.get_mask_array(mid)
            if mask is not None:
                masks.append(mask)
        
        if not masks:
            return None
        
        return merge_masks_or(masks)
    
    def get_best_mask(self) -> Optional[int]:
        """
        获取最佳遮罩ID（基于分数和面积）
        
        输出: mask_id 或 None
        """
        if not self._masks:
            return None
        
        # 按分数排序
        candidates = sorted(
            self._masks.values(),
            key=lambda c: c.score,
            reverse=True
        )
        
        # 过滤掉空遮罩，返回分数最高的
        for candidate in candidates:
            if not candidate.is_empty:
                return candidate.mask_id
        
        return None
    
    def get_combined_best_mask(self) -> Optional[np.ndarray]:
        """
        获取合并后的最佳遮罩
        合并所有正分数的遮罩
        """
        positive_masks = []
        for candidate in self._masks.values():
            if candidate.score > 0 and not candidate.is_empty:
                positive_masks.append(candidate.mask)
        
        if not positive_masks:
            return None
        
        return merge_masks_or(positive_masks)
    
    # =========================================================
    # 统计信息
    # =========================================================
    
    def get_stats(self) -> Dict:
        """
        获取历史池统计信息
        
        输出:
            {
                "total_masks": int,
                "masks_per_turn": Dict[int, int],
                "creation_time": float,
                "pool_size": int
            }
        """
        masks_per_turn = {}
        for entry in self._entries:
            turn = entry.turn
            masks_per_turn[turn] = masks_per_turn.get(turn, 0) + 1
        
        return {
            "total_masks": self.size,
            "masks_per_turn": masks_per_turn,
            "pool_size": self.pool_size,
            "creation_time": time.time() - self._created_at,
            "mask_ids": self.all_mask_ids,
        }
    
    def print_summary(self):
        """打印历史池摘要"""
        stats = self.get_stats()
        print(f"\n[History Pool Summary]")
        print(f"  Total masks: {stats['total_masks']}")
        print(f"  Pool size: {stats['pool_size']}x{stats['pool_size']}")
        print(f"  Mask IDs: {stats['mask_ids']}")
        print(f"  Masks per turn: {stats['masks_per_turn']}")
    
    # =========================================================
    # 描述文本（用于VLM上下文）
    # =========================================================
    
    def get_description_text(self) -> str:
        """
        生成历史池的文本描述
        
        输出: 描述文本，用于VLM的历史上下文
        """
        if not self._entries:
            return "No history."
        
        lines = [f"History pool contains {self.size} masks:"]
        
        for entry in self._entries:
            candidate = self._masks.get(entry.mask_id)
            if candidate:
                lines.append(
                    f"  Mask {entry.mask_id}: {candidate.source.value} "
                    f"(turn {entry.turn}, score: {candidate.score:.3f}, "
                    f"area: {candidate.area}px)"
                )
        
        return "\n".join(lines)
    
    # =========================================================
    # 中间结果保存
    # =========================================================
    
    def save_intermediate(
        self,
        image: np.ndarray,
        turn: int,
        output_dir: str
    ) -> Dict[str, str]:
        """
        保存中间结果
        
        输入:
            image: 原始图片
            turn: 当前轮数
            output_dir: 输出目录
        
        输出:
            {
                "overlay": "path/to/overlay.png",
                "mask_N": "path/to/mask_N.png",
                ...
            }
        """
        os.makedirs(output_dir, exist_ok=True)
        paths = {}
        
        # 保存叠加图
        overlay = self.render_overlay(image)
        overlay_path = os.path.join(output_dir, f"turn_{turn:02d}_overlay.png")
        save_image(overlay, overlay_path)
        paths["overlay"] = overlay_path
        
        # 保存本轮新增遮罩
        new_masks = self.get_masks_by_turn(turn)
        for mid in new_masks:
            mask = self.get_mask_array(mid)
            if mask is not None:
                mask_path = os.path.join(output_dir, f"turn_{turn:02d}_mask_{mid:03d}.png")
                save_image(mask, mask_path)
                paths[f"mask_{mid}"] = mask_path
        
        return paths


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing History Pool...")
    
    # 创建测试图片
    test_image = np.random.randint(0, 255, (768, 1024, 3), dtype=np.uint8)
    
    # 创建测试遮罩
    def create_test_mask(h, w, cx, cy, radius):
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), radius, 255, -1)
        return mask
    
    # 初始化历史池
    pool = HistoryPool(pool_size=384, target_size=(1024, 1024))
    
    # 测试1: 添加遮罩
    print("\n[Test 1] Add masks")
    mask1 = create_test_mask(768, 1024, 512, 384, 100)
    id1 = pool.add_mask(mask1, turn=1, source=MaskSource.POINT_POSITIVE, score=0.95)
    print(f"  ✓ Added mask {id1}")
    
    mask2 = create_test_mask(768, 1024, 300, 300, 80)
    id2 = pool.add_mask(mask2, turn=1, source=MaskSource.POINT_POSITIVE, score=0.88)
    print(f"  ✓ Added mask {id2}")
    
    assert pool.size == 2
    
    # 测试2: 批量添加
    print("\n[Test 2] Batch add")
    masks = [
        create_test_mask(768, 1024, 700, 500, 60),
        create_test_mask(768, 1024, 200, 600, 90),
    ]
    ids = pool.add_masks_batch(masks, turn=2, source=MaskSource.BOX, scores=[0.82, 0.79])
    print(f"  ✓ Added masks {ids}")
    assert pool.size == 4
    
    # 测试3: 渲染叠加图
    print("\n[Test 3] Render overlay")
    overlay = pool.render_overlay(test_image, alpha=0.35)
    assert overlay.shape == (1024, 1024, 3), f"Unexpected shape: {overlay.shape}"
    print(f"  ✓ Overlay shape: {overlay.shape}")
    
    # 测试4: VLM尺寸渲染
    print("\n[Test 4] VLM-sized render")
    vlm_overlay = pool.render_for_vlm(test_image)
    assert vlm_overlay.shape[:2] == (384, 384), f"Unexpected shape: {vlm_overlay.shape}"
    print(f"  ✓ VLM overlay shape: {vlm_overlay.shape}")
    
    # 测试5: 遮罩合并
    print("\n[Test 5] Merge masks")
    merged = pool.merge_masks([id1, id2])
    assert merged is not None
    assert np.sum(merged > 0) > 0, "Merged mask should have positive pixels"
    print(f"  ✓ Merged mask area: {np.sum(merged > 0)} pixels")
    
    # 测试6: 按轮数查询
    print("\n[Test 6] Query by turn")
    turn1_masks = pool.get_masks_by_turn(1)
    turn2_masks = pool.get_masks_by_turn(2)
    assert len(turn1_masks) == 2, f"Expected 2 masks from turn 1, got {len(turn1_masks)}"
    assert len(turn2_masks) == 2, f"Expected 2 masks from turn 2, got {len(turn2_masks)}"
    print(f"  ✓ Turn 1 masks: {turn1_masks}, Turn 2 masks: {turn2_masks}")
    
    # 测试7: 统计信息
    print("\n[Test 7] Statistics")
    stats = pool.get_stats()
    print(f"  Stats: {stats}")
    assert stats["total_masks"] == 4
    
    # 测试8: 描述文本
    print("\n[Test 8] Description text")
    desc = pool.get_description_text()
    print(f"  Description:\n{desc}")
    assert "4 masks" in desc
    
    # 测试9: 获取最佳遮罩
    print("\n[Test 9] Best mask")
    best_id = pool.get_best_mask()
    print(f"  ✓ Best mask ID: {best_id}")
    assert best_id == id1  # 分数最高的
    
    # 打印摘要
    pool.print_summary()
    
    print("\n✅ All tests passed")