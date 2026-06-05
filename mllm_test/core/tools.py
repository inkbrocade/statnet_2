"""
工具执行器
对应论文 Section 3.2: Tool-call based Agent

论文原文：
"The agent interacts with a segmentation tool (SAM2) by issuing 
point, box, and zoom commands in a structured format."

职责：
1. 解析 VLM 的 ToolAction
2. 调用 SAM2 执行分割
3. 将结果存入 HistoryPool
4. 处理缩放操作
5. 生成最终答案
"""
import time
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np
import cv2

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, SAVE_INTERMEDIATE
from models.action import (
    ToolAction, ActionType, PointPrompt, BoxPrompt,
    MaskSource, TurnRecord
)
from clients.sam_client import SAM2Client, SAMResult, MockSAM2Client
from core.history import HistoryPool
from utils.image import (
    resize_image, resize_mask, crop_image, 
    draw_point, draw_box, save_image, compute_mask_bbox
)


# =========================================================
# 工具执行结果
# =========================================================

@dataclass
class ToolResult:
    """工具执行结果"""
    success: bool = False
    """是否成功"""
    
    action_type: ActionType = ActionType.POINT
    """执行的动作类型"""
    
    new_mask_ids: List[int] = field(default_factory=list)
    """新添加的遮罩ID列表"""
    
    masks_added: int = 0
    """本轮添加的遮罩数量"""
    
    sam_time: float = 0.0
    """SAM2处理时间"""
    
    is_terminal: bool = False
    """是否为终止动作"""
    
    selected_mask_ids: List[int] = field(default_factory=list)
    """VLM选择的最终遮罩ID（仅ANSWER动作）"""
    
    error: str = ""
    """错误信息"""
    
    debug_info: Dict[str, Any] = field(default_factory=dict)
    """调试信息"""
    
    # 缩放相关操作结果
    image_modified: bool = False
    """图片是否被修改（缩放后）"""
    
    original_image_backup: Optional[np.ndarray] = None
    """原始图片备份（缩放后）"""


# =========================================================
# 工具执行器
# =========================================================

class ToolExecutor:
    """
    工具执行器
    
    职责：
    - 将 VLM 的动作指令转换为实际的 SAM2 调用
    - 管理图片状态（缩放等）
    - 将结果存入历史池
    """
    
    def __init__(
        self,
        sam_client: SAM2Client,
        history_pool: HistoryPool,
        output_dir: str = OUTPUT_DIR,
        save_intermediate: bool = SAVE_INTERMEDIATE
    ):
        """
        输入:
            sam_client: SAM2客户端实例
            history_pool: 历史池实例
            output_dir: 输出目录
            save_intermediate: 是否保存中间结果
        """
        self.sam = sam_client
        self.history = history_pool
        self.output_dir = output_dir
        self.save_intermediate = save_intermediate
        
        # 图片状态
        self._current_image = None      # 当前工作图片
        self._original_image = None     # 原始图片
        self._image_scale = 1.0         # 当前缩放比例
    
    def set_original_image(self, image: np.ndarray):
        """
        设置原始图片
        
        输入: 原始图片 (BGR格式)
        """
        self._original_image = image.copy()
        self._current_image = image.copy()
        self._image_scale = 1.0
    
    @property
    def current_image(self) -> Optional[np.ndarray]:
        """获取当前工作图片"""
        return self._current_image
    
    @property
    def original_image(self) -> Optional[np.ndarray]:
        """获取原始图片"""
        return self._original_image
    
    @property
    def image_scale(self) -> float:
        """当前缩放比例"""
        return self._image_scale
    
    def execute(
        self,
        action: ToolAction,
        turn: int,
        rgb_image: Optional[np.ndarray] = None
    ) -> ToolResult:
        """
        执行工具动作（主入口）
        
        输入:
            action: VLM解析出的工具动作
            turn: 当前轮数
            rgb_image: RGB格式图片（用于SAM2，可选）
        
        输出:
            ToolResult: 执行结果
        """
        if action.is_terminal():
            return self._execute_answer(action, turn)
        
        elif action.action_type == ActionType.POINT:
            return self._execute_point(action, turn, rgb_image)
        
        elif action.action_type == ActionType.BOX:
            return self._execute_box(action, turn, rgb_image)
        
        elif action.action_type == ActionType.ZOOM:
            return self._execute_zoom(action, turn)
        
        else:
            return ToolResult(
                success=False,
                error=f"Unknown action type: {action.action_type}"
            )
    
    # =========================================================
    # 点提示执行
    # =========================================================
    
    def _execute_point(
        self,
        action: ToolAction,
        turn: int,
        rgb_image: Optional[np.ndarray] = None
    ) -> ToolResult:
        """
        执行点提示分割
        
        输入:
            action: 包含 PointPrompt 列表的动作
            turn: 轮数
            rgb_image: RGB图片（SAM2需要）
        
        输出:
            ToolResult with new_mask_ids
        """
        start_time = time.time()
        
        if not action.prompts:
            return ToolResult(
                success=False,
                action_type=ActionType.POINT,
                error="No point prompts in action"
            )
        
        # 获取用于分割的RGB图片
        seg_image = rgb_image if rgb_image is not None else self._current_image
        if seg_image is None:
            return ToolResult(
                success=False,
                action_type=ActionType.POINT,
                error="No image available for segmentation"
            )
        
        h, w = seg_image.shape[:2]
        
        # 转换坐标为像素值
        action_pixels = action.get_prompts_as_pixels(w, h)
        points = action_pixels["points"]
        point_labels = action_pixels["point_labels"]
        
        if not points:
            return ToolResult(
                success=False,
                action_type=ActionType.POINT,
                error="Failed to convert point coordinates"
            )
        
        # 调用SAM2
        sam_result = self.sam.segment_with_points(
            image=seg_image,
            points=[(int(p[0]), int(p[1])) for p in points],
            point_labels=[int(l) for l in point_labels]
        )
        
        sam_time = time.time() - start_time
        
        if not sam_result.success:
            return ToolResult(
                success=False,
                action_type=ActionType.POINT,
                sam_time=sam_time,
                error=f"SAM2 failed: {sam_result.error}"
            )
        
        # 判断主要是正例还是负例
        positive_count = sum(1 for l in point_labels if l == 1)
        negative_count = len(point_labels) - positive_count
        
        if positive_count > negative_count:
            source = MaskSource.POINT_POSITIVE
        elif negative_count > positive_count:
            source = MaskSource.POINT_NEGATIVE
        else:
            source = MaskSource.POINT_POSITIVE
        
        # 构建来源描述
        points_desc = ", ".join(
            f"({p[0]}, {p[1]}, {'+' if l == 1 else '-'})" 
            for p, l in zip(points, point_labels)
        )
        source_detail = f"point prompts: [{points_desc}]"
        
        # 添加到历史池
        mask_ids = self.history.add_masks_batch(
            masks=sam_result.masks,
            turn=turn,
            source=source,
            source_detail=source_detail,
            scores=sam_result.scores
        )
        
        return ToolResult(
            success=True,
            action_type=ActionType.POINT,
            new_mask_ids=mask_ids,
            masks_added=len(mask_ids),
            sam_time=sam_time,
            debug_info={
                "points": points,
                "point_labels": point_labels,
                "sam_scores": sam_result.scores,
            }
        )
    
    # =========================================================
    # 框提示执行
    # =========================================================
    
    def _execute_box(
        self,
        action: ToolAction,
        turn: int,
        rgb_image: Optional[np.ndarray] = None
    ) -> ToolResult:
        """
        执行框提示分割
        
        输入:
            action: 包含 BoxPrompt 列表的动作
            turn: 轮数
            rgb_image: RGB图片
        
        输出:
            ToolResult with new_mask_ids
        """
        start_time = time.time()
        
        if not action.prompts:
            return ToolResult(
                success=False,
                action_type=ActionType.BOX,
                error="No box prompts in action"
            )
        
        # 获取用于分割的RGB图片
        seg_image = rgb_image if rgb_image is not None else self._current_image
        if seg_image is None:
            return ToolResult(
                success=False,
                action_type=ActionType.BOX,
                error="No image available for segmentation"
            )
        
        h, w = seg_image.shape[:2]
        
        # 转换坐标
        action_pixels = action.get_prompts_as_pixels(w, h)
        boxes = action_pixels["boxes"]
        
        if not boxes:
            return ToolResult(
                success=False,
                action_type=ActionType.BOX,
                error="Failed to convert box coordinates"
            )
        
        # 调用SAM2
        sam_result = self.sam.segment_with_boxes(
            image=seg_image,
            boxes=[tuple(b) for b in boxes]
        )
        
        sam_time = time.time() - start_time
        
        if not sam_result.success:
            return ToolResult(
                success=False,
                action_type=ActionType.BOX,
                sam_time=sam_time,
                error=f"SAM2 failed: {sam_result.error}"
            )
        
        # 来源描述
        boxes_desc = ", ".join(str(b) for b in boxes)
        source_detail = f"box prompts: [{boxes_desc}]"
        
        # 添加到历史池
        mask_ids = self.history.add_masks_batch(
            masks=sam_result.masks,
            turn=turn,
            source=MaskSource.BOX,
            source_detail=source_detail,
            scores=sam_result.scores
        )
        
        return ToolResult(
            success=True,
            action_type=ActionType.BOX,
            new_mask_ids=mask_ids,
            masks_added=len(mask_ids),
            sam_time=sam_time,
            debug_info={
                "boxes": boxes,
                "sam_scores": sam_result.scores,
            }
        )
    
    # =========================================================
    # 缩放执行
    # =========================================================
    
    def _execute_zoom(
        self,
        action: ToolAction,
        turn: int
    ) -> ToolResult:
        """
        执行缩放操作
        
        输入:
            action: 包含 zoom_bbox 和 zoom_scale 的动作
            turn: 轮数
        
        输出:
            ToolResult with image_modified=True
        """
        if action.zoom_bbox is None:
            return ToolResult(
                success=False,
                action_type=ActionType.ZOOM,
                error="No zoom bbox specified"
            )
        
        if self._current_image is None:
            return ToolResult(
                success=False,
                action_type=ActionType.ZOOM,
                error="No image available for zoom"
            )
        
        h, w = self._current_image.shape[:2]
        
        # 转换归一化坐标到像素坐标
        x1 = int(action.zoom_bbox[0] * w / 1000)
        y1 = int(action.zoom_bbox[1] * h / 1000)
        x2 = int(action.zoom_bbox[2] * w / 1000)
        y2 = int(action.zoom_bbox[3] * h / 1000)
        
        # 确保坐标有效
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        
        if x2 - x1 < 10 or y2 - y1 < 10:
            return ToolResult(
                success=False,
                action_type=ActionType.ZOOM,
                error=f"Zoom region too small: ({x1},{y1},{x2},{y2})"
            )
        
        # 备份原始图片
        original_backup = self._original_image.copy()
        current_backup = self._current_image.copy()
        
        # 裁剪并缩放
        cropped = crop_image(self._original_image, (x1, y1, x2, y2))
        
        # 缩放到目标尺寸
        target_size = self.history.target_size
        zoomed = resize_image(cropped, target_size)
        
        # 更新当前图片
        self._current_image = zoomed
        self._image_scale = action.zoom_scale
        
        return ToolResult(
            success=True,
            action_type=ActionType.ZOOM,
            image_modified=True,
            original_image_backup=current_backup,
            debug_info={
                "zoom_bbox": (x1, y1, x2, y2),
                "zoom_scale": action.zoom_scale,
                "original_size": (w, h),
                "zoomed_size": target_size,
            }
        )
    
    # =========================================================
    # 终止动作执行
    # =========================================================
    
    def _execute_answer(
        self,
        action: ToolAction,
        turn: int
    ) -> ToolResult:
        """
        执行终止动作（最终答案）
        
        输入:
            action: 包含 answer_mask_ids 的动作
            turn: 轮数
        
        输出:
            ToolResult with selected_mask_ids
        """
        selected_ids = action.answer_mask_ids
        
        # 如果没有指定ID，尝试使用最佳遮罩
        if not selected_ids:
            best_id = self.history.get_best_mask()
            if best_id is not None:
                selected_ids = [best_id]
            else:
                return ToolResult(
                    success=False,
                    action_type=ActionType.ANSWER,
                    is_terminal=True,
                    error="No masks available to select"
                )
        
        # 验证ID有效
        valid_ids = []
        for mid in selected_ids:
            if self.history.get_mask(mid) is not None:
                valid_ids.append(mid)
            else:
                print(f"  [Warning] Invalid mask_id: {mid}")
        
        if not valid_ids:
            return ToolResult(
                success=False,
                action_type=ActionType.ANSWER,
                is_terminal=True,
                error=f"None of the selected mask_ids are valid: {selected_ids}"
            )
        
        return ToolResult(
            success=True,
            action_type=ActionType.ANSWER,
            is_terminal=True,
            selected_mask_ids=valid_ids,
            debug_info={
                "requested_ids": selected_ids,
                "valid_ids": valid_ids,
            }
        )
    
    # =========================================================
    # 图片状态管理
    # =========================================================
    
    def reset_image(self):
        """重置为原始图片"""
        if self._original_image is not None:
            self._current_image = self._original_image.copy()
            self._image_scale = 1.0
    
    def restore_image(self, image: np.ndarray):
        """恢复到指定图片"""
        self._current_image = image.copy()
    
    def get_visualization_image(
        self,
        image: Optional[np.ndarray] = None,
        prompts: Optional[List] = None
    ) -> np.ndarray:
        """
        获取可视化图片（绘制提示点/框）
        
        输入:
            image: 基础图片
            prompts: 提示列表
        
        输出:
            绘制后的图片
        """
        vis_image = (image or self._current_image or self._original_image)
        if vis_image is None:
            raise ValueError("No image available")
        
        vis_image = vis_image.copy()
        
        if prompts:
            for prompt in prompts:
                if isinstance(prompt, PointPrompt):
                    vis_image = draw_point(
                        vis_image,
                        (prompt.x, prompt.y),
                        color=(0, 255, 0) if prompt.label == 1 else (0, 0, 255),
                        label=prompt.label
                    )
                elif isinstance(prompt, BoxPrompt):
                    vis_image = draw_box(
                        vis_image,
                        (prompt.x1, prompt.y1, prompt.x2, prompt.y2)
                    )
        
        return vis_image