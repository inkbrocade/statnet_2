"""
RSAgent 数据结构定义
对应论文中的动作空间、状态表示、记录结构

论文参考：
- Section 3.2: Action Space (point, box, zoom, answer)
- Section 3.3: Visual Feedback (history pool)
- Section 4: Training (reward design based on IoU)
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum
import json
import time


# =========================================================
# 枚举类型
# =========================================================

class ActionType(Enum):
    """
    工具动作类型
    对应论文 Section 3.2 定义的动作空间
    """
    POINT = "point"       # 点提示：在目标/背景上点击
    BOX = "box"           # 框提示：画边界框围绕目标
    ZOOM = "zoom"         # 缩放：放大某个区域观察细节
    ANSWER = "answer"     # 终止：确认当前分割结果
    
    def __str__(self):
        return self.value


class MaskSource(Enum):
    """遮罩来源"""
    POINT_POSITIVE = "point_positive"   # 正例点生成
    POINT_NEGATIVE = "point_negative"   # 负例点修正
    BOX = "box"                         # 框提示生成
    INITIAL = "initial"                 # 初始遮罩
    MERGED = "merged"                   # 合并生成


# =========================================================
# 工具动作
# =========================================================

@dataclass
class PointPrompt:
    """点提示参数"""
    x: int                      # x 坐标 (0-1000)
    y: int                      # y 坐标 (0-1000)
    label: int                  # 1 = 前景(目标), 0 = 背景(非目标)
    
    def to_pixel(self, width: int, height: int) -> Tuple[int, int, int]:
        """转换为像素坐标"""
        px = int(self.x * width / 1000)
        py = int(self.y * height / 1000)
        return (px, py, self.label)


@dataclass
class BoxPrompt:
    """框提示参数"""
    x1: int                     # 左上角 x (0-1000)
    y1: int                     # 左上角 y (0-1000)
    x2: int                     # 右下角 x (0-1000)
    y2: int                     # 右下角 y (0-1000)
    
    def to_pixel(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """转换为像素坐标"""
        px1 = int(self.x1 * width / 1000)
        py1 = int(self.y1 * height / 1000)
        px2 = int(self.x2 * width / 1000)
        py2 = int(self.y2 * height / 1000)
        return (px1, py1, px2, py2)


@dataclass
class ToolAction:
    """
    工具调用动作
    对应论文中 VLM 输出的 <tool_call> 内容
    """
    action_type: ActionType
    """动作类型"""
    
    prompts: List[Any] = field(default_factory=list)
    """提示列表：PointPrompt 或 BoxPrompt"""
    
    zoom_bbox: Optional[Tuple[int, int, int, int]] = None
    """缩放区域 (仅 ZOOM 动作使用)"""
    
    zoom_scale: float = 2.0
    """缩放倍数 (仅 ZOOM 动作使用)"""
    
    answer_mask_ids: List[int] = field(default_factory=list)
    """最终选择的遮罩 ID 列表 (仅 ANSWER 动作使用)"""
    
    def is_terminal(self) -> bool:
        """是否为终止动作"""
        return self.action_type == ActionType.ANSWER
    
    def get_prompts_as_pixels(self, width: int, height: int) -> Dict:
        """
        将所有提示转换为像素坐标
        返回 SAM 可用的格式
        """
        points = []
        point_labels = []
        boxes = []
        
        for prompt in self.prompts:
            if isinstance(prompt, PointPrompt):
                px, py, label = prompt.to_pixel(width, height)
                points.append([px, py])
                point_labels.append(label)
            elif isinstance(prompt, BoxPrompt):
                boxes.append(list(prompt.to_pixel(width, height)))
        
        return {
            "points": points,
            "point_labels": point_labels,
            "boxes": boxes
        }


# =========================================================
# 候选遮罩
# =========================================================

@dataclass
class MaskCandidate:
    """
    候选遮罩
    对应论文中 SAM2 生成的候选分割结果
    """
    mask_id: int
    """唯一标识符，在历史池中递增"""
    
    mask: Any = None
    """二值遮罩 (numpy array, 0-255)"""
    
    score: float = 0.0
    """SAM2 置信度分数"""
    
    source: MaskSource = MaskSource.POINT_POSITIVE
    """遮罩来源"""
    
    source_detail: str = ""
    """来源详情描述，如 "point at (500, 300)" """
    
    turn_created: int = 0
    """创建该遮罩的轮数"""
    
    iou: float = 0.0
    """与 GT 的 IoU（如果有 GT）"""
    
    selected: bool = False
    """是否被 VLM 选为最终答案"""
    
    @property
    def area(self) -> int:
        """遮罩面积（像素数）"""
        if self.mask is None:
            return 0
        import numpy as np
        return int(np.sum(self.mask > 128))
    
    @property
    def is_empty(self) -> bool:
        """是否为空遮罩"""
        return self.area == 0


# =========================================================
# 历史池条目
# =========================================================

@dataclass
class HistoryEntry:
    """
    历史池条目
    对应论文 Section 3.3 中的 pixel-space memory
    """
    turn: int
    """创建轮数"""
    
    mask_id: int
    """遮罩 ID"""
    
    mask: Any = None
    """二值遮罩 (384x384)"""
    
    overlay: Any = None
    """渲染后的叠加图 (384x384)"""
    
    color: Tuple[int, int, int] = (0, 0, 255)
    """渲染使用的颜色 (BGR)"""
    
    timestamp: float = field(default_factory=time.time)
    """创建时间"""


# =========================================================
# 单轮记录
# =========================================================

@dataclass
class TurnRecord:
    """
    单轮交互记录
    用于报告生成和调试
    """
    turn_number: int
    """轮数 (1-based)"""
    
    # VLM 相关
    vlm_reasoning: str = ""
    """VLM 的推理文本"""
    
    vlm_action: Optional[ToolAction] = None
    """VLM 的工具调用"""
    
    vlm_raw_output: str = ""
    """VLM 原始输出"""
    
    vlm_response_time: float = 0.0
    """VLM 响应时间（秒）"""
    
    vlm_success: bool = True
    """VLM 调用是否成功"""
    
    vlm_error: str = ""
    """VLM 错误信息"""
    
    # SAM 相关
    sam_masks_generated: int = 0
    """SAM 生成的遮罩数量"""
    
    sam_process_time: float = 0.0
    """SAM 处理时间（秒）"""
    
    sam_success: bool = True
    """SAM 调用是否成功"""
    
    sam_error: str = ""
    """SAM 错误信息"""
    
    # 遮罩相关
    new_mask_ids: List[int] = field(default_factory=list)
    """本轮新增的遮罩 ID"""
    
    selected_mask_ids: List[int] = field(default_factory=list)
    """VLM 选择的最终遮罩 ID（仅终止轮）"""
    
    # 文件路径
    overlay_path: str = ""
    """叠加图保存路径"""
    
    mask_paths: List[str] = field(default_factory=list)
    """遮罩保存路径列表"""
    
    # 状态
    is_terminal: bool = False
    """是否为终止轮"""
    
    total_time: float = 0.0
    """本轮总耗时"""
    
    def to_dict(self) -> Dict:
        """转换为字典（用于 JSON 序列化）"""
        return {
            "turn": self.turn_number,
            "vlm": {
                "reasoning": self.vlm_reasoning,
                "action_type": str(self.vlm_action.action_type) if self.vlm_action else None,
                "response_time": round(self.vlm_response_time, 3),
                "success": self.vlm_success,
                "error": self.vlm_error,
            },
            "sam": {
                "masks_generated": self.sam_masks_generated,
                "process_time": round(self.sam_process_time, 3),
                "success": self.sam_success,
                "error": self.sam_error,
            },
            "new_mask_ids": self.new_mask_ids,
            "selected_mask_ids": self.selected_mask_ids,
            "is_terminal": self.is_terminal,
            "total_time": round(self.total_time, 3),
        }


# =========================================================
# 代理状态
# =========================================================

@dataclass
class AgentState:
    """
    代理运行状态
    在循环中持续更新
    """
    # 当前轮数
    current_turn: int = 0
    
    # 当前工作图片（可能被缩放）
    current_image: Any = None
    """当前处理的图片 (numpy array)"""
    
    original_image: Any = None
    """原始图片"""
    
    # 图片尺寸
    original_size: Tuple[int, int] = (0, 0)
    """原始尺寸 (width, height)"""
    
    current_size: Tuple[int, int] = (0, 0)
    """当前尺寸"""
    
    # 历史池
    history_mask_count: int = 0
    """历史池中的遮罩数量"""
    
    # 累积的 VLM 上下文
    conversation_history: List[Dict] = field(default_factory=list)
    """对话历史"""
    
    # 状态标记
    is_terminated: bool = False
    """是否已终止"""
    
    termination_reason: str = ""
    """终止原因：max_turns, answer, error"""
    
    # 统计
    total_vlm_time: float = 0.0
    total_sam_time: float = 0.0
    total_vlm_calls: int = 0
    total_sam_calls: int = 0
    
    def get_history_text(self) -> str:
        """生成历史文本描述"""
        if not self.conversation_history:
            return "No previous interactions."
        
        lines = []
        for entry in self.conversation_history[-3:]:  # 最近3轮
            turn = entry.get("turn", "?")
            action = entry.get("action", "unknown")
            lines.append(f"Turn {turn}: {action}")
        
        return "\n".join(lines)


# =========================================================
# 工作流结果
# =========================================================

@dataclass
class WorkflowResult:
    """
    完整工作流结果
    最终输出
    """
    # 基本信息
    task: str = ""
    """分割任务描述"""
    
    image_path: str = ""
    """原始图片路径"""
    
    success: bool = False
    """是否成功完成"""
    
    # 轮次信息
    total_turns: int = 0
    """总轮数"""
    
    turn_records: List[TurnRecord] = field(default_factory=list)
    """每轮详细记录"""
    
    # 最终结果
    final_mask: Any = None
    """最终遮罩 (numpy array)"""
    
    final_overlay: Any = None
    """最终叠加图"""
    
    final_mask_ids: List[int] = field(default_factory=list)
    """最终选择的遮罩 ID"""
    
    # 统计
    total_time: float = 0.0
    """总耗时（秒）"""
    
    vlm_total_time: float = 0.0
    vlm_avg_time: float = 0.0
    vlm_call_count: int = 0
    
    sam_total_time: float = 0.0
    sam_avg_time: float = 0.0
    sam_call_count: int = 0
    
    # 文件路径
    output_dir: str = ""
    report_path: str = ""
    final_mask_path: str = ""
    final_overlay_path: str = ""
    
    # 错误
    error: str = ""
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "task": self.task,
            "image_path": self.image_path,
            "success": self.success,
            "total_turns": self.total_turns,
            "total_time": round(self.total_time, 3),
            "vlm_stats": {
                "total_time": round(self.vlm_total_time, 3),
                "avg_time": round(self.vlm_avg_time, 3),
                "call_count": self.vlm_call_count,
            },
            "sam_stats": {
                "total_time": round(self.sam_total_time, 3),
                "avg_time": round(self.sam_avg_time, 3),
                "call_count": self.sam_call_count,
            },
            "final_mask_ids": self.final_mask_ids,
            "turns": [r.to_dict() for r in self.turn_records],
            "error": self.error,
        }
    
    def save_report(self, path: str):
        """保存报告为 JSON"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, default=str)


# =========================================================
# 辅助函数
# =========================================================

def create_point_action(points: List[Tuple[int, int, int]]) -> ToolAction:
    """
    创建点提示动作
    
    Args:
        points: [(x, y, label), ...] 坐标范围 0-1000
    
    Returns:
        ToolAction
    """
    prompts = [PointPrompt(x=p[0], y=p[1], label=p[2]) for p in points]
    return ToolAction(
        action_type=ActionType.POINT,
        prompts=prompts
    )


def create_box_action(boxes: List[Tuple[int, int, int, int]]) -> ToolAction:
    """
    创建框提示动作
    
    Args:
        boxes: [(x1, y1, x2, y2), ...] 坐标范围 0-1000
    
    Returns:
        ToolAction
    """
    prompts = [BoxPrompt(x1=b[0], y1=b[1], x2=b[2], y2=b[3]) for b in boxes]
    return ToolAction(
        action_type=ActionType.BOX,
        prompts=prompts
    )


def create_answer_action(mask_ids: List[int]) -> ToolAction:
    """
    创建终止动作
    
    Args:
        mask_ids: 选择的遮罩 ID 列表
    
    Returns:
        ToolAction
    """
    return ToolAction(
        action_type=ActionType.ANSWER,
        answer_mask_ids=mask_ids
    )


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing models/action.py...")
    
    # 测试 ToolAction
    action = create_point_action([(500, 500, 1), (300, 300, 0)])
    print(f"Point action: {action.action_type}")
    print(f"Prompts: {action.prompts}")
    
    # 测试像素转换
    pixels = action.get_prompts_as_pixels(1024, 1024)
    print(f"Pixel coords: {pixels}")
    
    # 测试 BoxAction
    box_action = create_box_action([(100, 100, 500, 500)])
    print(f"Box action: {box_action.action_type}")
    
    # 测试 AnswerAction
    answer = create_answer_action([0, 2])
    print(f"Answer action: {answer.action_type}, mask_ids: {answer.answer_mask_ids}")
    print(f"Is terminal: {answer.is_terminal()}")
    
    # 测试 TurnRecord
    record = TurnRecord(
        turn_number=1,
        vlm_reasoning="The mask is missing the left arm.",
        vlm_action=action,
        vlm_response_time=8.5,
        new_mask_ids=[3, 4, 5],
    )
    print(f"\nTurnRecord dict:\n{json.dumps(record.to_dict(), indent=2)}")
    
    print("\n✅ All tests passed")