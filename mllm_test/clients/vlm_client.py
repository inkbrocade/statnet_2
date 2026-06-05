"""
VLM (Vision Language Model) 客户端
通过 OpenRouter API 调用多模态视觉语言模型

论文参考：
- Section 3.1: VLM as decision-making agent
- Section 3.2: Action space and tool calls
- 输出格式：<reasoning> + <tool_call> XML标签
"""
import time
import json
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, VLM_MODEL
from utils.api import make_request, parse_json_robust, extract_tag_content
from models.action import ToolAction, ActionType, PointPrompt, BoxPrompt


# =========================================================
# 提示词模板（对应论文 Section 3.1）
# =========================================================

SYSTEM_PROMPT = """You are an expert interactive image segmentation agent.

Your task is to iteratively refine a segmentation mask by providing tool calls.

## Available Tools

### 1. point
Click on the image to add positive or negative prompts.
- Positive (label=1): Click on the TARGET region that is NOT covered by the mask
- Negative (label=0): Click on the BACKGROUND region that is wrongly covered by the mask
- Parameters: (x, y, label) where x,y in range [0, 1000]

### 2. box  
Draw a bounding box around a region.
- Use when a large area is missing or wrongly included
- Parameters: (x1, y1, x2, y2) where all values in range [0, 1000]

### 3. zoom
Zoom into a specific region for detailed inspection.
- Parameters: (x1, y1, x2, y2, scale) area to zoom and scale factor

### 4. answer
Confirm that the current segmentation mask is acceptable.
- Parameters: list of mask_ids to combine as final answer

## Output Format (STRICT)

You MUST output XML tags exactly as follows:

<reasoning>
Your analysis of the current segmentation mask.
- What is correctly covered?
- What regions are missing?
- What regions are wrongly included?
- What action should be taken next?
</reasoning>

<tool_call>
{"tool": "point", "params": {"points": [[x, y, label], ...]}}
</tool_call>

OR

<tool_call>
{"tool": "box", "params": {"boxes": [[x1, y1, x2, y2], ...]}}
</tool_call>

OR

<tool_call>
{"tool": "answer", "params": {"mask_ids": [0, 2]}}
</tool_call>

## Coordinate System
- Range: 0 to 1000 for all coordinates
- Origin: (0, 0) is top-left corner
- x increases to the right
- y increases downward

## Evaluation Criteria
- Completeness: Is the entire target covered?
- Accuracy: Is only the target covered?  
- Boundary precision: Are the boundaries accurate?

## Decision Rules
1. If mask covers > 95% of target with minimal errors → use "answer"
2. If missing regions → use "point" with label=1 on missing area
3. If over-segmentation → use "point" with label=0 on wrong area
4. If large errors → use "box" to indicate correct region
5. When uncertain → use "point" to add targeted prompts

IMPORTANT: Output ONLY the <reasoning> and <tool_call> tags. No other text.
"""


# =========================================================
# 数据结构
# =========================================================

@dataclass
class VLMResult:
    """VLM 调用结果"""
    success: bool = False
    """是否成功"""
    
    reasoning: str = ""
    """VLM的推理文本"""
    
    action: Optional[ToolAction] = None
    """解析后的工具动作"""
    
    is_terminal: bool = False
    """是否为终止动作（answer）"""
    
    raw_output: str = ""
    """VLM原始输出"""
    
    response_time: float = 0.0
    """响应时间（秒）"""
    
    error: str = ""
    """错误信息"""
    
    token_usage: Dict[str, int] = field(default_factory=dict)
    """token使用量"""


@dataclass
class VLMStats:
    """VLM 统计信息"""
    total_calls: int = 0
    total_time: float = 0.0
    success_count: int = 0
    fail_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    
    @property
    def avg_time(self) -> float:
        return self.total_time / max(self.total_calls, 1)
    
    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.total_calls, 1)


# =========================================================
# VLM 客户端
# =========================================================

class VLMClient:
    """
    VLM API 客户端
    
    职责：
    1. 构建多模态请求（图片+文本提示）
    2. 调用 OpenRouter API
    3. 解析 <reasoning> 和 <tool_call> 输出
    4. 转换为 ToolAction 对象（包含 PointPrompt/BoxPrompt）
    """
    
    def __init__(
        self,
        api_key: str = OPENROUTER_API_KEY,
        base_url: str = OPENROUTER_BASE_URL,
        model: str = VLM_MODEL
    ):
        """
        输入:
            api_key: OpenRouter API密钥
            base_url: API地址
            model: 模型名称
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.stats = VLMStats()
    
    def evaluate(
        self,
        image_b64: str,
        task: str,
        turn: int,
        history_text: str = "",
        system_prompt: str = SYSTEM_PROMPT
    ) -> VLMResult:
        """
        评估当前遮罩状态并决定下一步动作
        
        输入:
            image_b64: 当前视觉观察（base64编码的叠加图）
            task: 分割任务描述（如"segment the dog"）
            turn: 当前轮数（1-based）
            history_text: 历史交互描述
            system_prompt: 系统提示词（可覆盖默认）
        
        输出:
            VLMResult: 包含推理文本和解析后的动作
        """
        self.stats.total_calls += 1
        start_time = time.time()
        
        # 构建用户提示
        user_content = self._build_user_content(image_b64, task, turn, history_text)
        
        # 构建请求 payload
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.1,
            "max_tokens": 1000
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # 发送请求
        result = make_request(self.base_url, payload, headers, timeout=120)
        elapsed = time.time() - start_time
        
        if not result["success"]:
            self.stats.fail_count += 1
            return VLMResult(
                success=False,
                error=result["error"],
                response_time=elapsed
            )
        
        # 提取响应内容
        try:
            response_data = result["data"]
            content = response_data["choices"][0]["message"]["content"]
            usage = response_data.get("usage", {})
        except (KeyError, IndexError) as e:
            self.stats.fail_count += 1
            return VLMResult(
                success=False,
                error=f"Response format error: {e}",
                response_time=elapsed
            )
        
        # 更新统计
        self.stats.total_time += result["response_time"]
        self.stats.total_prompt_tokens += usage.get("prompt_tokens", 0)
        self.stats.total_completion_tokens += usage.get("completion_tokens", 0)
        
        # 解析输出
        reasoning = extract_tag_content(content, "reasoning")
        tool_call_str = extract_tag_content(content, "tool_call")
        
        # 解析 tool_call JSON
        action = self._parse_tool_call(tool_call_str)
        
        if action is None and tool_call_str:
            # 解析失败但有tool_call内容
            self.stats.fail_count += 1
            return VLMResult(
                success=False,
                reasoning=reasoning,
                raw_output=content,
                error="Failed to parse tool_call JSON",
                response_time=elapsed,
                token_usage={
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)
                }
            )
        
        # 找不到有效的action
        if action is None:
            self.stats.fail_count += 1
            return VLMResult(
                success=False,
                reasoning=reasoning,
                raw_output=content,
                error="No valid tool_call found in response",
                response_time=elapsed
            )
        
        self.stats.success_count += 1
        
        return VLMResult(
            success=True,
            reasoning=reasoning or content,
            action=action,
            is_terminal=action.is_terminal(),
            raw_output=content,
            response_time=elapsed,
            token_usage={
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0)
            }
        )
    
    def _build_user_content(
        self,
        image_b64: str,
        task: str,
        turn: int,
        history_text: str
    ) -> List[Dict]:
        """
        构建多模态用户消息内容
        
        输入: 图片base64 + 任务描述 + 轮数 + 历史
        输出: OpenRouter 多模态消息格式
        """
        text = f"Task: {task}\n\nTurn: {turn}\n\n"
        
        if history_text:
            text += f"History:\n{history_text}\n\n"
        
        text += "Current observation (image with overlay masks):\n"
        text += "Evaluate the mask quality and decide the next action.\n"
        text += "Output <reasoning> and <tool_call> tags."
        
        return [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image_b64}",
                    "detail": "high"
                }
            },
            {
                "type": "text",
                "text": text
            }
        ]
    
    def _parse_tool_call(self, tool_call_str: str) -> Optional[ToolAction]:
        """
        解析 tool_call JSON 字符串为 ToolAction
        
        输入: tool_call 标签内的JSON字符串
        输出: ToolAction 对象（包含 PointPrompt/BoxPrompt），解析失败返回None
        
        支持的JSON格式:
        {"tool": "point", "params": {"points": [[x, y, label], ...]}}
        {"tool": "box", "params": {"boxes": [[x1, y1, x2, y2], ...]}}
        {"tool": "zoom", "params": {"bbox": [x1,y1,x2,y2], "scale": 2.0}}
        {"tool": "answer", "params": {"mask_ids": [0, 2, ...]}}
        """
        if not tool_call_str:
            return None
        
        # 鲁棒JSON解析
        data = parse_json_robust(tool_call_str)
        
        if data is None:
            return None
        
        # 提取工具类型和参数
        tool_type = data.get("tool", "").lower()
        params = data.get("params", {})
        
        # 构建 ToolAction
        if tool_type == "point":
            return self._parse_point_action(params)
        
        elif tool_type == "box":
            return self._parse_box_action(params)
        
        elif tool_type == "zoom":
            return self._parse_zoom_action(params)
        
        elif tool_type == "answer":
            return self._parse_answer_action(params)
        
        return None
    
    def _parse_point_action(self, params: Dict) -> Optional[ToolAction]:
        """
        解析点提示动作 - 返回 PointPrompt 对象（修正版）
        
        输入:
            params: {"points": [[x, y, label], ...] 或 [[x, y], ...]}
        
        输出:
            ToolAction(action_type=POINT, prompts=[PointPrompt, ...])
        """
        points = params.get("points", [])
        if not points:
            return None
        
        prompts = []
        for point_data in points:
            if len(point_data) >= 3:
                # 完整格式: [x, y, label]
                prompts.append(PointPrompt(
                    x=int(point_data[0]),
                    y=int(point_data[1]),
                    label=int(point_data[2])
                ))
            elif len(point_data) == 2:
                # 简写格式: [x, y]，默认为正例点
                prompts.append(PointPrompt(
                    x=int(point_data[0]),
                    y=int(point_data[1]),
                    label=1
                ))
        
        if not prompts:
            return None
        
        return ToolAction(
            action_type=ActionType.POINT,
            prompts=prompts
        )
    
    def _parse_box_action(self, params: Dict) -> Optional[ToolAction]:
        """
        解析框提示动作 - 返回 BoxPrompt 对象（修正版）
        
        输入:
            params: {"boxes": [[x1, y1, x2, y2], ...]} 或 {"bbox": [x1, y1, x2, y2]}
        
        输出:
            ToolAction(action_type=BOX, prompts=[BoxPrompt, ...])
        """
        boxes = params.get("boxes", [])
        
        if not boxes:
            # 尝试直接解析bbox字段
            bbox = params.get("bbox", [])
            if bbox and len(bbox) >= 4:
                boxes = [bbox]
            else:
                return None
        
        prompts = []
        for box_data in boxes:
            if len(box_data) >= 4:
                prompts.append(BoxPrompt(
                    x1=int(box_data[0]),
                    y1=int(box_data[1]),
                    x2=int(box_data[2]),
                    y2=int(box_data[3])
                ))
        
        if not prompts:
            return None
        
        return ToolAction(
            action_type=ActionType.BOX,
            prompts=prompts
        )
    
    def _parse_zoom_action(self, params: Dict) -> Optional[ToolAction]:
        """
        解析缩放动作
        
        输入:
            params: {"bbox": [x1, y1, x2, y2], "scale": 2.0}
        
        输出:
            ToolAction(action_type=ZOOM, zoom_bbox=..., zoom_scale=...)
        """
        bbox = params.get("bbox", [])
        if len(bbox) < 4:
            return None
        
        return ToolAction(
            action_type=ActionType.ZOOM,
            zoom_bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
            zoom_scale=float(params.get("scale", 2.0))
        )
    
    def _parse_answer_action(self, params: Dict) -> ToolAction:
        """
        解析终止动作
        
        输入:
            params: {"mask_ids": [0, 2, ...]}
        
        输出:
            ToolAction(action_type=ANSWER, answer_mask_ids=[0, 2, ...])
        """
        mask_ids = params.get("mask_ids", [])
        
        return ToolAction(
            action_type=ActionType.ANSWER,
            answer_mask_ids=[int(mid) for mid in mask_ids]
        )
    
    def get_stats(self) -> Dict:
        """
        获取统计信息
        
        输出:
            {
                "total_calls": int,
                "success_count": int,
                "fail_count": int,
                "success_rate": float,
                "avg_time": float,
                "total_prompt_tokens": int,
                "total_completion_tokens": int
            }
        """
        return {
            "total_calls": self.stats.total_calls,
            "success_count": self.stats.success_count,
            "fail_count": self.stats.fail_count,
            "success_rate": self.stats.success_rate,
            "avg_time": self.stats.avg_time,
            "total_prompt_tokens": self.stats.total_prompt_tokens,
            "total_completion_tokens": self.stats.total_completion_tokens,
        }
    
    def print_stats(self):
        """打印统计信息到控制台"""
        stats = self.get_stats()
        print(f"\n[VLM Stats]")
        print(f"  Total calls: {stats['total_calls']}")
        print(f"  Success: {stats['success_count']}")
        print(f"  Failed: {stats['fail_count']}")
        print(f"  Success rate: {stats['success_rate']:.1%}")
        print(f"  Avg response time: {stats['avg_time']:.2f}s")
        print(f"  Prompt tokens: {stats['total_prompt_tokens']}")
        print(f"  Completion tokens: {stats['total_completion_tokens']}")


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing VLM Client...")
    
    client = VLMClient(api_key="test-key")
    
    # 测试 tool_call 解析
    test_cases = [
        (
            '{"tool": "point", "params": {"points": [[500, 500, 1], [300, 300, 0]]}}',
            ActionType.POINT,
            2  # 期望2个PointPrompt
        ),
        (
            '{"tool": "point", "params": {"points": [[500, 500]]}}',
            ActionType.POINT,
            1  # 简写格式，只有[x, y]
        ),
        (
            '{"tool": "box", "params": {"boxes": [[100, 100, 500, 500]]}}',
            ActionType.BOX,
            1
        ),
        (
            '{"tool": "box", "params": {"bbox": [50, 50, 200, 200]}}',
            ActionType.BOX,
            1
        ),
        (
            '{"tool": "answer", "params": {"mask_ids": [0, 2]}}',
            ActionType.ANSWER,
            None
        ),
    ]
    
    for json_str, expected_type, expected_count in test_cases:
        action = client._parse_tool_call(json_str)
        assert action is not None, f"Failed to parse: {json_str}"
        assert action.action_type == expected_type, f"Type mismatch: {action.action_type} != {expected_type}"
        
        if expected_count is not None:
            assert len(action.prompts) == expected_count, f"Prompt count mismatch: {len(action.prompts)} != {expected_count}"
        
        print(f"  ✓ Parsed {expected_type.value}: {json_str[:60]}...")
    
    # 验证 PointPrompt 对象有 to_pixel 方法
    action = client._parse_tool_call('{"tool": "point", "params": {"points": [[500, 500, 1]]}}')
    assert action is not None
    assert isinstance(action.prompts[0], PointPrompt), f"Expected PointPrompt, got {type(action.prompts[0])}"
    pixels = action.prompts[0].to_pixel(1024, 1024)
    assert len(pixels) == 3, f"Expected (x, y, label), got {pixels}"
    print(f"  ✓ PointPrompt.to_pixel() works: {pixels}")
    
    # 验证 BoxPrompt 对象有 to_pixel 方法
    action = client._parse_tool_call('{"tool": "box", "params": {"boxes": [[100, 100, 500, 500]]}}')
    assert action is not None
    assert isinstance(action.prompts[0], BoxPrompt), f"Expected BoxPrompt, got {type(action.prompts[0])}"
    pixels = action.prompts[0].to_pixel(1024, 1024)
    assert len(pixels) == 4, f"Expected (x1, y1, x2, y2), got {pixels}"
    print(f"  ✓ BoxPrompt.to_pixel() works: {pixels}")
    
    # 验证 get_prompts_as_pixels() 方法
    action = client._parse_tool_call('{"tool": "point", "params": {"points": [[500, 500, 1]]}}')
    result = action.get_prompts_as_pixels(1024, 1024)
    assert len(result["points"]) == 1, f"Expected 1 point, got {len(result['points'])}"
    assert result["point_labels"] == [1], f"Expected [1], got {result['point_labels']}"
    print(f"  ✓ get_prompts_as_pixels() for point: {result}")
    
    action = client._parse_tool_call('{"tool": "box", "params": {"boxes": [[100, 100, 500, 500]]}}')
    result = action.get_prompts_as_pixels(1024, 1024)
    assert len(result["boxes"]) == 1, f"Expected 1 box, got {len(result['boxes'])}"
    print(f"  ✓ get_prompts_as_pixels() for box: {result}")
    
    print("\n✅ All tests passed")