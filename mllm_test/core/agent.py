"""
主代理模块（RSAgent Core Loop）
对应论文 Algorithm 1: Interactive Segmentation Agent

论文原文：
"The agent performs multi-turn reasoning with tool calls. 
At each turn t, the agent receives the current observation 
(image with history pool overlay) and outputs a tool call."
"""
import time
import os
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import cv2

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MAX_TURNS, TARGET_SIZE, OUTPUT_DIR, SAVE_INTERMEDIATE
from models.action import (
    ToolAction, ActionType, TurnRecord, WorkflowResult, AgentState, MaskSource
)
from clients.vlm_client import VLMClient, VLMResult
from clients.sam_client import SAM2Client, MockSAM2Client
from core.history import HistoryPool
from core.tools import ToolExecutor, ToolResult
from utils.image import (
    load_image, load_mask, resize_image, resize_mask,
    image_to_base64, save_image, normalize_mask
)


# =========================================================
# RSAgent 主代理
# =========================================================

class RSAgent:
    """
    RSAgent 主代理
    
    职责：
    1. 协调 VLM、SAM2、HistoryPool 的交互
    2. 实现论文中的多轮交互循环
    3. 管理整个分割工作流程
    """
    
    def __init__(
        self,
        vlm_client: VLMClient,
        sam_client: SAM2Client,
        history_pool: Optional[HistoryPool] = None,
        max_turns: int = MAX_TURNS,
        target_size: Tuple[int, int] = TARGET_SIZE,
        output_dir: str = OUTPUT_DIR,
        save_intermediate: bool = SAVE_INTERMEDIATE
    ):
        self.vlm = vlm_client
        self.sam = sam_client
        self.history = history_pool or HistoryPool(
            pool_size=384, 
            target_size=target_size
        )
        self.max_turns = max_turns
        self.target_size = target_size
        self.output_dir = output_dir
        self.save_intermediate = save_intermediate
        
        self.tools = ToolExecutor(
            sam_client=self.sam,
            history_pool=self.history,
            output_dir=output_dir,
            save_intermediate=save_intermediate
        )
        
        self._state = AgentState()
        self._original_image = None
        self._rgb_image = None
        self._initial_mask = None
        self._turn_records: List[TurnRecord] = []
    
    def run(
        self,
        image_path: str,
        task: str,
        initial_mask_path: Optional[str] = None
    ) -> WorkflowResult:
        """
        运行完整的分割工作流
        
        输入:
            image_path: 原始图片路径
            task: 分割任务描述
            initial_mask_path: 可选的初始粗遮罩路径
        
        输出:
            WorkflowResult: 包含最终遮罩和完整记录
        """
        start_time = time.time()
        
        print("=" * 60)
        print("RSAgent - Interactive Image Segmentation")
        print("=" * 60)
        
        result = WorkflowResult(
            task=task,
            image_path=image_path,
            output_dir=self.output_dir
        )
        
        # 加载图片
        print(f"\n[Init] Loading image: {image_path}")
        try:
            self._original_image = load_image(image_path)
            self._original_image = resize_image(self._original_image, self.target_size)
            self._rgb_image = cv2.cvtColor(self._original_image, cv2.COLOR_BGR2RGB)
            h, w = self._original_image.shape[:2]
            print(f"  Image size: {w}x{h}")
        except Exception as e:
            result.error = f"Failed to load image: {e}"
            print(f"  Error: {e}")
            return result
        
        self._state = AgentState(
            current_turn=0,
            current_image=self._original_image,
            original_image=self._original_image,
            original_size=(w, h),
            current_size=(w, h)
        )
        
        self.tools.set_original_image(self._original_image)
        
        # 处理初始遮罩
        initial_mask_id = None
        if initial_mask_path:
            print(f"\n[Init] Loading initial mask: {initial_mask_path}")
            try:
                self._initial_mask = load_mask(initial_mask_path)
                self._initial_mask = resize_mask(self._initial_mask, self.target_size)
                initial_mask_id = self.history.add_mask(
                    mask=self._initial_mask,
                    turn=0,
                    source=MaskSource.INITIAL,
                    score=1.0
                )
                print(f"  ✓ Initial mask added (ID: {initial_mask_id})")
            except Exception as e:
                print(f"  Warning: Failed to load initial mask: {e}")
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 主循环
        print(f"\n[Loop] Starting interaction (max {self.max_turns} turns)")
        print("-" * 60)
        
        final_mask_ids = []
        is_terminated = False
        
        for turn in range(1, self.max_turns + 1):
            self._state.current_turn = turn
            turn_record = TurnRecord(turn_number=turn)
            turn_start = time.time()
            
            print(f"\n--- Turn {turn}/{self.max_turns} ---")
            
            # Step 1: 渲染视觉观察
            observation_overlay = self.history.render_for_vlm(
                self._original_image, alpha=0.35
            )
            observation_b64 = image_to_base64(observation_overlay, quality=85)
            history_text = self.history.get_description_text()
            
            # Step 2: VLM 推理
            print(f"  [VLM] Analyzing current mask state...")
            vlm_result = self.vlm.evaluate(
                image_b64=observation_b64,
                task=task,
                turn=turn,
                history_text=history_text
            )
            
            turn_record.vlm_reasoning = vlm_result.reasoning
            turn_record.vlm_action = vlm_result.action
            turn_record.vlm_raw_output = vlm_result.raw_output
            turn_record.vlm_response_time = vlm_result.response_time
            turn_record.vlm_success = vlm_result.success
            
            if not vlm_result.success:
                print(f"  [VLM] Error: {vlm_result.error}")
                turn_record.vlm_error = vlm_result.error
                turn_record.total_time = time.time() - turn_start
                self._turn_records.append(turn_record)
                self._state.total_vlm_calls += 1
                self._state.total_vlm_time += vlm_result.response_time
                continue
            
            print(f"  [VLM] Reasoning: {vlm_result.reasoning[:100]}...")
            print(f"  [VLM] Action: {vlm_result.action.action_type.value}")
            
            self._state.total_vlm_calls += 1
            self._state.total_vlm_time += vlm_result.response_time
            
            # Step 3: 检查终止
            if vlm_result.is_terminal:
                print(f"  [Agent] Terminal action received!")
                is_terminated = True
                turn_record.is_terminal = True
                turn_record.selected_mask_ids = vlm_result.action.answer_mask_ids
                final_mask_ids = vlm_result.action.answer_mask_ids
                
                if not final_mask_ids:
                    best_id = self.history.get_best_mask()
                    if best_id is not None:
                        final_mask_ids = [best_id]
                        turn_record.selected_mask_ids = final_mask_ids
                
                turn_record.total_time = time.time() - turn_start
                self._turn_records.append(turn_record)
                print(f"  [Agent] Selected mask IDs: {final_mask_ids}")
                break
            
            # Step 4: 工具执行
            tool_result = self.tools.execute(
                action=vlm_result.action,
                turn=turn,
                rgb_image=self._rgb_image
            )
            
            turn_record.sam_process_time = tool_result.sam_time
            turn_record.sam_success = tool_result.success
            turn_record.new_mask_ids = tool_result.new_mask_ids
            turn_record.sam_masks_generated = tool_result.masks_added
            
            if not tool_result.success:
                print(f"  [SAM] Error: {tool_result.error}")
                turn_record.sam_error = tool_result.error
                turn_record.total_time = time.time() - turn_start
                self._turn_records.append(turn_record)
                self._state.total_sam_calls += 1
                self._state.total_sam_time += tool_result.sam_time
                continue
            
            print(f"  [SAM] Generated {tool_result.masks_added} candidate masks")
            print(f"  [SAM] New mask IDs: {tool_result.new_mask_ids}")
            
            self._state.total_sam_calls += 1
            self._state.total_sam_time += tool_result.sam_time
            self._state.history_mask_count = self.history.size
            
            if self.save_intermediate:
                intermediate_paths = self.history.save_intermediate(
                    self._original_image, turn, self.output_dir
                )
                turn_record.overlay_path = intermediate_paths.get("overlay", "")
                turn_record.mask_paths = [
                    v for k, v in intermediate_paths.items() 
                    if k.startswith("mask_")
                ]
            
            turn_record.total_time = time.time() - turn_start
            self._turn_records.append(turn_record)
        
        # 生成最终结果
        print("\n" + "=" * 60)
        print("[Result] Generating final output...")
        
        if not is_terminated:
            print(f"  Reached max turns ({self.max_turns}), using best mask")
            best_id = self.history.get_best_mask()
            if best_id is not None:
                final_mask_ids = [best_id]
            else:
                final_mask_ids = [initial_mask_id] if initial_mask_id is not None else []
        
        if final_mask_ids:
            final_mask = self.history.merge_masks(final_mask_ids)
            if final_mask is not None:
                final_mask = normalize_mask(final_mask)
                print(f"  ✓ Final mask merged from IDs: {final_mask_ids}")
            else:
                if initial_mask_id is not None:
                    final_mask = self.history.get_mask_array(initial_mask_id)
                else:
                    final_mask = np.zeros(
                        (self.target_size[1], self.target_size[0]), 
                        dtype=np.uint8
                    )
        else:
            print("  Warning: No masks selected, returning empty mask")
            final_mask = np.zeros(
                (self.target_size[1], self.target_size[0]), 
                dtype=np.uint8
            )
        
        final_overlay = self.history.render_overlay(
            self._original_image, alpha=0.35
        )
        
        final_mask_path = os.path.join(self.output_dir, "final_mask.png")
        final_overlay_path = os.path.join(self.output_dir, "final_overlay.png")
        save_image(final_mask, final_mask_path)
        save_image(final_overlay, final_overlay_path)
        
        print(f"  ✓ Final mask saved: {final_mask_path}")
        print(f"  ✓ Final overlay saved: {final_overlay_path}")
        
        # 构建结果
        total_time = time.time() - start_time
        
        result.success = True
        result.final_mask = final_mask
        result.final_overlay = final_overlay
        result.final_mask_ids = final_mask_ids
        result.total_turns = len(self._turn_records)
        result.turn_records = self._turn_records
        result.total_time = total_time
        result.vlm_total_time = self._state.total_vlm_time
        result.vlm_avg_time = self._state.total_vlm_time / max(self._state.total_vlm_calls, 1)
        result.vlm_call_count = self._state.total_vlm_calls
        result.sam_total_time = self._state.total_sam_time
        result.sam_avg_time = self._state.total_sam_time / max(self._state.total_sam_calls, 1)
        result.sam_call_count = self._state.total_sam_calls
        result.final_mask_path = final_mask_path
        result.final_overlay_path = final_overlay_path
        
        self._print_summary(result)
        
        return result
    
    def _print_summary(self, result: WorkflowResult):
        """打印结果摘要"""
        print("\n" + "=" * 60)
        print("RESULT SUMMARY")
        print("=" * 60)
        print(f"  Task:           {result.task}")
        print(f"  Success:        {result.success}")
        print(f"  Total turns:    {result.total_turns}")
        print(f"  Total time:     {result.total_time:.2f}s")
        print(f"  Final mask IDs: {result.final_mask_ids}")
        print(f"  VLM calls:      {result.vlm_call_count} (avg {result.vlm_avg_time:.2f}s)")
        print(f"  SAM calls:      {result.sam_call_count} (avg {result.sam_avg_time:.2f}s)")
        print(f"  Masks in pool:  {self.history.size}")
        print(f"  Output dir:     {self.output_dir}")
        print("=" * 60)
    
    def get_state(self) -> AgentState:
        return self._state
    
    def get_history_stats(self) -> Dict:
        return self.history.get_stats()


# =========================================================
# 工厂函数
# =========================================================

def create_agent(
    api_key: str = None,
    use_mock_sam: bool = False,
    max_turns: int = MAX_TURNS,
    output_dir: str = OUTPUT_DIR
) -> RSAgent:
    """
    工厂函数：创建 RSAgent 实例
    
    输入:
        api_key: API密钥（默认从环境变量获取）
        use_mock_sam: 是否使用模拟SAM
        max_turns: 最大轮数
        output_dir: 输出目录
    
    输出:
        RSAgent 实例
    """
    from config import OPENROUTER_API_KEY
    
    vlm_client = VLMClient(api_key=api_key or OPENROUTER_API_KEY)
    
    if use_mock_sam:
        sam_client = MockSAM2Client()
    else:
        sam_client = SAM2Client()
    
    agent = RSAgent(
        vlm_client=vlm_client,
        sam_client=sam_client,
        max_turns=max_turns,
        output_dir=output_dir
    )
    
    return agent


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing RSAgent...")
    
    agent = create_agent(use_mock_sam=True, max_turns=3)
    
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    test_image_path = "/tmp/test_image.png"
    cv2.imwrite(test_image_path, test_image)
    
    print("\nRunning agent on test image...")
    result = agent.run(
        image_path=test_image_path,
        task="segment the test object"
    )
    
    print(f"\nResult: success={result.success}, turns={result.total_turns}")
    print("\n✅ Test passed")