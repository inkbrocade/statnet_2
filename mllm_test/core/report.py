"""
报告生成器模块
负责生成结构化的测试报告和可视化结果

输出格式:
- report.json: 结构化JSON报告
- summary.txt: 文本摘要
- visualization.png: 可视化对比图
"""
import json
import os
import time
from typing import Dict, List, Optional, Any
from datetime import datetime

import numpy as np
import cv2

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR
from models.action import WorkflowResult, TurnRecord


# =========================================================
# 报告生成器
# =========================================================

class ReportGenerator:
    """
    报告生成器
    
    职责：
    1. 生成结构化JSON报告
    2. 生成可视化图片（流程图、对比图）
    3. 生成文本摘要
    4. 记录性能统计
    """
    
    def __init__(self, output_dir: str = OUTPUT_DIR):
        """
        输入:
            output_dir: 报告输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate(self, result: WorkflowResult) -> Dict[str, str]:
        """
        生成完整报告
        
        输入: WorkflowResult
        输出: {"json": path, "txt": path, "visualization": path}
        """
        paths = {}
        
        # JSON报告
        json_path = os.path.join(self.output_dir, "report.json")
        self._generate_json(result, json_path)
        paths["json"] = json_path
        
        # 文本摘要
        txt_path = os.path.join(self.output_dir, "summary.txt")
        self._generate_text_summary(result, txt_path)
        paths["txt"] = txt_path
        
        # 可视化
        if result.final_mask is not None:
            vis_path = self._generate_visualization(result)
            if vis_path:
                paths["visualization"] = vis_path
        
        return paths
    
    def _generate_json(self, result: WorkflowResult, path: str):
        """
        生成JSON格式报告
        
        结构:
        {
            "metadata": {...},
            "task": {...},
            "result": {...},
            "statistics": {...},
            "turns": [...]
        }
        """
        report = {
            "metadata": {
                "version": "1.0.0",
                "generated_at": datetime.now().isoformat(),
                "tool": "RSAgent",
            },
            "task": {
                "description": result.task,
                "image_path": result.image_path,
                "image_exists": os.path.exists(result.image_path) if result.image_path else False,
            },
            "result": {
                "success": result.success,
                "total_turns": result.total_turns,
                "total_time_seconds": round(result.total_time, 3),
                "final_mask_ids": result.final_mask_ids,
                "final_mask_path": result.final_mask_path,
                "final_overlay_path": result.final_overlay_path,
                "error": result.error,
            },
            "statistics": {
                "vlm": {
                    "total_calls": result.vlm_call_count,
                    "total_time": round(result.vlm_total_time, 3),
                    "avg_time": round(result.vlm_avg_time, 3),
                },
                "sam": {
                    "total_calls": result.sam_call_count,
                    "total_time": round(result.sam_total_time, 3),
                    "avg_time": round(result.sam_avg_time, 3),
                },
            },
            "turns": []
        }
        
        # 每轮记录
        for turn in result.turn_records:
            turn_data = {
                "turn": turn.turn_number,
                "vlm": {
                    "reasoning": turn.vlm_reasoning[:500] if turn.vlm_reasoning else "",
                    "action_type": str(turn.vlm_action.action_type) if turn.vlm_action else None,
                    "response_time": round(turn.vlm_response_time, 3),
                    "success": turn.vlm_success,
                    "error": turn.vlm_error,
                },
                "sam": {
                    "masks_generated": turn.sam_masks_generated,
                    "process_time": round(turn.sam_process_time, 3),
                    "success": turn.sam_success,
                    "error": turn.sam_error,
                },
                "new_mask_ids": turn.new_mask_ids,
                "selected_mask_ids": turn.selected_mask_ids,
                "is_terminal": turn.is_terminal,
                "total_time": round(turn.total_time, 3),
                "overlay_path": turn.overlay_path,
                "mask_paths": turn.mask_paths,
            }
            report["turns"].append(turn_data)
        
        # 保存
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"  [Report] JSON saved: {path}")
    
    def _generate_text_summary(self, result: WorkflowResult, path: str):
        """
        生成文本格式摘要
        
        包含:
        - 任务概述
        - 结果统计
        - 轮次详情
        - 性能指标
        """
        lines = []
        lines.append("=" * 70)
        lines.append("RSAgent Report")
        lines.append("=" * 70)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        # 任务概述
        lines.append("## Task")
        lines.append(f"  Description: {result.task}")
        lines.append(f"  Image path:  {result.image_path}")
        lines.append("")
        
        # 结果统计
        lines.append("## Result")
        lines.append(f"  Success:     {result.success}")
        lines.append(f"  Total turns: {result.total_turns}")
        lines.append(f"  Total time:  {result.total_time:.2f}s")
        lines.append(f"  Final mask:  IDs={result.final_mask_ids}")
        
        if result.error:
            lines.append(f"  Error:       {result.error}")
        lines.append("")
        
        # 性能统计
        lines.append("## Statistics")
        lines.append(f"  VLM calls:   {result.vlm_call_count}")
        lines.append(f"  VLM time:    {result.vlm_total_time:.2f}s (avg: {result.vlm_avg_time:.2f}s)")
        lines.append(f"  SAM calls:   {result.sam_call_count}")
        lines.append(f"  SAM time:    {result.sam_total_time:.2f}s (avg: {result.sam_avg_time:.2f}s)")
        lines.append("")
        
        # 轮次详情
        lines.append("## Turn Details")
        for turn in result.turn_records:
            lines.append(f"  Turn {turn.turn_number}:")
            lines.append(f"    VLM action:  {turn.vlm_action.action_type.value if turn.vlm_action else 'None'}")
            lines.append(f"    Reasoning:   {turn.vlm_reasoning[:100]}..." if len(turn.vlm_reasoning) > 100 else f"    Reasoning:   {turn.vlm_reasoning}")
            lines.append(f"    New masks:   {turn.new_mask_ids}")
            lines.append(f"    SAM time:    {turn.sam_process_time:.3f}s")
            lines.append(f"    VLM time:    {turn.vlm_response_time:.3f}s")
            
            if turn.is_terminal:
                lines.append(f"    TERMINAL - Selected: {turn.selected_mask_ids}")
            lines.append("")
        
        # 输出文件
        lines.append("## Output Files")
        lines.append(f"  Report (JSON):  {os.path.join(self.output_dir, 'report.json')}")
        lines.append(f"  Final mask:     {result.final_mask_path}")
        lines.append(f"  Final overlay:  {result.final_overlay_path}")
        lines.append(f"  Output dir:     {self.output_dir}")
        lines.append("")
        lines.append("=" * 70)
        lines.append("End of Report")
        lines.append("=" * 70)
        
        # 保存
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        
        print(f"  [Report] Text summary saved: {path}")
    
    def _generate_visualization(self, result: WorkflowResult) -> Optional[str]:
        """
        生成可视化图片（2x2布局）
        
        布局:
        +------------------+------------------+
        |  Original Image  |  Final Mask      |
        +------------------+------------------+
        |  Final Overlay   |  Turn History    |
        +------------------+------------------+
        
        输出: 图片路径
        """
        if result.final_mask is None:
            return None
        
        try:
            cell_h, cell_w = 480, 640
            
            # 加载原图
            if result.image_path and os.path.exists(result.image_path):
                orig_img = cv2.imread(result.image_path)
                orig_img = cv2.resize(orig_img, (cell_w, cell_h))
            else:
                orig_img = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            
            # 最终遮罩（转为3通道）
            mask_img = cv2.cvtColor(result.final_mask, cv2.COLOR_GRAY2BGR)
            mask_img = cv2.resize(mask_img, (cell_w, cell_h))
            
            # 最终叠加图
            if result.final_overlay_path and os.path.exists(result.final_overlay_path):
                overlay_img = cv2.imread(result.final_overlay_path)
                overlay_img = cv2.resize(overlay_img, (cell_w, cell_h))
            else:
                overlay_img = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            
            # 轮次历史图
            history_img = self._create_turn_history_image(result, cell_w, cell_h)
            
            # 添加标签
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            color = (255, 255, 255)
            thickness = 2
            
            cv2.putText(orig_img, "Original Image", (10, 30), font, font_scale, color, thickness)
            cv2.putText(mask_img, "Final Mask", (10, 30), font, font_scale, color, thickness)
            cv2.putText(overlay_img, "Final Overlay", (10, 30), font, font_scale, color, thickness)
            cv2.putText(history_img, "Turn History", (10, 30), font, font_scale, color, thickness)
            
            # 合并为2x2网格
            top_row = np.hstack([orig_img, mask_img])
            bottom_row = np.hstack([overlay_img, history_img])
            grid = np.vstack([top_row, bottom_row])
            
            # 添加边框
            cv2.rectangle(grid, (0, 0), (grid.shape[1]-1, grid.shape[0]-1), (100, 100, 100), 3)
            cv2.line(grid, (cell_w, 0), (cell_w, grid.shape[0]), (100, 100, 100), 2)
            cv2.line(grid, (0, cell_h), (grid.shape[1], cell_h), (100, 100, 100), 2)
            
            # 添加标题
            title_h = 40
            title_bar = np.zeros((title_h, grid.shape[1], 3), dtype=np.uint8)
            title = f"RSAgent Result: {result.task}"
            cv2.putText(title_bar, title, (20, 28), font, 0.8, (0, 200, 0), 2)
            
            final_img = np.vstack([title_bar, grid])
            
            # 保存
            vis_path = os.path.join(self.output_dir, "visualization.png")
            cv2.imwrite(vis_path, final_img)
            
            print(f"  [Report] Visualization saved: {vis_path}")
            return vis_path
            
        except Exception as e:
            print(f"  [Report] Visualization failed: {e}")
            return None
    
    def _create_turn_history_image(
        self, 
        result: WorkflowResult, 
        width: int, 
        height: int
    ) -> np.ndarray:
        """
        创建轮次历史可视化（折线图）
        
        显示每轮的时间消耗变化
        """
        img = np.zeros((height, width, 3), dtype=np.uint8)
        
        if not result.turn_records:
            return img
        
        # 绘图区域
        margin = 50
        plot_x = margin
        plot_y = margin
        plot_w = width - 2 * margin
        plot_h = height - 2 * margin
        
        # 绘制坐标轴
        cv2.line(img, (plot_x, plot_y + plot_h), (plot_x + plot_w, plot_y + plot_h), (200, 200, 200), 1)
        cv2.line(img, (plot_x, plot_y), (plot_x, plot_y + plot_h), (200, 200, 200), 1)
        
        # 获取数据
        turns = [t.turn_number for t in result.turn_records]
        vlm_times = [t.vlm_response_time for t in result.turn_records]
        sam_times = [t.sam_process_time for t in result.turn_records]
        
        if not turns:
            return img
        
        # 归一化
        max_time = max(max(vlm_times, default=1), max(sam_times, default=1), 1)
        max_turn = max(turns)
        
        # 绘制VLM时间（绿色线）
        if len(turns) > 1:
            for i in range(len(turns) - 1):
                x1 = plot_x + int(turns[i] / max_turn * plot_w)
                y1 = plot_y + plot_h - int(vlm_times[i] / max_time * plot_h)
                x2 = plot_x + int(turns[i+1] / max_turn * plot_w)
                y2 = plot_y + plot_h - int(vlm_times[i+1] / max_time * plot_h)
                cv2.line(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        
        # 绘制SAM时间（蓝色线）
        if len(turns) > 1:
            for i in range(len(turns) - 1):
                x1 = plot_x + int(turns[i] / max_turn * plot_w)
                y1 = plot_y + plot_h - int(sam_times[i] / max_time * plot_h)
                x2 = plot_x + int(turns[i+1] / max_turn * plot_w)
                y2 = plot_y + plot_h - int(sam_times[i+1] / max_time * plot_h)
                cv2.line(img, (x1, y1), (x2, y2), (200, 0, 0), 2)
        
        # 图例
        cv2.putText(img, "VLM time", (plot_x + 10, plot_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
        cv2.putText(img, "SAM time", (plot_x + 10, plot_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0), 1)
        
        return img


# =========================================================
# 控制台报告工具
# =========================================================

class ConsoleReporter:
    """
    实时控制台报告器
    在代理运行时逐轮输出进度
    """
    
    @staticmethod
    def print_turn_start(turn: int, max_turns: int):
        """打印轮次开始"""
        print(f"\n{'='*60}")
        print(f"Turn {turn}/{max_turns}")
        print("-" * 60)
    
    @staticmethod
    def print_vlm_result(turn: int, reasoning: str, action_type: str, time: float):
        """打印VLM结果"""
        print(f"  [VLM] Action: {action_type}")
        reasoning_short = reasoning[:150] + "..." if len(reasoning) > 150 else reasoning
        print(f"  [VLM] Reasoning: {reasoning_short}")
        print(f"  [VLM] Time: {time:.2f}s")
    
    @staticmethod
    def print_sam_result(turn: int, masks_count: int, time: float, success: bool):
        """打印SAM结果"""
        status = "✓" if success else "✗"
        print(f"  [{status}] SAM: {masks_count} masks generated ({time:.3f}s)")
    
    @staticmethod
    def print_history_pool_stats(history_pool):
        """打印历史池统计"""
        stats = history_pool.get_stats()
        print(f"  [History] Total masks: {stats['total_masks']}")
        print(f"  [History] Pool size: {stats['pool_size']}x{stats['pool_size']}")
    
    @staticmethod
    def print_error(context: str, error: str):
        """打印错误信息"""
        print(f"  [ERROR] {context}: {error}")
    
    @staticmethod
    def print_summary(result: WorkflowResult):
        """打印最终摘要"""
        print("\n" + "=" * 60)
        print("RESULT SUMMARY")
        print("=" * 60)
        
        if result.success:
            print(f"  ✓ Task completed successfully")
        else:
            print(f"  ✗ Task failed: {result.error}")
        
        print(f"  Turns: {result.total_turns}")
        print(f"  Time: {result.total_time:.2f}s")
        print(f"  Final masks: {result.final_mask_ids}")
        print(f"  Output: {result.output_dir}")
        
        print("=" * 60)


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing Report Generator...")
    
    from models.action import WorkflowResult, TurnRecord, ToolAction, ActionType
    
    # 创建模拟结果
    result = WorkflowResult(
        task="segment the dog",
        image_path="./test.jpg",
        success=True,
        total_turns=3,
        total_time=45.2,
        final_mask_ids=[0, 2],
        output_dir="./output",
        vlm_call_count=3,
        vlm_total_time=30.0,
        vlm_avg_time=10.0,
        sam_call_count=2,
        sam_total_time=15.0,
        sam_avg_time=7.5,
    )
    
    # 添加模拟轮次记录
    result.turn_records = [
        TurnRecord(
            turn_number=1,
            vlm_reasoning="The mask is missing the left leg. Need to add a positive point.",
            vlm_action=ToolAction(action_type=ActionType.POINT),
            vlm_response_time=12.5,
            vlm_success=True,
            sam_masks_generated=1,
            sam_process_time=5.2,
            sam_success=True,
            new_mask_ids=[0],
            total_time=17.7,
        ),
        TurnRecord(
            turn_number=2,
            vlm_reasoning="There is over-segmentation on the right side. Need to add negative point.",
            vlm_action=ToolAction(action_type=ActionType.POINT),
            vlm_response_time=9.8,
            vlm_success=True,
            sam_masks_generated=1,
            sam_process_time=4.1,
            sam_success=True,
            new_mask_ids=[1],
            total_time=13.9,
        ),
        TurnRecord(
            turn_number=3,
            vlm_reasoning="The mask is now good. Accepting the result.",
            vlm_action=ToolAction(action_type=ActionType.ANSWER),
            vlm_response_time=7.7,
            vlm_success=True,
            sam_masks_generated=0,
            sam_process_time=0.0,
            sam_success=True,
            is_terminal=True,
            selected_mask_ids=[0, 2],
            total_time=7.7,
        ),
    ]
    
    # 创建报告生成器
    generator = ReportGenerator(output_dir="./output")
    
    # 测试1: JSON报告
    print("\n[Test 1] Generate JSON report")
    paths = generator.generate(result)
    assert "json" in paths
    assert os.path.exists(paths["json"])
    print(f"  ✓ JSON report saved: {paths['json']}")
    
    # 测试2: 文本摘要
    print("\n[Test 2] Generate text summary")
    assert "txt" in paths
    assert os.path.exists(paths["txt"])
    print(f"  ✓ Text summary saved: {paths['txt']}")
    
    # 测试3: 控制台报告器
    print("\n[Test 3] Console reporter")
    reporter = ConsoleReporter()
    reporter.print_summary(result)
    print("  ✓ Console reporter works")
    
    print("\n✅ All tests passed")