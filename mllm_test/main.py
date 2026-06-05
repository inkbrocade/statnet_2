"""
RSAgent 主入口
完整的交互式图像分割系统

使用方法:
    python main.py --image path/to/image.jpg --task "segment the dog"
    python main.py --image path/to/image.jpg --task "segment the car" --max-turns 8
    python main.py --image path/to/image.jpg --task "segment the person" --use-mock-sam
"""
import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (
    OPENROUTER_API_KEY, VLM_MODEL,
    MAX_TURNS, TARGET_SIZE, OUTPUT_DIR
)
from core.agent import RSAgent, create_agent
from core.report import ReportGenerator, ConsoleReporter
from utils.image import load_image, save_image


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="RSAgent - Interactive Image Segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --image dog.jpg --task "segment the dog"
  python main.py --image car.jpg --task "segment the red car" --max-turns 10
  python main.py --image person.jpg --task "segment the person" --use-mock-sam
  python main.py --image test.jpg --task "segment the object" --initial-mask mask.png
        """
    )
    
    parser.add_argument("--image", "-i", type=str, required=True, help="输入图片路径")
    parser.add_argument("--task", "-t", type=str, required=True, help="分割任务描述")
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS, help=f"最大轮数 (默认: {MAX_TURNS})")
    parser.add_argument("--output-dir", "-o", type=str, default=None, help="输出目录")
    parser.add_argument("--initial-mask", type=str, default=None, help="初始遮罩路径")
    parser.add_argument("--use-mock-sam", action="store_true", help="使用模拟SAM")
    parser.add_argument("--api-key", type=str, default=None, help="API密钥")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    
    return parser.parse_args()


def validate_inputs(args) -> bool:
    """验证输入参数"""
    if not os.path.exists(args.image):
        print(f"[Error] Image not found: {args.image}")
        return False
    
    if args.initial_mask and not os.path.exists(args.initial_mask):
        print(f"[Error] Mask not found: {args.initial_mask}")
        return False
    
    api_key = args.api_key or OPENROUTER_API_KEY
    if not api_key:
        print("[Error] API key not provided")
        print("  Set OPENROUTER_API_KEY or use --api-key")
        return False
    
    return True


def generate_output_dir(image_path: str, task: str) -> str:
    """生成输出目录名称"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    task_short = "_".join(task.lower().split()[:3])
    return os.path.join(OUTPUT_DIR, f"{image_name}_{task_short}_{timestamp}")


def print_banner():
    """打印启动横幅"""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║   RSAgent - Interactive Image Segmentation Agent          ║
    ║                                                          ║
    ║   Paper: Reasoning-enabled Segmentation Agent             ║
    ║   with VLM + SAM2 Multi-turn Interaction                 ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """)


def main():
    """主函数"""
    args = parse_args()
    print_banner()
    
    if not validate_inputs(args):
        sys.exit(1)
    
    output_dir = args.output_dir or generate_output_dir(args.image, args.task)
    os.makedirs(output_dir, exist_ok=True)
    
    print("Configuration:")
    print(f"  Image:      {args.image}")
    print(f"  Task:       {args.task}")
    print(f"  Max turns:  {args.max_turns}")
    print(f"  Output:     {output_dir}")
    print(f"  Mock SAM:   {args.use_mock_sam}")
    print()
    
    # 创建代理
    print("[Setup] Initializing RSAgent...")
    try:
        agent = create_agent(
            api_key=args.api_key,
            use_mock_sam=args.use_mock_sam,
            max_turns=args.max_turns,
            output_dir=output_dir
        )
        print("  ✓ Agent initialized\n")
    except Exception as e:
        print(f"[Error] Failed to initialize: {e}")
        sys.exit(1)
    
    # 运行分割
    print("[Run] Starting segmentation...")
    print("-" * 60)
    
    start_time = time.time()
    
    try:
        result = agent.run(
            image_path=args.image,
            task=args.task,
            initial_mask_path=args.initial_mask
        )
    except KeyboardInterrupt:
        print("\n[Interrupted] User cancelled")
        sys.exit(0)
    except Exception as e:
        print(f"\n[Error] Segmentation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 生成报告
    print("\n[Report] Generating reports...")
    try:
        report_gen = ReportGenerator(output_dir=output_dir)
        report_paths = report_gen.generate(result)
        print(f"  ✓ Reports saved to: {output_dir}")
    except Exception as e:
        print(f"  [Warning] Report generation failed: {e}")
    
    # 打印摘要
    ConsoleReporter.print_summary(result)
    
    total_time = time.time() - start_time
    print(f"\n  Total execution time: {total_time:.2f}s")
    print(f"  Output directory: {output_dir}")
    
    return result


if __name__ == "__main__":
    main() 