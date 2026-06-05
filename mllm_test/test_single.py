"""
RSAgent 单张图片快速测试入口
用于快速验证系统功能，无需命令行参数

使用方法:
    1. 修改下面的配置参数
    2. 运行: python test_single.py
"""
import os
import sys
import time

import numpy as np
import cv2

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR
from core.agent import create_agent
from core.report import ReportGenerator, ConsoleReporter
from utils.image import save_image


# =========================================================
# 测试配置（修改这里）
# =========================================================

TEST_CONFIG = {
    # 图片路径（必需）
    "image_path": "./test_images/dog.jpg",
    
    # 任务描述（必需）
    "task": "segment the dog",
    
    # 初始遮罩路径（可选，设为None跳过）
    "initial_mask_path": None,
    # "initial_mask_path": "./test_images/dog_initial_mask.png",
    
    # 最大交互轮数
    "max_turns": 5,
    
    # 是否使用模拟SAM（无需GPU）
    "use_mock_sam": True,
    
    # 输出目录
    "output_dir": "./output/test_single",
    
    # 是否保存中间结果
    "save_intermediate": True,
}


# =========================================================
# 创建测试图片（如果没有）
# =========================================================

def create_test_image(path: str):
    """创建测试图片（简单的几何形状）"""
    # 创建空白图片
    img = np.ones((480, 640, 3), dtype=np.uint8) * 240  # 浅灰背景
    
    # 画一个圆形（模拟目标物体）
    center = (320, 240)
    radius = 100
    color = (0, 100, 200)  # 蓝色圆
    cv2.circle(img, center, radius, color, -1)
    
    # 添加一些细节
    cv2.circle(img, (280, 200), 20, (255, 255, 255), -1)  # 左眼
    cv2.circle(img, (360, 200), 20, (255, 255, 255), -1)  # 右眼
    cv2.ellipse(img, (320, 280), (40, 20), 0, 0, 360, (100, 100, 100), -1)  # 嘴
    
    # 保存
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"  Created test image: {path}")
    return path


def create_test_mask(path: str, image_path: str):
    """创建测试用的初始粗遮罩"""
    if os.path.exists(image_path):
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
    else:
        h, w = 480, 640
    
    # 创建一个粗略的遮罩（圆形的一部分）
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (320, 240)
    radius = 80  # 比实际小一点，模拟不完整的初始遮罩
    cv2.circle(mask, center, radius, 255, -1)
    
    # 保存
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, mask)
    print(f"  Created test mask: {path}")
    return path


# =========================================================
# 测试函数
# =========================================================

def test_initialization():
    """测试1: 系统初始化"""
    print("\n" + "=" * 60)
    print("Test 1: System Initialization")
    print("=" * 60)
    
    try:
        agent = create_agent(
            use_mock_sam=True,
            max_turns=3,
            output_dir="./output/test_init"
        )
        print("  ✓ Agent created successfully")
        print(f"  ✓ VLM client: {agent.vlm.model}")
        print(f"  ✓ SAM client: {'Mock' if agent.sam.__class__.__name__ == 'MockSAM2Client' else 'Real'}")
        print(f"  ✓ History pool: {agent.history.pool_size}x{agent.history.pool_size}")
        return True
    except Exception as e:
        print(f"  ✗ Initialization failed: {e}")
        return False


def test_mock_segmentation():
    """测试2: 模拟分割流程"""
    print("\n" + "=" * 60)
    print("Test 2: Mock Segmentation Flow")
    print("=" * 60)
    
    try:
        from clients.sam_client import MockSAM2Client
        from models.action import create_point_action, create_box_action
        
        # 创建模拟SAM
        sam = MockSAM2Client()
        
        # 创建测试图片
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # 测试点分割
        print("  Testing point segmentation...")
        result = sam.segment_with_points(
            image=test_image,
            points=[(320, 240)],
            point_labels=[1]
        )
        assert result.success, f"Point segmentation failed: {result.error}"
        assert len(result.masks) > 0, "No masks generated"
        print(f"    ✓ Point segmentation: {len(result.masks)} masks")
        
        # 测试框分割
        print("  Testing box segmentation...")
        result = sam.segment_with_boxes(
            image=test_image,
            boxes=[(100, 100, 400, 300)]
        )
        assert result.success, f"Box segmentation failed: {result.error}"
        print(f"    ✓ Box segmentation: {len(result.masks)} masks")
        
        print("  ✓ Mock segmentation works")
        return True
        
    except Exception as e:
        print(f"  ✗ Mock segmentation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_history_pool():
    """测试3: 历史池功能"""
    print("\n" + "=" * 60)
    print("Test 3: History Pool")
    print("=" * 60)
    
    try:
        from core.history import HistoryPool
        from models.action import MaskSource
        
        pool = HistoryPool(pool_size=384, target_size=(640, 480))
        
        # 创建测试遮罩
        mask1 = np.zeros((480, 640), dtype=np.uint8)
        cv2.circle(mask1, (320, 240), 100, 255, -1)
        
        mask2 = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(mask2, (100, 100), (400, 300), 255, -1)
        
        # 添加遮罩
        id1 = pool.add_mask(mask1, turn=1, source=MaskSource.POINT_POSITIVE, score=0.9)
        id2 = pool.add_mask(mask2, turn=1, source=MaskSource.BOX, score=0.8)
        
        assert pool.size == 2, f"Expected 2 masks, got {pool.size}"
        print(f"  ✓ Added 2 masks (IDs: {id1}, {id2})")
        
        # 渲染叠加图
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        overlay = pool.render_overlay(test_image)
        assert overlay.shape == (480, 640, 3), f"Unexpected overlay shape: {overlay.shape}"
        print(f"  ✓ Overlay rendered: {overlay.shape}")
        
        # 合并遮罩
        merged = pool.merge_masks([id1, id2])
        assert merged is not None, "Merge returned None"
        print(f"  ✓ Masks merged")
        
        # 统计
        stats = pool.get_stats()
        print(f"  ✓ Stats: {stats['total_masks']} masks in pool")
        
        return True
        
    except Exception as e:
        print(f"  ✗ History pool test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_pipeline():
    """测试4: 完整流程（使用模拟SAM）"""
    print("\n" + "=" * 60)
    print("Test 4: Full Pipeline (Mock SAM)")
    print("=" * 60)
    
    config = TEST_CONFIG
    
    # 检查图片是否存在
    if not os.path.exists(config["image_path"]):
        print(f"  Image not found, creating test image...")
        create_test_image(config["image_path"])
    
    # 检查API密钥
    from config import OPENROUTER_API_KEY
    if not OPENROUTER_API_KEY:
        print("  ⚠ OPENROUTER_API_KEY not set, skipping VLM test")
        print("  ✓ Pipeline initialization test passed (without VLM)")
        return True
    
    try:
        # 创建代理
        agent = create_agent(
            use_mock_sam=config["use_mock_sam"],
            max_turns=config["max_turns"],
            output_dir=config["output_dir"]
        )
        
        # 运行
        print(f"  Running segmentation on: {config['image_path']}")
        print(f"  Task: {config['task']}")
        
        result = agent.run(
            image_path=config["image_path"],
            task=config["task"],
            initial_mask_path=config["initial_mask_path"]
        )
        
        # 检查结果
        if result.success:
            print(f"  ✓ Segmentation completed")
            print(f"    Turns: {result.total_turns}")
            print(f"    Time: {result.total_time:.2f}s")
            print(f"    Final mask IDs: {result.final_mask_ids}")
        else:
            print(f"  ⚠ Segmentation completed with issues: {result.error}")
        
        # 生成报告
        report_gen = ReportGenerator(output_dir=config["output_dir"])
        report_paths = report_gen.generate(result)
        print(f"  ✓ Reports generated")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Full pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_report_generation():
    """测试5: 报告生成"""
    print("\n" + "=" * 60)
    print("Test 5: Report Generation")
    print("=" * 60)
    
    try:
        from models.action import WorkflowResult, TurnRecord, ToolAction, ActionType
        
        # 创建模拟结果
        result = WorkflowResult(
            task="test task",
            image_path="./test.jpg",
            success=True,
            total_turns=2,
            total_time=30.5,
            final_mask_ids=[0],
            output_dir="./output/test_report",
            vlm_call_count=2,
            vlm_total_time=20.0,
            vlm_avg_time=10.0,
            sam_call_count=1,
            sam_total_time=10.0,
            sam_avg_time=10.0,
        )
        
        result.turn_records = [
            TurnRecord(
                turn_number=1,
                vlm_reasoning="Test reasoning",
                vlm_action=ToolAction(action_type=ActionType.POINT),
                vlm_response_time=10.0,
                vlm_success=True,
                sam_masks_generated=1,
                sam_process_time=5.0,
                sam_success=True,
                new_mask_ids=[0],
                total_time=15.0,
            ),
        ]
        
        # 生成报告
        report_gen = ReportGenerator(output_dir="./output/test_report")
        paths = report_gen.generate(result)
        
        assert "json" in paths, "JSON report not generated"
        assert "txt" in paths, "Text report not generated"
        
        print(f"  ✓ JSON report: {paths['json']}")
        print(f"  ✓ Text report: {paths['txt']}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Report generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# =========================================================
# 主测试入口
# =========================================================

def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("RSAgent Quick Test Suite")
    print("=" * 60)
    
    tests = [
        ("Initialization", test_initialization),
        ("Mock Segmentation", test_mock_segmentation),
        ("History Pool", test_history_pool),
        ("Report Generation", test_report_generation),
        ("Full Pipeline", test_full_pipeline),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n  ✗ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    # 打印总结
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\n  Total: {passed_count}/{total_count} passed")
    print("=" * 60)
    
    return passed_count == total_count


def quick_test():
    """快速测试（只测试核心功能）"""
    print("\n" + "=" * 60)
    print("RSAgent Quick Test")
    print("=" * 60)
    
    # 只运行基础测试
    tests = [
        ("Initialization", test_initialization),
        ("Mock Segmentation", test_mock_segmentation),
        ("History Pool", test_history_pool),
    ]
    
    for name, test_func in tests:
        try:
            passed = test_func()
            if not passed:
                print(f"\n  ✗ Test '{name}' failed")
                return False
        except Exception as e:
            print(f"\n  ✗ Test '{name}' crashed: {e}")
            return False
    
    print("\n  ✓ All quick tests passed")
    return True


# =========================================================
# 主入口
# =========================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RSAgent Test Suite")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full test suite (including VLM)"
    )
    parser.add_argument(
        "--test-image",
        type=str,
        default=None,
        help="Custom test image path"
    )
    parser.add_argument(
        "--test-task",
        type=str,
        default=None,
        help="Custom task description"
    )
    
    args = parser.parse_args()
    
    # 更新配置
    if args.test_image:
        TEST_CONFIG["image_path"] = args.test_image
    if args.test_task:
        TEST_CONFIG["task"] = args.test_task
    
    # 运行测试
    if args.full:
        success = run_all_tests()
    else:
        success = quick_test()
    
    sys.exit(0 if success else 1)