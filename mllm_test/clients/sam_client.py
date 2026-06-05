"""
SAM2 (Segment Anything Model 2) 客户端
支持本地SAM2模型和模拟模式

论文参考：
- Section 3.2: SAM2 as segmentation tool
- SAM2生成候选遮罩，由VLM选择
"""
import time
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field

import numpy as np
import cv2

from config import SAM2_CHECKPOINT, SAM2_MODEL_CFG, SAM_DEVICE


# =========================================================
# 数据结构
# =========================================================

@dataclass
class SAMResult:
    """SAM2 分割结果"""
    success: bool = False
    """是否成功"""
    
    masks: List[np.ndarray] = field(default_factory=list)
    """候选遮罩列表（SAM2通常返回3个）"""
    
    scores: List[float] = field(default_factory=list)
    """每个遮罩的置信度分数"""
    
    process_time: float = 0.0
    """处理时间（秒）"""
    
    error: str = ""
    """错误信息"""
    
    @property
    def best_mask_idx(self) -> int:
        """返回最高分数遮罩的索引"""
        if not self.scores:
            return 0
        return int(np.argmax(self.scores))
    
    @property
    def best_mask(self) -> Optional[np.ndarray]:
        """返回最佳遮罩"""
        if not self.masks:
            return None
        return self.masks[self.best_mask_idx]
    
    @property
    def best_score(self) -> float:
        """返回最高分数"""
        if not self.scores:
            return 0.0
        return float(self.scores[self.best_mask_idx])


@dataclass
class SAMStats:
    """SAM2 统计信息"""
    total_calls: int = 0
    total_time: float = 0.0
    success_count: int = 0
    fail_count: int = 0
    total_masks_generated: int = 0
    
    @property
    def avg_time(self) -> float:
        return self.total_time / max(self.total_calls, 1)
    
    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.total_calls, 1)


# =========================================================
# SAM2 客户端
# =========================================================

class SAM2Client:
    """
    SAM2 本地模型客户端
    
    职责：
    1. 加载SAM2模型
    2. 提供点/框提示分割接口
    3. 返回候选遮罩列表
    """
    
    def __init__(
        self,
        checkpoint: str = SAM2_CHECKPOINT,
        device: str = SAM_DEVICE
    ):
        """
        输入:
            checkpoint: SAM2模型权重路径
            device: 运行设备 ('cuda', 'cpu', 'mps')
        """
        self.checkpoint = checkpoint
        self.device = device
        self.predictor = None
        self.model = None
        self.stats = SAMStats()
        self._loaded = False
        self._last_image = None  # 缓存最后设置的图片
    
    def load_model(self) -> bool:
        """
        加载SAM2模型（按需加载）
        
        输出: True=成功, False=失败
        """
        if self._loaded:
            return True
        
        try:
            import torch
            from sam2.build_sam import build_sam2
            
            print(f"[SAM2] Loading model from {self.checkpoint}")
            print(f"[SAM2] Device: {self.device}")
            
            # 检查设备
            if self.device == "cuda" and not torch.cuda.is_available():
                print("[SAM2] CUDA not available, falling back to CPU")
                self.device = "cpu"
            
            # 构建模型
            self.model = build_sam2(
                config_file=SAM2_MODEL_CFG,
                ckpt_path=self.checkpoint,
                device=self.device
            )
            
            # 创建预测器
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self.predictor = SAM2ImagePredictor(self.model)
            
            self._loaded = True
            print(f"[SAM2] Model loaded successfully")
            return True
            
        except ImportError as e:
            print(f"[SAM2] Import error: {e}")
            print("[SAM2] Install: pip install git+https://github.com/facebookresearch/segment-anything-2")
            return False
            
        except FileNotFoundError:
            print(f"[SAM2] Checkpoint not found: {self.checkpoint}")
            print("[SAM2] Download from: https://github.com/facebookresearch/segment-anything-2")
            return False
            
        except Exception as e:
            print(f"[SAM2] Loading failed: {e}")
            return False
    
    @property
    def is_loaded(self) -> bool:
        return self._loaded
    
    def segment_with_points(
        self,
        image: np.ndarray,
        points: List[Tuple[int, int]],
        point_labels: List[int]
    ) -> SAMResult:
        """
        使用点提示进行分割
        
        输入:
            image: RGB格式图片 (H, W, 3)
            points: [(x, y), ...] 像素坐标列表
            point_labels: [label, ...] 1=前景, 0=背景
        
        输出:
            SAMResult: 包含候选遮罩列表
        """
        if not self._loaded:
            if not self.load_model():
                return SAMResult(success=False, error="Model not loaded")
        
        self.stats.total_calls += 1
        start_time = time.time()
        
        try:
            # 设置图片（简单缓存避免重复设置）
            if not np.array_equal(image, self._last_image):
                self.predictor.set_image(image)
                self._last_image = image.copy()
            
            # 准备输入
            input_points = np.array(points)
            input_labels = np.array(point_labels)
            
            # 预测
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
            
            # 转换为二值遮罩
            result_masks = []
            for mask in masks:
                binary_mask = (mask > 0).astype(np.uint8) * 255
                result_masks.append(binary_mask)
            
            scores_list = scores.tolist() if hasattr(scores, 'tolist') else list(scores)
            
            elapsed = time.time() - start_time
            self.stats.total_time += elapsed
            self.stats.success_count += 1
            self.stats.total_masks_generated += len(result_masks)
            
            return SAMResult(
                success=True,
                masks=result_masks,
                scores=scores_list,
                process_time=elapsed
            )
            
        except Exception as e:
            elapsed = time.time() - start_time
            self.stats.fail_count += 1
            return SAMResult(
                success=False,
                error=str(e),
                process_time=elapsed
            )
    
    def segment_with_boxes(
        self,
        image: np.ndarray,
        boxes: List[Tuple[int, int, int, int]]
    ) -> SAMResult:
        """
        使用框提示进行分割
        
        输入:
            image: RGB格式图片
            boxes: [(x1, y1, x2, y2), ...] 像素坐标
        
        输出:
            SAMResult: 包含候选遮罩列表
        """
        if not self._loaded:
            if not self.load_model():
                return SAMResult(success=False, error="Model not loaded")
        
        self.stats.total_calls += 1
        start_time = time.time()
        
        try:
            # 图片缓存
            if not np.array_equal(image, self._last_image):
                self.predictor.set_image(image)
                self._last_image = image.copy()
            
            result_masks = []
            all_scores = []
            
            for box in boxes:
                input_box = np.array(list(box))
                
                masks, scores, logits = self.predictor.predict(
                    box=input_box[None, :],
                    multimask_output=True
                )
                
                # 收集所有候选
                for mask in masks:
                    binary_mask = (mask > 0).astype(np.uint8) * 255
                    result_masks.append(binary_mask)
                
                scores_list = scores.tolist() if hasattr(scores, 'tolist') else list(scores)
                all_scores.extend(scores_list)
            
            elapsed = time.time() - start_time
            self.stats.total_time += elapsed
            self.stats.success_count += 1
            self.stats.total_masks_generated += len(result_masks)
            
            return SAMResult(
                success=True,
                masks=result_masks,
                scores=all_scores,
                process_time=elapsed
            )
            
        except Exception as e:
            elapsed = time.time() - start_time
            self.stats.fail_count += 1
            return SAMResult(
                success=False,
                error=str(e),
                process_time=elapsed
            )
    
    def segment_with_points_and_boxes(
        self,
        image: np.ndarray,
        points: List[Tuple[int, int]],
        point_labels: List[int],
        boxes: List[Tuple[int, int, int, int]]
    ) -> SAMResult:
        """
        同时使用点和框提示
        
        输入:
            image: RGB格式图片
            points: [(x, y), ...] 点坐标
            point_labels: [label, ...] 点标签
            boxes: [(x1, y1, x2, y2), ...] 框坐标
        
        输出:
            SAMResult: 包含候选遮罩列表
        """
        if not self._loaded:
            if not self.load_model():
                return SAMResult(success=False, error="Model not loaded")
        
        self.stats.total_calls += 1
        start_time = time.time()
        
        try:
            # 图片缓存
            if not np.array_equal(image, self._last_image):
                self.predictor.set_image(image)
                self._last_image = image.copy()
            
            input_points = np.array(points) if points else None
            input_labels = np.array(point_labels) if point_labels else None
            input_boxes = np.array(boxes) if boxes else None
            
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=input_boxes,
                multimask_output=True
            )
            
            result_masks = [(mask > 0).astype(np.uint8) * 255 for mask in masks]
            scores_list = scores.tolist() if hasattr(scores, 'tolist') else list(scores)
            
            elapsed = time.time() - start_time
            self.stats.total_time += elapsed
            self.stats.success_count += 1
            self.stats.total_masks_generated += len(result_masks)
            
            return SAMResult(
                success=True,
                masks=result_masks,
                scores=scores_list,
                process_time=elapsed
            )
            
        except Exception as e:
            elapsed = time.time() - start_time
            self.stats.fail_count += 1
            return SAMResult(
                success=False,
                error=str(e),
                process_time=elapsed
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
                "total_masks_generated": int
            }
        """
        return {
            "total_calls": self.stats.total_calls,
            "success_count": self.stats.success_count,
            "fail_count": self.stats.fail_count,
            "success_rate": self.stats.success_rate,
            "avg_time": self.stats.avg_time,
            "total_masks_generated": self.stats.total_masks_generated,
        }
    
    def print_stats(self):
        """打印统计信息到控制台"""
        stats = self.get_stats()
        print(f"\n[SAM2 Stats]")
        print(f"  Total calls: {stats['total_calls']}")
        print(f"  Success: {stats['success_count']}")
        print(f"  Failed: {stats['fail_count']}")
        print(f"  Success rate: {stats['success_rate']:.1%}")
        print(f"  Avg process time: {stats['avg_time']*1000:.1f}ms")
        print(f"  Total masks generated: {stats['total_masks_generated']}")


# =========================================================
# 模拟 SAM2 客户端（用于无GPU环境测试）
# =========================================================

class MockSAM2Client(SAM2Client):
    """
    模拟 SAM2 客户端
    用于无GPU环境或流程验证
    
    返回简单的几何形遮罩，不依赖实际模型
    """
    
    def __init__(self, **kwargs):
        """忽略所有参数"""
        self.stats = SAMStats()
        self._loaded = True
    
    def load_model(self) -> bool:
        """模拟加载"""
        print("[SAM2] Using mock client (no real model)")
        return True
    
    def segment_with_points(
        self,
        image: np.ndarray,
        points: List[Tuple[int, int]],
        point_labels: List[int]
    ) -> SAMResult:
        """
        模拟点分割
        返回以点为中心的椭圆形遮罩
        
        输入:
            image: RGB图片
            points: [(x, y), ...]
            point_labels: [1, 0, ...] 正负例
        
        输出:
            SAMResult: 模拟的候选遮罩列表
        """
        self.stats.total_calls += 1
        start_time = time.time()
        
        # 模拟延迟
        time.sleep(0.05)
        
        h, w = image.shape[:2]
        masks = []
        scores = []
        
        for i, point in enumerate(points):
            mask = np.zeros((h, w), dtype=np.uint8)
            
            # 根据点的位置生成不同大小的遮罩
            label = point_labels[i] if i < len(point_labels) else 1
            
            # 计算椭圆参数
            base_radius = min(h, w) // 4
            radius_x = base_radius + (i * 10) % 30
            radius_y = base_radius - (i * 5) % 20
            
            # 画椭圆
            cv2.ellipse(mask, point, (radius_x, radius_y), 0, 0, 360, 255, -1)
            
            masks.append(mask)
            scores.append(0.95 - i * 0.05)  # 递减分数
        
        elapsed = time.time() - start_time
        self.stats.total_time += elapsed
        self.stats.success_count += 1
        self.stats.total_masks_generated += len(masks)
        
        return SAMResult(
            success=True,
            masks=masks,
            scores=scores,
            process_time=elapsed
        )
    
    def segment_with_boxes(
        self,
        image: np.ndarray,
        boxes: List[Tuple[int, int, int, int]]
    ) -> SAMResult:
        """
        模拟框分割
        返回框内遮罩
        
        输入:
            image: RGB图片
            boxes: [(x1, y1, x2, y2), ...]
        
        输出:
            SAMResult: 模拟的候选遮罩列表
        """
        self.stats.total_calls += 1
        start_time = time.time()
        
        time.sleep(0.05)
        
        h, w = image.shape[:2]
        masks = []
        scores = []
        
        for i, box in enumerate(boxes):
            mask = np.zeros((h, w), dtype=np.uint8)
            
            x1, y1, x2, y2 = box
            # 确保坐标有效
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            
            # 画矩形遮罩
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            
            masks.append(mask)
            scores.append(0.90 - i * 0.05)
        
        elapsed = time.time() - start_time
        self.stats.total_time += elapsed
        self.stats.success_count += 1
        self.stats.total_masks_generated += len(masks)
        
        return SAMResult(
            success=True,
            masks=masks,
            scores=scores,
            process_time=elapsed
        )
    
    def segment_with_points_and_boxes(
        self,
        image: np.ndarray,
        points: List[Tuple[int, int]],
        point_labels: List[int],
        boxes: List[Tuple[int, int, int, int]]
    ) -> SAMResult:
        """
        模拟组合提示分割
        先调用点分割，再调用框分割，合并结果
        
        输出:
            SAMResult: 合并后的候选遮罩列表
        """
        point_result = self.segment_with_points(image, points, point_labels)
        box_result = self.segment_with_boxes(image, boxes)
        
        # 合并结果
        all_masks = point_result.masks + box_result.masks
        all_scores = point_result.scores + box_result.scores
        
        return SAMResult(
            success=True,
            masks=all_masks,
            scores=all_scores,
            process_time=point_result.process_time + box_result.process_time
        )


# =========================================================
# SAM1 兼容客户端（如果有SAM1权重）
# =========================================================

class SAM1Client:
    """
    SAM1 (原始 Segment Anything) 客户端
    如果只有SAM1权重，使用此客户端
    """
    
    def __init__(
        self,
        checkpoint: str = "./models/sam_vit_h.pth",
        model_type: str = "vit_h",
        device: str = "cuda"
    ):
        """
        输入:
            checkpoint: SAM1模型权重路径
            model_type: 模型类型 ('vit_h', 'vit_l', 'vit_b')
            device: 运行设备
        """
        self.checkpoint = checkpoint
        self.model_type = model_type
        self.device = device
        self.predictor = None
        self.stats = SAMStats()
        self._loaded = False
    
    def load_model(self) -> bool:
        """加载SAM1模型"""
        if self._loaded:
            return True
        
        try:
            import torch
            from segment_anything import sam_model_registry, SamPredictor
            
            print(f"[SAM1] Loading model: {self.model_type}")
            
            sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
            
            if self.device == "cuda" and torch.cuda.is_available():
                sam.to("cuda")
            
            self.predictor = SamPredictor(sam)
            self._loaded = True
            print("[SAM1] Model loaded successfully")
            return True
            
        except ImportError:
            print("[SAM1] segment_anything not installed")
            return False
        except Exception as e:
            print(f"[SAM1] Loading failed: {e}")
            return False
    
    def segment_with_points(self, image, points, point_labels) -> SAMResult:
        """SAM1点分割接口"""
        if not self._loaded and not self.load_model():
            return SAMResult(success=False, error="Model not loaded")
        
        self.stats.total_calls += 1
        start_time = time.time()
        
        try:
            self.predictor.set_image(image)
            
            input_points = np.array(points)
            input_labels = np.array(point_labels)
            
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
            
            result_masks = [(m > 0).astype(np.uint8) * 255 for m in masks]
            
            elapsed = time.time() - start_time
            self.stats.total_time += elapsed
            self.stats.success_count += 1
            self.stats.total_masks_generated += len(result_masks)
            
            return SAMResult(
                success=True,
                masks=result_masks,
                scores=list(scores),
                process_time=elapsed
            )
            
        except Exception as e:
            self.stats.fail_count += 1
            return SAMResult(success=False, error=str(e))
    
    def segment_with_boxes(self, image, boxes) -> SAMResult:
        """SAM1框分割接口"""
        if not self._loaded and not self.load_model():
            return SAMResult(success=False, error="Model not loaded")
        
        self.stats.total_calls += 1
        start_time = time.time()
        
        try:
            self.predictor.set_image(image)
            
            result_masks = []
            all_scores = []
            
            for box in boxes:
                masks, scores, logits = self.predictor.predict(
                    box=np.array(list(box)),
                    multimask_output=True
                )
                
                for m in masks:
                    result_masks.append((m > 0).astype(np.uint8) * 255)
                all_scores.extend(list(scores))
            
            elapsed = time.time() - start_time
            self.stats.total_time += elapsed
            self.stats.success_count += 1
            self.stats.total_masks_generated += len(result_masks)
            
            return SAMResult(
                success=True,
                masks=result_masks,
                scores=all_scores,
                process_time=elapsed
            )
            
        except Exception as e:
            self.stats.fail_count += 1
            return SAMResult(success=False, error=str(e))


# =========================================================
# 测试
# =========================================================

if __name__ == "__main__":
    print("Testing SAM2 Client (Mock mode)...")
    
    # 创建模拟客户端
    client = MockSAM2Client()
    
    # 创建测试图片
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # 测试点分割
    print("\n[Test 1] Point segmentation")
    result = client.segment_with_points(
        image=test_image,
        points=[(320, 240)],
        point_labels=[1]
    )
    assert result.success, f"Segmentation failed: {result.error}"
    assert len(result.masks) == 1, f"Expected 1 mask, got {len(result.masks)}"
    assert result.best_score > 0, "Score should be positive"
    print(f"  ✓ Generated {len(result.masks)} mask(s), best score: {result.best_score:.3f}")
    
    # 测试多点点分割
    print("\n[Test 2] Multi-point segmentation")
    result = client.segment_with_points(
        image=test_image,
        points=[(200, 200), (400, 300)],
        point_labels=[1, 0]
    )
    assert result.success
    assert len(result.masks) == 2, f"Expected 2 masks, got {len(result.masks)}"
    print(f"  ✓ Generated {len(result.masks)} masks")
    
    # 测试框分割
    print("\n[Test 3] Box segmentation")
    result = client.segment_with_boxes(
        image=test_image,
        boxes=[(100, 100, 400, 300)]
    )
    assert result.success
    assert len(result.masks) == 1
    print(f"  ✓ Generated {len(result.masks)} mask(s)")
    
    # 测试遮罩非空
    print("\n[Test 4] Mask content validation")
    mask = result.best_mask
    assert mask is not None
    assert np.sum(mask > 0) > 0, "Mask should have positive pixels"
    print(f"  ✓ Mask area: {np.sum(mask > 0)} pixels")
    
    # 打印统计
    print("\n" + "="*40)
    client.print_stats()
    
    print("\n✅ All tests passed")