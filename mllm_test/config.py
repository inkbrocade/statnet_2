"""
RSAgent 配置文件
根据论文实现，支持环境变量覆盖所有参数
"""
import os
from dataclasses import dataclass, field
from typing import Tuple, Optional


# =========================================================
# OpenRouter API 配置
# =========================================================

OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1/chat/completions"

# 模型选择（按推荐优先级）:
# 1. "qwen/qwen-vl-plus"     - 免费额度多，中文支持好
# 2. "google/gemini-1.5-flash" - 速度快，性价比高
# 3. "openai/gpt-4o"          - 最强但成本高
# 4. "anthropic/claude-3.5-sonnet" - 最强推理能力
VLM_MODEL: str = os.environ.get("VLM_MODEL", "moonshotai/kimi-k2.6:free")


# =========================================================
# SAM2 配置
# =========================================================

SAM2_CHECKPOINT: str = os.environ.get("SAM2_CHECKPOINT", "/root/autodl-tmp/SAM3_LoRA_0/sam3.pt")
SAM2_MODEL_CFG: str = os.environ.get("SAM2_MODEL_CFG", "/root/autodl-tmp/sam3/sam3/train/configs/eval_base.yaml")
SAM_DEVICE: str = os.environ.get("SAM_DEVICE", "cuda")  # cuda, cpu, mps


# =========================================================
# RSAgent 工作流配置（对应论文参数）
# =========================================================

MAX_TURNS: int = int(os.environ.get("MAX_TURNS", "8"))
"""论文：agent performs multi-step tool calls，默认设置8轮"""

TARGET_SIZE: Tuple[int, int] = (1024, 1024)
"""主图片尺寸 (width, height)，论文未指定，1024是SAM2的舒适区"""

HISTORY_POOL_SIZE: int = 384
"""论文：history pool compressed to 384×384 pixels"""

OVERLAY_ALPHA: float = 0.4
"""遮罩叠加透明度"""

OVERLAY_COLOR: Tuple[int, int, int] = (0, 0, 255)
"""遮罩颜色 (BGR格式，红色)"""


# =========================================================
# 路径配置
# =========================================================

OUTPUT_DIR: str = os.environ.get("OUTPUT_DIR", "./output")
SAVE_INTERMEDIATE: bool = os.environ.get("SAVE_INTERMEDIATE", "true").lower() == "true"
"""是否保存每轮的中间结果"""


# =========================================================
# 配置验证
# =========================================================

def validate_config() -> list:
    """验证配置是否合法，返回错误列表"""
    errors = []
    
    if not OPENROUTER_API_KEY:
        errors.append("OPENROUTER_API_KEY is not set")
    
    if SAM_DEVICE == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                errors.append("SAM_DEVICE=cuda but CUDA is not available")
        except ImportError:
            pass  # torch not installed yet, skip check
    
    if MAX_TURNS < 1:
        errors.append(f"MAX_TURNS must be >= 1, got {MAX_TURNS}")
    
    if TARGET_SIZE[0] <= 0 or TARGET_SIZE[1] <= 0:
        errors.append(f"TARGET_SIZE must be positive, got {TARGET_SIZE}")
    
    return errors


def print_config():
    """打印当前配置"""
    print("=" * 60)
    print("RSAgent Configuration")
    print("=" * 60)
    print(f"  VLM Model:     {VLM_MODEL}")
    print(f"  SAM Device:    {SAM_DEVICE}")
    print(f"  SAM Checkpoint: {SAM2_CHECKPOINT}")
    print(f"  Max Turns:     {MAX_TURNS}")
    print(f"  Target Size:   {TARGET_SIZE}")
    print(f"  History Pool:  {HISTORY_POOL_SIZE}x{HISTORY_POOL_SIZE}")
    print(f"  Output Dir:    {OUTPUT_DIR}")
    print(f"  Save Intermediate: {SAVE_INTERMEDIATE}")
    print(f"  API Key:       {'***' + OPENROUTER_API_KEY[-8:] if OPENROUTER_API_KEY else 'NOT SET'}")
    print("=" * 60)


# =========================================================
# 默认导出（方便导入）
# =========================================================

if __name__ == "__main__":
    errors = validate_config()
    print_config()
    if errors:
        print("\n⚠️  Configuration Errors:")
        for err in errors:
            print(f"  - {err}")
    else:
        print("\n✅ Configuration valid")