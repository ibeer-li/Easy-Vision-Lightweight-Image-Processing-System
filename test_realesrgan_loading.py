"""
测试 Real-ESRGAN 加载情况
"""

import sys
import os
import traceback

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("测试 Real-ESRGAN 加载...")

# 测试 1: 导入模块
try:
    from realesrgan_utils import get_realesrgan_upscaler, upscale_image
    print("✓ realesrgan_utils 模块导入成功")
except Exception as e:
    print("✗ realesrgan_utils 模块导入失败:")
    print(f"错误信息: {e}")
    traceback.print_exc()
    sys.exit(1)

# 测试 2: 初始化 upscaler
try:
    upscaler = get_realesrgan_upscaler()
    print("✓ Real-ESRGAN upscaler 初始化成功")
    print(f"  模型路径: {upscaler.model_path}")
    print(f"  设备: {upscaler.device}")
    print(f"  模型是否加载: {upscaler.model is not None}")
except Exception as e:
    print("✗ Real-ESRGAN upscaler 初始化失败:")
    print(f"错误信息: {e}")
    traceback.print_exc()

print("\n测试完成!")
