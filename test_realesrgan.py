#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试 Real-ESRGAN 工具类
"""

import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("正在测试 Real-ESRGAN 工具类...")

try:
    from realesrgan_utils import RealESRGANUpscaler, get_realesrgan_upscaler, upscale_image
    print("✓ Real-ESRGAN 工具类导入成功")
    
    # 测试创建实例
    print("\n正在创建 Real-ESRGAN 实例...")
    upscaler = RealESRGANUpscaler()
    print("✓ Real-ESRGAN 实例创建成功")
    
    # 测试超分辨率（使用传统插值方法）
    import cv2
    import numpy as np
    
    print("\n正在测试超分辨率功能...")
    # 创建一个测试图像
    test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    # 应用超分辨率
    sr_img = upscaler.upscale(test_img, outscale=2)
    print(f"✓ 超分辨率测试成功")
    print(f"  输入尺寸: {test_img.shape}")
    print(f"  输出尺寸: {sr_img.shape}")
    
    print("\n✓ 所有测试通过！")
    
except Exception as e:
    print(f"\n✗ 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
