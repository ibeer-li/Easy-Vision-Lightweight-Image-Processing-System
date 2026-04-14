"""
测试 EDSR 模型加载
"""

import cv2
import os
import numpy as np

print("测试 EDSR 模型加载...")
print(f"OpenCV 版本: {cv2.__version__}")

# 检查 dnn_superres 模块
if not hasattr(cv2, 'dnn_superres'):
    print("❌ OpenCV dnn_superres 模块不存在")
    exit(1)
print("✅ OpenCV dnn_superres 模块存在")

# 检查模型文件
model_path = r'EDSR_x2.pb'
if not os.path.exists(model_path):
    print(f"❌ 模型文件不存在: {model_path}")
    exit(1)
print(f"✅ 模型文件存在: {model_path}")

# 加载模型
try:
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    print("✅ 创建 DnnSuperResImpl 对象成功")
    
    sr.readModel(model_path)
    print("✅ 读取模型成功")
    
    sr.setModel("edsr", 2)
    print("✅ 设置模型参数成功")
    
    # 测试模型
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    result = sr.upsample(test_img)
    print(f"✅ 模型测试成功，输出尺寸: {result.shape[1]}x{result.shape[0]}")
    
    print("\n🎉 EDSR 模型加载和测试完全成功！")
    
except Exception as e:
    print(f"❌ 模型加载或测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n测试完成!")
