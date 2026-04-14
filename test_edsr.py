"""
测试 EDSR 超分辨率模型
"""

import cv2
import os
import numpy as np

print("测试 EDSR 超分辨率模型...")

# 加载 EDSR 模型
try:
    if not hasattr(cv2, 'dnn_superres'):
        print("❌ OpenCV dnn_superres 模块不存在")
        exit(1)
    
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    model_path = r'EDSR_x2.pb'
    
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        exit(1)
    
    sr.readModel(model_path)
    sr.setModel("edsr", 2)  # 2倍放大
    print("✅ EDSR 模型加载成功")
    
except Exception as e:
    print(f"❌ EDSR 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 测试图像
test_image = r'picture\test1.jpg'
if not os.path.exists(test_image):
    print(f"❌ 测试图像不存在: {test_image}")
    exit(1)

# 读取测试图像
img = cv2.imread(test_image)
if img is None:
    print("❌ 无法读取测试图像")
    exit(1)

print(f"✅ 测试图像加载成功: {img.shape[1]}x{img.shape[0]}")

# 应用 EDSR 超分辨率
try:
    print("应用 EDSR 超分辨率...")
    result = sr.upsample(img)
    print(f"✅ EDSR 超分辨率完成: {result.shape[1]}x{result.shape[0]}")
    
    # 保存结果
    output_path = r'edsr_test_output.jpg'
    cv2.imwrite(output_path, result)
    print(f"✅ 结果已保存到: {output_path}")
    
except Exception as e:
    print(f"❌ EDSR 超分辨率失败: {e}")
    import traceback
    traceback.print_exc()

print("\n测试完成!")
