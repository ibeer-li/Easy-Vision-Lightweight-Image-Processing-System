"""
简单测试 EDSR 超分辨率模型
"""

import cv2
import os
import time

print("简单测试 EDSR 超分辨率模型...")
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
start_time = time.time()
try:
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    print("✅ 创建 DnnSuperResImpl 对象成功")
    
    sr.readModel(model_path)
    print("✅ 读取模型成功")
    
    sr.setModel("edsr", 2)
    print("✅ 设置模型参数成功")
    
    load_time = time.time() - start_time
    print(f"✅ 模型加载完成，耗时: {load_time:.2f}秒")
    
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 测试推理
print("\n测试模型推理...")
test_start = time.time()
try:
    # 创建一个小的测试图像
    test_img = cv2.imread(r'picture\test1.jpg')
    if test_img is None:
        print("❌ 无法读取测试图像")
        exit(1)
    
    print(f"测试图像尺寸: {test_img.shape[1]}x{test_img.shape[0]}")
    
    # 应用超分辨率
    result = sr.upsample(test_img)
    
    inference_time = time.time() - test_start
    print(f"✅ 推理完成，耗时: {inference_time:.2f}秒")
    print(f"输出图像尺寸: {result.shape[1]}x{result.shape[0]}")
    
    # 保存结果
    output_path = r'edsr_test_output_simple.jpg'
    cv2.imwrite(output_path, result)
    print(f"✅ 结果已保存到: {output_path}")
    
except Exception as e:
    print(f"❌ 推理失败: {e}")
    import traceback
    traceback.print_exc()

print("\n测试完成!")
