"""
测试 OpenCV 超分辨率模块
"""
import cv2
import os

print("=" * 60)
print("OpenCV 超分辨率模块测试")
print("=" * 60)
print(f"OpenCV 版本: {cv2.__version__}")

# 检查 dnn_superres 模块是否存在
print("\n1. 检查 cv2.dnn_superres 模块:")
if hasattr(cv2, 'dnn_superres'):
    print("   ✓ cv2.dnn_superres 模块存在")
    
    # 检查可用的类和函数
    print("\n2. 检查可用的类和函数:")
    attrs = dir(cv2.dnn_superres)
    for attr in attrs:
        if not attr.startswith('_'):
            print(f"   - {attr}")
    
    # 尝试创建超分辨率对象
    print("\n3. 尝试创建超分辨率对象:")
    try:
        # 方法1: DnnSuperResImpl()
        sr = cv2.dnn_superres.DnnSuperResImpl()
        print("   ✓ cv2.dnn_superres.DnnSuperResImpl() 成功")
    except Exception as e:
        print(f"   ✗ cv2.dnn_superres.DnnSuperResImpl() 失败: {e}")
    
    try:
        # 方法2: DnnSuperResImpl_create()
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        print("   ✓ cv2.dnn_superres.DnnSuperResImpl_create() 成功")
    except Exception as e:
        print(f"   ✗ cv2.dnn_superres.DnnSuperResImpl_create() 失败: {e}")
        
else:
    print("   ✗ cv2.dnn_superres 模块不存在")

# 检查模型文件是否存在
print("\n4. 检查模型文件:")
model_path = r'EDSR_x2.pb'
if os.path.exists(model_path):
    print(f"   ✓ 模型文件存在: {model_path}")
else:
    print(f"   ✗ 模型文件不存在: {model_path}")
    print(f"   当前工作目录: {os.getcwd()}")
    print(f"   目录内容: {os.listdir('.')}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
