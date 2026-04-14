# 测试 PaddleOCR 导入
print("开始测试 PaddleOCR 导入...")

try:
    import os
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
    from paddleocr import PaddleOCR
    print("PaddleOCR 导入成功")
    
    # 测试初始化
    print("测试 PaddleOCR 初始化...")
    ocr = PaddleOCR(use_angle_cls=True, lang='ch', use_gpu=False)
    print("PaddleOCR 初始化成功")
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()

print("测试完成")
