# 测试 ultralytics 导入
print("开始测试 ultralytics 导入...")

try:
    from ultralytics import YOLO
    print("✓ ultralytics 导入成功")
except Exception as e:
    print(f"✗ ultralytics 导入失败: {e}")
    import traceback
    traceback.print_exc()

print("测试完成")
