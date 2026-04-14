# 基本导入测试
print("开始基本导入测试...")

# 测试基本模块
try:
    import cv2
    print("cv2 导入成功")
except Exception as e:
    print(f"cv2 导入失败: {e}")

try:
    import numpy as np
    print("numpy 导入成功")
except Exception as e:
    print(f"numpy 导入失败: {e}")

try:
    import pytesseract
    print("pytesseract 导入成功")
except Exception as e:
    print(f"pytesseract 导入失败: {e}")

try:
    from PyQt5.QtWidgets import QApplication
    print("PyQt5 导入成功")
except Exception as e:
    print(f"PyQt5 导入失败: {e}")

print("基本导入测试完成")
