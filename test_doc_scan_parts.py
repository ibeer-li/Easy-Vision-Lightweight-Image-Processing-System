# 逐步测试 doc_scan_window 模块的各个部分
print("开始测试 doc_scan_window 模块的各个部分...")

# 测试基本导入
print("1. 测试基本导入...")
try:
    import cv2
    import numpy as np
    import pytesseract
    import re
    import os
    import time
    print("✓ 基本模块导入成功")
except Exception as e:
    print(f"✗ 基本模块导入失败: {e}")

# 测试 ultralytics 导入
print("2. 测试 ultralytics 导入...")
try:
    from ultralytics import YOLO
    print("✓ ultralytics 导入成功")
except Exception as e:
    print(f"✗ ultralytics 导入失败: {e}")

# 测试 jieba 导入
print("3. 测试 jieba 导入...")
try:
    import jieba
    print("✓ jieba 导入成功")
except Exception as e:
    print(f"✗ jieba 导入失败: {e}")

# 测试 Levenshtein 导入
print("4. 测试 Levenshtein 导入...")
try:
    import Levenshtein
    print("✓ Levenshtein 导入成功")
except Exception as e:
    print(f"✗ Levenshtein 导入失败: {e}")

# 测试 difflib 导入
print("5. 测试 difflib 导入...")
try:
    from difflib import get_close_matches
    print("✓ difflib 导入成功")
except Exception as e:
    print(f"✗ difflib 导入失败: {e}")

# 测试 PyQt5 导入
print("6. 测试 PyQt5 导入...")
try:
    from PyQt5.QtWidgets import QMainWindow
    print("✓ PyQt5 导入成功")
except Exception as e:
    print(f"✗ PyQt5 导入失败: {e}")

# 测试 UI 导入
print("7. 测试 UI 导入...")
try:
    from doc_scan_ui import Ui_DocScanWindow
    print("✓ UI 导入成功")
except Exception as e:
    print(f"✗ UI 导入失败: {e}")

# 测试模型路径和函数定义
print("8. 测试模型路径和函数定义...")
try:
    YOLO_MODEL_PATH = r'yolov8m.pt'
    EAST_MODEL_PATH = r'frozen_east_text_detection.pb'
    EDSR_MODEL_PATH = r'EDSR_x2.pb'
    
    def load_super_resolution_model(model_path):
        pass
    
    print("✓ 模型路径和函数定义成功")
except Exception as e:
    print(f"✗ 模型路径和函数定义失败: {e}")

print("测试完成")
