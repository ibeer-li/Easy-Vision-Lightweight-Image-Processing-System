# 逐步测试导入，找出导致卡住的模块
print("开始测试导入...")

print("1. 导入 cv2...")
try:
    import cv2
    print("✓ cv2 导入成功")
except Exception as e:
    print(f"✗ cv2 导入失败: {e}")

print("2. 导入 numpy...")
try:
    import numpy as np
    print("✓ numpy 导入成功")
except Exception as e:
    print(f"✗ numpy 导入失败: {e}")

print("3. 导入 pytesseract...")
try:
    import pytesseract
    print("✓ pytesseract 导入成功")
except Exception as e:
    print(f"✗ pytesseract 导入失败: {e}")

print("4. 导入 ultralytics...")
try:
    from ultralytics import YOLO
    print("✓ ultralytics 导入成功")
except Exception as e:
    print(f"✗ ultralytics 导入失败: {e}")

print("5. 导入 re...")
try:
    import re
    print("✓ re 导入成功")
except Exception as e:
    print(f"✗ re 导入失败: {e}")

print("6. 导入 Levenshtein...")
try:
    import Levenshtein
    print("✓ Levenshtein 导入成功")
except Exception as e:
    print(f"✗ Levenshtein 导入失败: {e}")

print("7. 导入 jieba...")
try:
    import jieba
    print("✓ jieba 导入成功")
except Exception as e:
    print(f"✗ jieba 导入失败: {e}")

print("8. 导入 difflib...")
try:
    from difflib import get_close_matches
    print("✓ difflib 导入成功")
except Exception as e:
    print(f"✗ difflib 导入失败: {e}")

print("9. 导入 PyQt5...")
try:
    from PyQt5.QtWidgets import QMainWindow
    print("✓ PyQt5 导入成功")
except Exception as e:
    print(f"✗ PyQt5 导入失败: {e}")

print("导入测试完成")
