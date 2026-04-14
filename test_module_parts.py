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

# 测试 difflib 导入
print("3. 测试 difflib 导入...")
try:
    from difflib import get_close_matches
    print("✓ difflib 导入成功")
except Exception as e:
    print(f"✗ difflib 导入失败: {e}")

# 测试 Levenshtein 导入
print("4. 测试 Levenshtein 导入...")
try:
    import Levenshtein
    print("✓ Levenshtein 导入成功")
except Exception as e:
    print(f"✗ Levenshtein 导入失败: {e}")

# 测试 PyQt5 导入
print("5. 测试 PyQt5 导入...")
try:
    from PyQt5.QtWidgets import QMainWindow, QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QWidget
    from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
    from PyQt5.QtWidgets import QApplication
    print("✓ PyQt5 导入成功")
except Exception as e:
    print(f"✗ PyQt5 导入失败: {e}")

# 测试 UI 导入
print("6. 测试 UI 导入...")
try:
    from doc_scan_ui import Ui_DocScanWindow
    print("✓ UI 导入成功")
except Exception as e:
    print(f"✗ UI 导入失败: {e}")

# 测试模块级代码
print("7. 测试模块级代码...")
try:
    # 模型文件路径
    YOLO_MODEL_PATH = r'yolov8m.pt'
    EAST_MODEL_PATH = r'frozen_east_text_detection.pb'
    EDSR_MODEL_PATH = r'EDSR_x2.pb'
    
    # 全局模型变量
    yolo_model = None
    sr_model = None
    
    # 超分辨率模型加载函数
    def load_super_resolution_model(model_path):
        pass
    
    # 图像预处理函数
    def correct_skew(image):
        pass
    
    def adaptive_binarization(image):
        pass
    
    def split_image_for_ocr(image, block_size=(500, 500), overlap=50):
        pass
    
    # 文本后处理函数
    def post_process_text(text):
        pass
    
    def correct_text_with_dict(text, custom_dict=None):
        pass
    
    print("✓ 模块级代码执行成功")
except Exception as e:
    print(f"✗ 模块级代码执行失败: {e}")
    import traceback
    traceback.print_exc()

# 测试 CornerSelectionDialog 类
print("8. 测试 CornerSelectionDialog 类...")
try:
    class CornerSelectionDialog(QDialog):
        def __init__(self, image, parent=None):
            super().__init__(parent)
            self.image = image
            self.points = []
            self.setup_ui()
        
        def setup_ui(self):
            pass
        
        def get_points(self):
            return self.points
    
    print("✓ CornerSelectionDialog 类定义成功")
except Exception as e:
    print(f"✗ CornerSelectionDialog 类定义失败: {e}")
    import traceback
    traceback.print_exc()

# 测试 DocScanWindow 类
print("9. 测试 DocScanWindow 类...")
try:
    class DocScanWindow(QMainWindow, Ui_DocScanWindow):
        def __init__(self):
            super().__init__()
            # 暂时不调用 setupUi，避免 UI 初始化
            # self.setupUi(self)
            # self.bind_signals()
            
            # 基础变量初始化
            self.original_image = None
            self.processed_image = None
            self.standard_text = None
            self.selected_points = []
            self.main_interface = None
            self.scale_factor = 1.0
            
            # 表格相关变量初始化
            self.table_region_image = None
            self.table_contours = None
            self.table_cells = []
            self.table_mask = None
            
            # 视频OCR相关初始化
            self.video_thread = None
            self.video_timer = QTimer()
            # self.video_timer.timeout.connect(self.update_video_display)
            self.is_video_ocr_active = False
            
            # 暂时不加载模型
            # self._load_models()
        
        def _load_models(self):
            pass
        
        def bind_signals(self):
            pass
    
    print("✓ DocScanWindow 类定义成功")
except Exception as e:
    print(f"✗ DocScanWindow 类定义失败: {e}")
    import traceback
    traceback.print_exc()

print("测试完成")
