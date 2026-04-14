import cv2
import numpy as np
import pytesseract
import re
import Levenshtein
import os
from difflib import get_close_matches

# 定义默认的 get_realesrgan_upscaler 函数
def get_realesrgan_upscaler():
    """获取 Real-ESRGAN 上采样器（默认实现）"""
    raise Exception("Real-ESRGAN 未配置")
# 延迟导入 jieba，避免启动时卡住
jieba = None
try:
    import jieba
    print("jieba 加载成功")
except Exception as e:
    print(f"jieba 加载失败: {e}")

# 全局模型变量
sr_model = 'opencv'  # 直接使用 OpenCV 方法，不使用 EDSR 模型

# 获取超分辨率模型
def get_sr_model():
    """获取超分辨率模型"""
    global sr_model
    return sr_model

# 延迟导入 ultralytics，避免启动时卡住
YOLO = None
try:
    from ultralytics import YOLO
    print("ultralytics 加载成功")
except Exception as e:
    print(f"ultralytics 加载失败: {e}")

# 尝试导入PaddleOCR
try:
    # 禁用 PaddleOCR 模型源检查，加快启动速度
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
    
    from paddleocr import PaddleOCR
    paddleocr_available = True
    print("PaddleOCR 加载成功")
except Exception as e:
    paddleocr_available = False
    print(f"PaddleOCR 加载失败: {e}")
    print("使用 Tesseract OCR")


from PyQt5.QtWidgets import (QMainWindow, QFileDialog, QMessageBox, QDialog, 
                             QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QWidget, QComboBox)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtWidgets import QApplication
import os
import time

# 设置Tesseract OCR路径（根据实际安装路径修改）
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# 导入UI类（请确保路径正确）
from doc_scan_ui import Ui_DocScanWindow

# ===================== 新增模型配置 =====================
# 模型文件路径（请根据实际下载路径修改）
YOLO_MODEL_PATH = r'yolov8m.pt'          # YOLOv8表格检测模型
EAST_MODEL_PATH = r'frozen_east_text_detection.pb'  # EAST文本检测模型
# 超分辨率模型路径
EDSR_MODEL_PATH = r'EDSR_x2.pb'          # EDSR超分辨率模型

# 全局模型变量（延迟加载）
yolo_model = None
realesrgan_upscaler = None
# sr_model 已经在前面加载，这里不再初始化

# ===================== 超分辨率模型加载 =====================
def load_super_resolution_model(model_path):
    """加载EDSR超分辨率模型（优化版）"""
    try:
        if not os.path.exists(model_path):
            print(f"超分辨率模型文件不存在: {model_path}")
            return "opencv"
            
        if not hasattr(cv2, 'dnn_superres'):
            print("警告: OpenCV 未安装 dnn_superres 模块，使用OpenCV上采样")
            return "opencv"
            
        sr_model = cv2.dnn_superres.DnnSuperResImpl_create()
        sr_model.readModel(model_path)
        sr_model.setModel("edsr", 2)  # 2倍放大
        print(f"超分辨率模型加载成功: {model_path}")
        
        # 测试模型是否能正常工作
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        try:
            result = sr_model.upsample(test_img)
            print("EDSR 模型测试成功")
        except Exception as test_e:
            print(f"EDSR 模型测试失败: {test_e}")
            return "opencv"
            
        return sr_model
    except Exception as e:
        print(f"超分辨率模型加载失败，使用OpenCV上采样: {e}")
        import traceback
        traceback.print_exc()
        return "opencv"

# 直接使用 OpenCV 高质量图像处理方法
print("已配置为使用 OpenCV 高质量图像处理方法，速度更快")

# ===================== 图像预处理优化函数 =====================
def correct_skew(image):
    """自动校正图像倾斜"""
    coords = np.column_stack(np.where(image > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def analyze_image_properties(image):
    """分析图像特性，返回亮度、对比度、噪声水平和边缘密度"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 计算亮度（均值）
    brightness = np.mean(gray)
    
    # 计算对比度（标准差）
    contrast = np.std(gray)
    
    # 计算噪声水平（使用Laplacian方差）
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    noise = np.var(laplacian)
    
    # 计算边缘密度（Canny边缘检测）
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
    
    return {
        'brightness': brightness,
        'contrast': contrast,
        'noise': noise,
        'edge_density': edge_density
    }

def evaluate_image_quality(image):
    """评估图像质量，返回质量分数和详细指标"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 1. 清晰度评估（Laplacian方差）
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = np.var(laplacian)
    
    # 2. 对比度评估（标准差）
    contrast = np.std(gray)
    
    # 3. 亮度评估（均值）
    brightness = np.mean(gray)
    
    # 4. 噪声评估（使用邻域差异）
    noise = np.mean(np.abs(np.diff(gray, axis=0))) + np.mean(np.abs(np.diff(gray, axis=1)))
    
    # 5. 文本区域评估（二值化后非零像素比例）
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text_ratio = np.sum(binary > 0) / (gray.shape[0] * gray.shape[1])
    
    # 计算综合质量分数（0-100）
    # 清晰度权重最高，其次是对比度和文本比例
    quality_score = (
        min(sharpness / 1000, 1.0) * 40 +  # 清晰度权重40%
        min(contrast / 100, 1.0) * 25 +     # 对比度权重25%
        min(1 - abs(brightness - 128) / 128, 1.0) * 15 +  # 亮度权重15%
        max(1 - noise / 10, 0) * 10 +        # 噪声权重10%
        min(text_ratio * 10, 1.0) * 10       # 文本比例权重10%
    )
    
    quality_score = min(quality_score, 100)
    
    # 质量等级
    if quality_score >= 80:
        quality_level = "优秀"
    elif quality_score >= 60:
        quality_level = "良好"
    elif quality_score >= 40:
        quality_level = "一般"
    else:
        quality_level = "较差"
    
    metrics = {
        'sharpness': sharpness,
        'contrast': contrast,
        'brightness': brightness,
        'noise': noise,
        'text_ratio': text_ratio,
        'quality_score': quality_score,
        'quality_level': quality_level
    }
    
    print(f"图像质量评估结果: 分数={quality_score:.1f}, 等级={quality_level}")
    print(f"详细指标: 清晰度={sharpness:.2f}, 对比度={contrast:.2f}, 亮度={brightness:.2f}, 噪声={noise:.2f}, 文本比例={text_ratio:.4f}")
    
    return metrics

def get_adaptive_processing_params(image):
    """根据图像特性返回自适应处理参数"""
    props = analyze_image_properties(image)
    quality = evaluate_image_quality(image)
    
    # 基础参数
    params = {
        'denoise_h': 5,           # 去噪强度
        'clahe_clip': 2.0,        # CLAHE clip limit
        'sharpen_strength': 1.0,  # 锐化强度
        'contrast_alpha': 1.0,     # 对比度增益
        'brightness_beta': 0       # 亮度增益
    }
    
    # 根据亮度调整
    if props['brightness'] < 80:  # 较暗图像
        params['brightness_beta'] = 30
        params['contrast_alpha'] = 1.3
    elif props['brightness'] > 180:  # 较亮图像
        params['brightness_beta'] = -20
        params['contrast_alpha'] = 1.2
    
    # 根据对比度调整
    if props['contrast'] < 30:  # 低对比度
        params['clahe_clip'] = 3.0
        params['contrast_alpha'] = 1.4
    elif props['contrast'] > 100:  # 高对比度
        params['clahe_clip'] = 1.5
    
    # 根据噪声水平调整
    if props['noise'] > 1000:  # 高噪声
        params['denoise_h'] = 7
        params['sharpen_strength'] = 0.8
    elif props['noise'] < 200:  # 低噪声
        params['denoise_h'] = 3
        params['sharpen_strength'] = 1.2
    
    # 根据边缘密度调整
    if props['edge_density'] < 0.01:  # 边缘少
        params['sharpen_strength'] = 1.5
    elif props['edge_density'] > 0.05:  # 边缘多
        params['sharpen_strength'] = 0.7
    
    # 根据质量分数调整
    if quality['quality_score'] < 40:  # 质量较差
        params['denoise_h'] = 8
        params['clahe_clip'] = 3.5
        params['sharpen_strength'] = 1.3
        params['contrast_alpha'] = 1.5
    elif quality['quality_score'] < 60:  # 质量一般
        params['denoise_h'] = 6
        params['clahe_clip'] = 2.5
        params['sharpen_strength'] = 1.1
    
    print(f"图像特性分析结果: 亮度={props['brightness']:.2f}, 对比度={props['contrast']:.2f}, 噪声={props['noise']:.2f}, 边缘密度={props['edge_density']:.4f}")
    print(f"自适应参数: {params}")
    
    return params

def adaptive_binarization(image):
    """智能二值化方法，根据图像特性自动选择最佳阈值策略"""
    # 分析图像特性
    mean_brightness = np.mean(image)
    std_contrast = np.std(image)
    
    # 根据图像特性选择二值化策略
    if std_contrast < 30:  # 低对比度图像
        # 使用更温和的自适应阈值
        th1 = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 21, 10)
        # 应用形态学操作去除噪点
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        th1 = cv2.morphologyEx(th1, cv2.MORPH_OPEN, kernel)
        return th1
    elif mean_brightness < 80:  # 暗图像
        # 提高阈值偏移
        th1 = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 15, 15)
        return th1
    elif mean_brightness > 180:  # 亮图像
        # 降低阈值偏移
        th1 = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 15, 5)
        return th1
    else:  # 正常图像
        # 多策略融合
        # 策略1：高斯自适应二值化（适合大多数情况）
        th1 = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 15, 7)
        # 策略2：均值自适应二值化（作为补充）
        th2 = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 19, 9)
        # 策略3：OTSU二值化（作为参考）
        _, th3 = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 融合策略：取三种方法的交集，确保文本信息不丢失
        merged = np.where((th1 == 255) | (th2 == 255), 255, 0).astype(np.uint8)
        
        # 应用形态学操作，去除小噪点，保留文本
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, kernel)
        merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, kernel)
        
        return merged

def split_image_for_ocr(image, block_size=(500, 500), overlap=50):
    """图像分块处理，提升大图像识别率"""
    h, w = image.shape
    blocks = []
    for y in range(0, h, block_size[1] - overlap):
        for x in range(0, w, block_size[0] - overlap):
            y_end = min(y + block_size[1], h)
            x_end = min(x + block_size[0], w)
            block = image[y:y_end, x:x_end]
            blocks.append((block, x, y))
    return blocks

# ===================== 文本后处理优化函数 =====================
def post_process_text(text):
    """识别结果后处理：清洗+常见错误替换"""
    # 1. 保留所有有用字符，包括中文、英文、数字和标点
    # 只去除真正的无效字符
    text = re.sub(r'[\x00-\x1f\x7f]', '', text)  # 去除控制字符
    
    # 2. 常见错误替换（根据场景定制）
    error_mapping = {
        # 全角数字转半角
        "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
        "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
        # 全角字母转半角
        "Ａ": "A", "Ｂ": "B", "Ｃ": "C", "Ｄ": "D", "Ｅ": "E",
        "Ｆ": "F", "Ｇ": "G", "Ｈ": "H", "Ｉ": "I", "Ｊ": "J",
        "Ｋ": "K", "Ｌ": "L", "Ｍ": "M", "Ｎ": "N", "Ｏ": "O",
        "Ｐ": "P", "Ｑ": "Q", "Ｒ": "R", "Ｓ": "S", "Ｔ": "T",
        "Ｕ": "U", "Ｖ": "V", "Ｗ": "W", "Ｘ": "X", "Ｙ": "Y", "Ｚ": "Z",
        "ａ": "a", "ｂ": "b", "ｃ": "c", "ｄ": "d", "ｅ": "e",
        "ｆ": "f", "ｇ": "g", "ｈ": "h", "ｉ": "i", "ｊ": "j",
        "ｋ": "k", "ｌ": "l", "ｍ": "m", "ｎ": "n", "ｏ": "o",
        "ｐ": "p", "ｑ": "q", "ｒ": "r", "ｓ": "s", "ｔ": "t",
        "ｕ": "u", "ｖ": "v", "ｗ": "w", "ｘ": "x", "ｙ": "y", "ｚ": "z",
        # 全角标点转半角
        "，": ",", "。": ".", "！": "!", "？": "?",
        "：": ":", "；": ";", "（": "(", "）": ")",
        "［": "[", "］": "]", "｛": "{", "｝": "}",
        "《": "<", "》": ">", "‘": "'", "’": "'", "“": "\"", "”": "\"",
        # 中文常见错误
        "仟": "千", "佰": "百", "拾": "十", "零": "0"
    }
    for old, new in error_mapping.items():
        text = text.replace(old, new)
    
    # 3. 清理多余空格和空行
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\n+', '\n', text)
    
    return text

def correct_text_with_dict(text, custom_dict=None):
    """基于词典的文本纠错"""
    global jieba
    
    # 检查 jieba 是否已导入
    if jieba is None:
        try:
            import jieba
            print("jieba 加载成功")
        except Exception as e:
            print(f"jieba 加载失败，跳过词典纠错: {e}")
            return text
    
    if custom_dict:
        try:
            jieba.load_userdict(custom_dict)
        except Exception as e:
            print(f"加载自定义词典失败: {e}")
    
    try:
        words = jieba.lcut(text)
    except Exception as e:
        print(f"分词失败，跳过词典纠错: {e}")
        return text
    
    corrected_words = []
    # 自定义词典（可扩展）
    dict_words = ["身份证", "手机号", "金额", "日期", "地址", "姓名", "表格", "文档"]
    for word in words:
        if len(word) > 1 and word not in dict_words:
            matches = get_close_matches(word, dict_words, n=1, cutoff=0.7)
            if matches:
                corrected_words.append(matches[0])
            else:
                corrected_words.append(word)
        else:
            corrected_words.append(word)
    return "".join(corrected_words)

# ===================== Qt 角点选择对话框 =====================
class CornerSelectionDialog(QDialog):
    """使用 Qt 的角点选择对话框"""
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择文档四个角点 (按顺序点击4个角)")
        self.setMinimumSize(1000, 800)
        
        self.original_image = image.copy()
        self.selected_points = []
        self.scale_factor = 1.0
        self.x_offset = 0
        self.y_offset = 0
        
        # 创建布局
        layout = QVBoxLayout()
        
        # 说明标签
        self.info_label = QLabel("请点击图像的4个角点（左上、右上、右下、左下），按'重置'重新选择，按'确认'完成")
        self.info_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.info_label)
        
        # 图像显示标签
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid gray;")
        self.image_label.mousePressEvent = self.on_mouse_click
        layout.addWidget(self.image_label)
        
        # 按钮布局
        button_layout = QHBoxLayout()
        
        self.reset_btn = QPushButton("重置 (R)")
        self.reset_btn.clicked.connect(self.reset_points)
        button_layout.addWidget(self.reset_btn)
        
        self.confirm_btn = QPushButton("确认 (Enter)")
        self.confirm_btn.clicked.connect(self.confirm_selection)
        self.confirm_btn.setEnabled(False)
        button_layout.addWidget(self.confirm_btn)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)
        
        # 显示图像
        self.display_image()
        
    def display_image(self):
        """在 QLabel 中显示图像"""
        h, w = self.original_image.shape[:2]
        
        # 计算缩放因子以适应窗口
        label_w = 960
        label_h = 720
        scale_w = label_w / w
        scale_h = label_h / h
        self.scale_factor = min(scale_w, scale_h)
        
        new_w = int(w * self.scale_factor)
        new_h = int(h * self.scale_factor)
        
        # 缩放图像
        resized = cv2.resize(self.original_image, (new_w, new_h))
        
        # 创建画布并居中显示
        canvas = np.ones((label_h, label_w, 3), dtype=np.uint8) * 255
        self.x_offset = (label_w - new_w) // 2
        self.y_offset = (label_h - new_h) // 2
        canvas[self.y_offset:self.y_offset + new_h, self.x_offset:self.x_offset + new_w] = resized
        
        # 绘制已选点
        for i, (px, py) in enumerate(self.selected_points):
            disp_x = int(px * self.scale_factor + self.x_offset)
            disp_y = int(py * self.scale_factor + self.y_offset)
            cv2.circle(canvas, (disp_x, disp_y), 8, (0, 255, 0), -1)
            cv2.putText(canvas, str(i + 1), (disp_x + 12, disp_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # 转换为 QPixmap
        rgb_image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(pixmap)
        
        # 更新按钮状态
        self.confirm_btn.setEnabled(len(self.selected_points) == 4)
        self.info_label.setText(f"已选择 {len(self.selected_points)}/4 个角点")
        
    def on_mouse_click(self, event):
        """处理鼠标点击事件"""
        if len(self.selected_points) >= 4:
            return
            
        # 获取点击位置（相对于 QLabel 的坐标）
        x = event.pos().x()
        y = event.pos().y()
        
        # 计算图像区域
        h, w = self.original_image.shape[:2]
        img_w = w * self.scale_factor
        img_h = h * self.scale_factor
        
        print(f"点击位置: ({x}, {y})")
        print(f"图像区域: x[{self.x_offset}, {self.x_offset + img_w:.0f}], y[{self.y_offset}, {self.y_offset + img_h:.0f}]")
        print(f"原始图像尺寸: {w}x{h}, 缩放因子: {self.scale_factor:.3f}")
        
        # 检查点击是否在图像区域内
        if (self.x_offset <= x <= self.x_offset + img_w and
            self.y_offset <= y <= self.y_offset + img_h):
            
            # 计算原始图像坐标
            orig_x = int((x - self.x_offset) / self.scale_factor)
            orig_y = int((y - self.y_offset) / self.scale_factor)
            
            # 确保坐标在有效范围内
            orig_x = max(0, min(orig_x, w - 1))
            orig_y = max(0, min(orig_y, h - 1))
            
            self.selected_points.append((orig_x, orig_y))
            
            print(f"✓ 添加角点: ({orig_x}, {orig_y}), 共 {len(self.selected_points)} 个点")
            self.display_image()
        else:
            print(f"✗ 点击位置 ({x}, {y}) 不在图像区域内")
            
    def reset_points(self):
        """重置所有点"""
        self.selected_points = []
        self.display_image()
        print("重置所有点")
        
    def confirm_selection(self):
        """确认选择"""
        if len(self.selected_points) == 4:
            self.accept()
        else:
            QMessageBox.information(self, "提示", f"请选择4个角点（当前已选择{len(self.selected_points)}个）")
            
    def get_points(self):
        """返回选择的点"""
        return self.selected_points

# ===================== 原有线程类保持不变（优化EAST参数） =====================
class VideoOCRThread(QThread):
    """视频OCR线程"""
    frame_signal = pyqtSignal(QImage)  # 发送视频帧信号
    text_detected_signal = pyqtSignal(np.ndarray)  # 发送检测到文本的信号
    status_signal = pyqtSignal(str)  # 发送状态信息

    def __init__(self, detection_region=None):
        super().__init__()
        self.cap = None
        self.running = False
        self.detection_region = detection_region or (0.3, 0.3, 0.4, 0.4)  # 默认检测区域 (x, y, w, h) 比例
        self.text_presence_timer = 0
        self.text_present = False
        self.last_text_time = 0
        self.detection_threshold = 5  # 文本停留时间阈值（秒）

    def run(self):
        """主线程循环"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_signal.emit("无法打开摄像头")
            return

        self.running = True
        self.status_signal.emit("视频OCR已启动 - 等待文本进入检测区域...")

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            # 转换图像格式用于显示
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)

            # 发送帧信号
            self.frame_signal.emit(q_img)

            # 检测文本区域（新增EAST文本检测优化）
            self.detect_text_in_region(frame)

            # 短暂休眠以减少CPU占用
            self.msleep(30)

    def detect_text_in_region(self, frame):
        """检测指定区域内的文本（集成EAST文本检测器）"""
        h, w = frame.shape[:2]
        x = int(self.detection_region[0] * w)
        y = int(self.detection_region[1] * h)
        region_w = int(self.detection_region[2] * w)
        region_h = int(self.detection_region[3] * h)

        # 确保区域在图像范围内
        x = max(0, min(x, w - 10))
        y = max(0, min(y, h - 10))
        region_w = min(region_w, w - x)
        region_h = min(region_h, h - y)

        # 提取检测区域
        roi = frame[y:y + region_h, x:x + region_w]

        # 在帧上绘制检测区域
        cv2.rectangle(frame, (x, y), (x + region_w, y + region_h), (0, 255, 0), 2)
        cv2.putText(frame, "Detection Area", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # ========== 新增：EAST文本检测（优化阈值） ==========
        has_text = self.east_text_detection(roi)
        
        current_time = time.time()
        if has_text:
            if not self.text_present:
                self.text_present = True
                self.last_text_time = current_time
                self.status_signal.emit("检测到文本 - 开始计时...")
            else:
                # 检查文本是否停留足够长时间
                if current_time - self.last_text_time >= self.detection_threshold:
                    if not hasattr(self, 'text_captured') or not self.text_captured:
                        self.status_signal.emit(f"文本已停留{self.detection_threshold}秒 - 正在截图...")
                        self.text_detected_signal.emit(frame.copy())
                        self.text_captured = True
        else:
            if self.text_present:
                self.text_present = False
                self.text_captured = False
                self.status_signal.emit("文本已离开检测区域")

    def east_text_detection(self, image):
        """EAST文本检测器 - 优化阈值提升检测率"""
        try:
            height, width = image.shape[:2]
            # EAST要求输入尺寸为32的倍数
            new_width = (width // 32) * 32
            new_height = (height // 32) * 32
            resized = cv2.resize(image, (new_width, new_height))
            
            # 构建blob并前向传播
            blob = cv2.dnn.blobFromImage(resized, 1.0, (new_width, new_height),
                                        (123.68, 116.78, 103.94), swapRB=True, crop=False)
            
            net = cv2.dnn.readNet(EAST_MODEL_PATH)
            layer_names = [
                "feature_fusion/Conv_7/Sigmoid",
                "feature_fusion/concat_3"
            ]
            
            net.setInput(blob)
            scores, geometry = net.forward(layer_names)
            
            # 解析检测结果（降低置信度阈值）
            rectangles = []
            confidences = []
            for y in range(scores.shape[2]):
                scores_data = scores[0, 0, y, :]
                x0_data = geometry[0, 0, y, :]
                x1_data = geometry[0, 1, y, :]
                x2_data = geometry[0, 2, y, :]
                x3_data = geometry[0, 3, y, :]
                angles_data = geometry[0, 4, y, :]
                
                for x in range(scores.shape[3]):
                    score = scores_data[x]
                    if score < 0.3:  # 降低置信度阈值，避免漏检
                        continue
                    
                    # 计算坐标
                    offset_x = x * 4.0
                    offset_y = y * 4.0
                    angle = angles_data[x]
                    cos = np.cos(angle)
                    sin = np.sin(angle)
                    
                    h = x0_data[x] + x2_data[x]
                    w = x1_data[x] + x3_data[x]
                    
                    end_x = int(offset_x + cos * x1_data[x] + sin * x2_data[x])
                    end_y = int(offset_y - sin * x1_data[x] + cos * x2_data[x])
                    start_x = int(end_x - w)
                    start_y = int(end_y - h)
                    
                    rectangles.append((start_x, start_y, end_x, end_y))
                    confidences.append(float(score))
            
            # 非极大值抑制（降低阈值）
            indices = cv2.dnn.NMSBoxes(rectangles, confidences, 0.3, 0.2)
            return len(indices) > 0
        except Exception as e:
            print(f"EAST文本检测失败: {e}")
            # 降级使用原有轮廓检测
            gray_roi = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, binary_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            text_area = sum([cv2.contourArea(cnt) for cnt in contours if cv2.contourArea(cnt) > 50])
            roi_total_area = image.shape[0] * image.shape[1]
            text_ratio = text_area / roi_total_area if roi_total_area > 0 else 0
            return text_ratio > 0.01

    def stop(self):
        """停止视频捕获"""
        self.running = False
        if self.cap:
            self.cap.release()


class DocScanWindow(QMainWindow, Ui_DocScanWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.bind_signals()

        # 基础变量初始化
        self.original_image = None  # 原始图像
        self.processed_image = None  # 预处理后的图像（二值化）
        self.standard_text = None  # 标准文本
        self.selected_points = []  # 手动选点
        self.main_interface = None
        self.scale_factor = 1.0  # 图像缩放因子

        # 表格相关变量初始化
        self.table_region_image = None  # 标记表格区域的图像
        self.table_contours = None  # 表格轮廓
        self.table_cells = []  # 表格单元格坐标
        self.table_mask = None  # 表格掩码

        # 视频OCR相关初始化
        self.video_thread = None
        self.video_timer = QTimer()
        self.video_timer.timeout.connect(self.update_video_display)
        self.is_video_ocr_active = False
        
        # 模型加载标志
        self.models_loaded = False
        
    def _load_models(self, load_yolo=False):
        """延迟加载模型，避免导入时卡住"""
        global yolo_model, sr_model, YOLO
        
        # 加载YOLO模型（可选）
        if load_yolo and yolo_model is None:
            try:
                if YOLO is None:
                    from ultralytics import YOLO
                    print("ultralytics 加载成功")
                yolo_model = YOLO(YOLO_MODEL_PATH)
                print("YOLO模型加载成功")
            except Exception as e:
                print(f"YOLO模型加载失败: {e}")
                yolo_model = None
        
        # 加载超分辨率模型
        if sr_model is None:
            sr_model = load_super_resolution_model(EDSR_MODEL_PATH)
        
        # 加载 Real-ESRGAN 模型
        global realesrgan_upscaler
        if realesrgan_upscaler is None:
            try:
                realesrgan_upscaler = get_realesrgan_upscaler()
                print("Real-ESRGAN 模型加载成功")
            except Exception as e:
                print(f"Real-ESRGAN 模型加载失败: {e}")
                realesrgan_upscaler = None
        
        # 设置模型加载标志
        self.models_loaded = True

    def correct_skew_limited(self, image, max_angle=10):
        """改进的倾斜校正，增加对低对比度图像的支持，优化角度检测"""
        # 对低对比度图像进行预处理
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # 增强对比度
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # 二值化，使用Otsu阈值
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 形态学操作，增强文本区域
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # 边缘检测，降低阈值以检测更多边缘
        edges = cv2.Canny(dilated, 30, 120, apertureSize=3)
        
        # 霍夫变换检测直线，降低阈值以检测更多直线
        lines = cv2.HoughLines(edges, 1, np.pi/180, 80)
        
        if lines is None or len(lines) == 0:
            # 备用方案：使用最小面积矩形检测
            print("霍夫变换未检测到直线，使用最小面积矩形检测")
            coords = np.column_stack(np.where(binary > 0))
            if len(coords) > 0:
                angle = cv2.minAreaRect(coords)[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle
                
                if abs(angle) < max_angle and abs(angle) > 0.2:
                    print(f"最小面积矩形检测到倾斜角度: {angle:.2f}°")
                    (h, w) = gray.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                    return rotated
            print("未检测到倾斜角度，跳过校正")
            return gray
        
        # 计算角度
        angles = []
        for line in lines:
            rho, theta = line[0]
            angle = np.degrees(theta)
            # 转换为相对于水平方向的角度
            if angle > 90:
                angle = angle - 180
            # 只考虑接近水平的角度
            if abs(angle) < max_angle:
                angles.append(angle)
        
        if len(angles) == 0:
            print("未找到有效的倾斜角度，跳过校正")
            return gray
        
        # 使用中位数角度，避免异常值影响
        median_angle = np.median(angles)
        
        # 如果角度很小，不需要校正
        if abs(median_angle) < 0.2:
            print(f"倾斜角度 {median_angle:.2f}° 很小，跳过校正")
            return gray
        
        print(f"检测到倾斜角度: {median_angle:.2f}°，进行校正")
        
        # 旋转图像
        (h, w) = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated

    def bind_signals(self):
        """绑定所有按钮信号与槽函数"""
        # 基础功能按钮
        self.btn_back_beauty.clicked.connect(self.back_to_main)
        self.btn_open_doc.clicked.connect(self.open_document)
        self.btn_doc_correct.clicked.connect(self.correct_document)
        self.btn_ocr_recognize.clicked.connect(self.recognize_text)
        self.btn_acc_test.clicked.connect(self.calculate_accuracy)
        self.btn_save_result.clicked.connect(self.save_results)
        self.btn_select_standard.clicked.connect(self.load_standard_text)

        # 表格功能按钮
        self.btn_detect_table.clicked.connect(self.detect_table_region)
        self.btn_extract_table_text.clicked.connect(self.extract_table_text)

        # 视频OCR功能按钮
        self.btn_start_video_ocr.clicked.connect(self.start_video_ocr)
        self.btn_stop_video_ocr.clicked.connect(self.stop_video_ocr)

    def back_to_main(self):
        try:
            from main_interface import MainInterface
            if self.main_interface is None:
                self.main_interface = MainInterface()
            self.main_interface.show()
            self.hide()
        except ImportError:
            QMessageBox.information(self, "提示", "未找到主界面模块，程序将退出")
            self.close()

    def open_document(self):
        """打开文档图像"""
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择文档图像", "", "图像文件 (*.png *.jpg *.jpeg *.bmp)"
            )

            if file_path:
                # 尝试读取图像
                self.original_image = cv2.imread(file_path)
                if self.original_image is not None:
                    # 直接显示原始图像，不进行超分辨率增强，加快加载速度
                    self.display_image(self.original_image, self.lbl_doc_original)
                    self.lbl_status.setText(f"已加载图像: {os.path.basename(file_path)}")
                    # 重置所有处理状态
                    self.processed_image = None
                    self.table_region_image = None
                    self.table_contours = None
                    self.table_cells = []
                    self.lbl_doc_processed.setText("处理后文档图像")
                    self.txt_ocr_result.clear()
                    self.txt_table_result.clear()
                    self.selected_points = []
                else:
                    QMessageBox.warning(self, "错误", "无法读取选中的图像文件")
                    self.lbl_status.setText("加载图像失败")
        except Exception as e:
            print(f"打开文档时出错: {e}")
            QMessageBox.critical(self, "错误", f"打开文档时出错: {str(e)}")
            self.lbl_status.setText("加载图像失败")

    def display_image(self, cv_image, label):
        """在QLabel中显示OpenCV图像，保持比例不扭曲"""
        # 处理灰度图像
        if len(cv_image.shape) == 2:
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
        else:
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

        # 计算缩放比例
        h, w, c = rgb_image.shape
        label_w = label.width()
        label_h = label.height()
        scale = min(label_w / w, label_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # 缩放并转换为QImage
        resized_image = cv2.resize(rgb_image, (new_w, new_h))
        q_image = QImage(resized_image.data, new_w, new_h, new_w * c, QImage.Format_RGB888)

        # 显示图像
        label.setPixmap(QPixmap.fromImage(q_image))
        label.setAlignment(Qt.AlignCenter)

    def _resize_for_window(self, image, window_width=1000, window_height=800):
        """调整图像大小以适应固定窗口"""
        h, w = image.shape[:2]
        scale_width = window_width / w
        scale_height = window_height / h
        self.scale_factor = min(scale_width, scale_height)

        new_w = int(w * self.scale_factor)
        new_h = int(h * self.scale_factor)
        resized = cv2.resize(image, (new_w, new_h))

        # 创建空白画布并居中显示
        canvas = np.ones((window_height, window_width, 3), dtype=np.uint8) * 255
        x_offset = (window_width - new_w) // 2
        y_offset = (window_height - new_h) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        return canvas, x_offset, y_offset

    def select_corner_points(self, image):
        """手动选择文档四个角点 - 使用 Qt 对话框"""
        # 使用 Qt 对话框替代 OpenCV 窗口
        dialog = CornerSelectionDialog(image, self)
        
        if dialog.exec_() == QDialog.Accepted:
            self.selected_points = dialog.get_points()
            print(f"完成选择，共 {len(self.selected_points)} 个点: {self.selected_points}")
            return self.selected_points
        else:
            print("用户取消了选择")
            return []

    def correct_document(self):
        """文档校正与预处理（修复选点颠倒/翻转问题）"""
        try:
            if self.original_image is None:
                QMessageBox.warning(self, "警告", "请先打开文档图像")
                return

            self.lbl_status.setText("正在校正文档...")
            QApplication.processEvents()  # 更新UI
            
            points = self.select_corner_points(self.original_image)

            if len(points) != 4:
                self.lbl_status.setText("角点选择不完整，校正失败")
                return

            print(f"原始选择的点: {points}")
            print(f"原始图像尺寸: {self.original_image.shape}")

            # 验证点坐标是否在图像范围内
            img_h, img_w = self.original_image.shape[:2]
            for i, (x, y) in enumerate(points):
                if x < 0 or x >= img_w or y < 0 or y >= img_h:
                    QMessageBox.warning(self, "警告", f"第{i+1}个点 ({x}, {y}) 超出图像范围！\n图像尺寸: {img_w}x{img_h}")
                    self.lbl_status.setText("角点坐标无效，校正失败")
                    return

            # ====================== 核心修复：强制按 左上→右上→右下→左下 排序 ======================
            points = np.array(points, dtype=np.float32)
            
            # 使用更可靠的排序方法
            # 首先按y坐标排序，分成上下两部分
            y_sorted = points[np.argsort(points[:, 1])]
            
            # 上半部分的两个点（y坐标较小）
            top_two = y_sorted[:2]
            # 下半部分的两个点（y坐标较大）
            bottom_two = y_sorted[2:]
            
            # 在上半部分中，按x坐标排序，左边是左上，右边是右上
            top_two_sorted = top_two[np.argsort(top_two[:, 0])]
            top_left = top_two_sorted[0]
            top_right = top_two_sorted[1]
            
            # 在下半部分中，按x坐标排序，左边是左下，右边是右下
            bottom_two_sorted = bottom_two[np.argsort(bottom_two[:, 0])]
            bottom_left = bottom_two_sorted[0]
            bottom_right = bottom_two_sorted[1]
            
            # 按顺序组合：左上、右上、右下、左下
            ordered_points = np.float32([
                top_left,
                top_right,
                bottom_right,
                bottom_left
            ])

            print(f"排序后的点: {ordered_points}")
            print(f"左上: {top_left}, 右上: {top_right}, 右下: {bottom_right}, 左下: {bottom_left}")

            # 计算目标宽高
            width1 = np.linalg.norm(ordered_points[0] - ordered_points[1])
            width2 = np.linalg.norm(ordered_points[2] - ordered_points[3])
            width = max(int(width1), int(width2))

            height1 = np.linalg.norm(ordered_points[1] - ordered_points[2])
            height2 = np.linalg.norm(ordered_points[0] - ordered_points[3])
            height = max(int(height1), int(height2))

            print(f"目标尺寸: {width}x{height}")

            # 限制最大尺寸，避免内存问题
            max_size = 5000
            if width > max_size or height > max_size:
                QMessageBox.warning(self, "警告", f"计算出的目标尺寸 ({width}x{height}) 过大！\n请重新选择角点。")
                self.lbl_status.setText("目标尺寸过大，校正失败")
                return

            # 目标标准矩形（绝对正向）
            pts2 = np.float32([
                [0, 0],
                [width, 0],
                [width, height],
                [0, height]
            ])

            # 透视变换
            matrix = cv2.getPerspectiveTransform(ordered_points, pts2)
            corrected = cv2.warpPerspective(self.original_image, matrix, (width, height))
            
            # 检测并校正图像方向
            # 使用多策略方向检测算法
            h, w = corrected.shape[:2]
            
            # 策略1：分析图像中心区域的边缘方向
            center_region = corrected[h//4:3*h//4, w//4:3*w//4]
            gray = cv2.cvtColor(center_region, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, 80)  # 降低阈值以检测更多直线
            
            direction_score = 0  # 方向得分，正数表示正向，负数表示倒置
            
            if lines is not None:
                angles = []
                for line in lines:
                    rho, theta = line[0]
                    angle = np.degrees(theta)
                    if angle > 90:
                        angle = angle - 180
                    if abs(angle) < 45:  # 考虑更广泛的角度范围
                        angles.append(angle)
                
                if len(angles) > 0:
                    avg_angle = np.mean(angles)
                    print(f"检测到平均直线角度: {avg_angle:.2f}°")
                    # 接近水平的直线表示正向，接近垂直的表示可能倒置
                    if abs(avg_angle) < 30:
                        direction_score += 1
                    else:
                        direction_score -= 1
            
            # 策略2：基于文字特征的梯度分析
            top_half = corrected[0:h//2, :]
            bottom_half = corrected[h//2:h, :]
            
            top_gray = cv2.cvtColor(top_half, cv2.COLOR_BGR2GRAY)
            bottom_gray = cv2.cvtColor(bottom_half, cv2.COLOR_BGR2GRAY)
            
            top_gradient = np.mean(np.abs(np.diff(top_gray, axis=0)))
            bottom_gradient = np.mean(np.abs(np.diff(bottom_gray, axis=0)))
            
            # 正常情况下，上半部分的梯度应该大于下半部分（因为文字通常在文档上部）
            if top_gradient > bottom_gradient * 1.2:
                direction_score += 1
            elif bottom_gradient > top_gradient * 1.2:
                direction_score -= 1
            
            # 策略3：基于亮度分布的分析
            top_brightness = np.mean(top_gray)
            bottom_brightness = np.mean(bottom_gray)
            
            # 正常情况下，文档上部通常更亮（因为文字更多）
            if top_brightness > bottom_brightness * 1.1:
                direction_score += 1
            elif bottom_brightness > top_brightness * 1.1:
                direction_score -= 1
            
            # 策略4：基于边缘密度的分析
            top_edges = cv2.Canny(top_gray, 50, 150)
            bottom_edges = cv2.Canny(bottom_gray, 50, 150)
            
            top_edge_density = np.sum(top_edges > 0) / (top_gray.shape[0] * top_gray.shape[1])
            bottom_edge_density = np.sum(bottom_edges > 0) / (bottom_gray.shape[0] * bottom_gray.shape[1])
            
            # 正常情况下，文档上部的边缘密度应该大于下部
            if top_edge_density > bottom_edge_density * 1.2:
                direction_score += 1
            elif bottom_edge_density > top_edge_density * 1.2:
                direction_score -= 1
            
            print(f"方向检测得分: {direction_score}")
            
            # 根据综合得分判断是否需要校正
            if direction_score < -1:  # 多个策略都认为是倒置
                print("综合检测到图像倒置，进行校正...")
                corrected = cv2.flip(corrected, 0)
                print("图像已校正")
            elif direction_score > 1:  # 多个策略都认为是正向
                print("图像方向正确，无需校正")
            else:
                print("方向检测结果不确定，保持当前方向")
            
            # 保存校正后的原始图像，用于OCR
            self.corrected_image = corrected.copy()

            # ====================== 快速高质量图像处理 ======================
            # 使用 OpenCV 高质量方法进行图像处理，速度更快
            print("使用 OpenCV 高质量图像处理...")
            
            # 计时开始
            import time
            start_time = time.time()
            
            # 步骤1：图像缩放（只在需要时）
            h, w = corrected.shape[:2]
            min_dimension = 1200  # 最小边长
            if min(h, w) < min_dimension:
                scale_factor = min_dimension / min(h, w)
                new_h = int(h * scale_factor)
                new_w = int(w * scale_factor)
                corrected = cv2.resize(corrected, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
                print(f"图像已放大到: {corrected.shape[1]}x{corrected.shape[0]}")
            
            # 步骤2：获取自适应处理参数
            params = get_adaptive_processing_params(corrected)
            
            # 步骤3：转换为灰度图（减少后续处理的计算量）
            corrected_gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
            
            # 步骤4：倾斜校正
            corrected = self.correct_skew_limited(corrected_gray)
            
            # 步骤5：高效预处理流程
            print("使用高效预处理方法")
            
            # 1. 自适应去噪（根据噪声水平调整）
            # 只在噪声水平高时使用计算密集的fastNlMeansDenoising
            if params['denoise_h'] > 5:
                corrected = cv2.fastNlMeansDenoising(corrected, None, h=params['denoise_h'], templateWindowSize=7, searchWindowSize=21)
            else:
                # 使用更快速的高斯模糊
                corrected = cv2.GaussianBlur(corrected, (3, 3), 0)
            print("已应用去噪")
            
            # 2. 局部对比度增强（CLAHE）- 使用自适应参数
            clahe = cv2.createCLAHE(clipLimit=params['clahe_clip'], tileGridSize=(8,8))
            corrected = clahe.apply(corrected)
            print("已应用自适应直方图均衡化")
            
            # 3. 自适应锐化（增强边缘）
            if params['sharpen_strength'] > 0.5:
                kernel_sharpen = np.array([[-1,-1,-1],
                                           [-1, 9,-1],
                                           [-1,-1,-1]]) * params['sharpen_strength']
                sharpened = cv2.filter2D(corrected, -1, kernel_sharpen)
                # 混合原图和锐化图（保留细节，减少噪点）
                corrected = cv2.addWeighted(corrected, 0.7, sharpened, 0.3, 0)
                print("已应用锐化增强")
            
            # 4. 调整对比度和亮度
            if params['contrast_alpha'] != 1.0 or params['brightness_beta'] != 0:
                corrected = cv2.convertScaleAbs(corrected, alpha=params['contrast_alpha'], beta=params['brightness_beta'])
                print("已调整对比度和亮度")
            
            # 5. 保存处理后的灰度图像（不二值化，保留更多细节）
            self.processed_image = corrected
            
            # 计时结束
            processing_time = time.time() - start_time
            print(f"图像处理完成，输出尺寸: {corrected.shape[1]}x{corrected.shape[0]}")
            print(f"处理时间: {processing_time:.2f}秒")
            
            # 6. 创建用于显示的二值化版本（使用智能二值化方法）
            binary_display = adaptive_binarization(corrected)
            
            # 7. 轻微形态学操作，去除小噪点（如果需要）
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            binary_display = cv2.morphologyEx(binary_display, cv2.MORPH_OPEN, kernel)
            binary_display = cv2.morphologyEx(binary_display, cv2.MORPH_CLOSE, kernel)

            self.display_image(cv2.cvtColor(binary_display, cv2.COLOR_GRAY2BGR), self.lbl_doc_processed)
            self.lbl_status.setText("文档校正完成（方向已固定为正向）")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"文档校正失败:\n{str(e)}")
            self.lbl_status.setText(f"校正失败: {str(e)}")
            import traceback
            traceback.print_exc()

    def load_standard_text(self):
        """加载标准文本文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择标准文本文件", "", "文本文件 (*.txt)"
        )

        if file_path:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.standard_text = f.read()
                self.lbl_standard_text.setText(f"{os.path.basename(file_path)}")
                self.lbl_status.setText(f"已加载标准文本: {os.path.basename(file_path)}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"无法读取文件: {str(e)}")
                self.standard_text = None

    def recognize_text(self):
        """通用文字识别 - 整合所有优化策略"""
        try:
            # 1. 前置检查
            if self.processed_image is None:
                QMessageBox.warning(self, "警告", "请先完成【文档校正】再识别！")
                return

            # 2. 提示正在识别
            self.lbl_status.setText("正在识别文字，请稍候...")
            QApplication.processEvents()

            # 3. 获取文本区域 - 使用原始校正图像（非二值化）
            # 二值化图像可能导致文字信息丢失，使用灰度图效果更好
            if hasattr(self, 'corrected_image') and self.corrected_image is not None:
                # 如果有校正后的原始图像，使用它
                ocr_image = self.corrected_image.copy()
                print(f"使用校正后的原始图像，尺寸: {ocr_image.shape}")
            else:
                # 否则使用处理后的图像
                ocr_image = cv2.cvtColor(self.processed_image, cv2.COLOR_GRAY2BGR)
                print(f"使用处理后的图像，尺寸: {ocr_image.shape}")

            # 4. 选择OCR引擎
            recognized_text = ""
            if paddleocr_available:
                # 使用 PaddleOCR
                print("使用 PaddleOCR 进行识别...")
                try:
                    # 禁用模型源检查，加快模型加载
                    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
                    
                    # 只在需要时初始化 PaddleOCR
                    print("初始化 PaddleOCR...")
                    try:
                        # 第一次尝试：使用基本配置
                        ocr = PaddleOCR(
                            lang='ch',
                            use_gpu=False,
                            show_log=False
                        )
                    except Exception as e1:
                        print(f"第一次初始化失败: {e1}")
                        try:
                            # 第二次尝试：使用更简单的配置
                            ocr = PaddleOCR(
                                lang='ch',
                                use_gpu=False,
                                det_model_dir=None,
                                rec_model_dir=None,
                                cls_model_dir=None,
                                show_log=False
                            )
                        except Exception as e2:
                            print(f"第二次初始化失败: {e2}")
                            # 第三次尝试：最简配置
                            ocr = PaddleOCR(
                                lang='ch',
                                use_gpu=False,
                                enable_mkldnn=False,
                                show_log=False
                            )
                    
                    print("PaddleOCR 初始化成功，开始识别...")
                    result = ocr.ocr(ocr_image)
                    print(f"PaddleOCR 返回结果类型: {type(result)}")
                    
                    # 处理识别结果
                    if result and len(result) > 0:
                        for line in result:
                            if line and len(line) > 0:
                                for word_info in line:
                                    if len(word_info) > 1 and word_info[1] and len(word_info[1]) > 0:
                                        text = word_info[1][0]
                                        recognized_text += text + " "
                    
                    print(f"PaddleOCR 识别结果: {recognized_text[:100]}...")
                except Exception as e:
                    print(f"PaddleOCR 识别失败: {e}")
                    import traceback
                    traceback.print_exc()
                    # 失败后切换到 Tesseract
                    print("切换到 Tesseract OCR...")
                    if not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
                        QMessageBox.critical(self, "错误", 
                            "未找到Tesseract-OCR！\n"
                            "请安装并正确配置路径：\n"
                            + pytesseract.pytesseract.tesseract_cmd)
                        return
                    
                    # 使用 Tesseract
                    print("使用 Tesseract OCR 进行识别...")
                    
                    # 更好的图像预处理流程
                    # 1. 转为灰度图
                    ocr_roi = cv2.cvtColor(ocr_image, cv2.COLOR_BGR2GRAY)
                    
                    # 2. 缩放图像到合适大小（Tesseract 对 300 DPI 左右效果最好）
                    h, w = ocr_roi.shape
                    target_dpi = 300
                    current_dpi = 72  # 假设原始图像为 72 DPI
                    scale_factor = target_dpi / current_dpi
                    if scale_factor > 1.5:  # 如果图像太小，进行放大
                        new_h = int(h * scale_factor)
                        new_w = int(w * scale_factor)
                        ocr_roi = cv2.resize(ocr_roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                        print(f"图像已缩放到: {new_w}x{new_h}")
                    
                    # 3. 轻度去噪
                    ocr_roi = cv2.fastNlMeansDenoising(ocr_roi, None, h=5, templateWindowSize=7, searchWindowSize=21)
                    
                    # 4. 自适应二值化（对中文文档效果更好）
                    ocr_roi = cv2.adaptiveThreshold(ocr_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                    cv2.THRESH_BINARY, 15, 10)
                    
                    # 5. 轻微形态学操作，去除噪点
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                    ocr_roi = cv2.morphologyEx(ocr_roi, cv2.MORPH_OPEN, kernel)
                    
                    # 优化 Tesseract 配置
                    # --oem 1: 使用 LSTM 引擎
                    # --psm 6: 假设是单个统一的文本块
                    # -l chi_sim+eng: 使用简体中文和英文语言包
                    # -c tessedit_char_whitelist: 限制字符集，只识别中英文和数字
                    custom_config = r'--oem 1 --psm 6 -l chi_sim+eng --dpi 300 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ一二三四五六七八九零百千万亿个是了我在有他这为之大来以个中上们到说国和出也要时年就那得会可对而都机自能好用家发如方成多法学行种经第然过所业还本电进下都天面理等位作里社看高很名真常队提样走情物解者种问头意只比或公被没前最样但分从当系期些第开美总定它活各其外样文话加新无政将等'

                    # 对整个图像进行识别
                    recognized_text = pytesseract.image_to_string(ocr_roi, config=custom_config)
                    print(f"Tesseract 识别结果: {recognized_text[:100]}...")
            else:
                # 使用 Tesseract
                if not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
                    QMessageBox.critical(self, "错误", 
                        "未找到Tesseract-OCR！\n"
                        "请安装并正确配置路径：\n"
                        + pytesseract.pytesseract.tesseract_cmd)
                    return
                
                print("使用 Tesseract OCR 进行识别...")
                
                # 更好的图像预处理流程
                # 1. 转为灰度图
                ocr_roi = cv2.cvtColor(ocr_image, cv2.COLOR_BGR2GRAY)
                
                # 2. 缩放图像到合适大小（Tesseract 对 300 DPI 左右效果最好）
                h, w = ocr_roi.shape
                target_dpi = 300
                current_dpi = 72  # 假设原始图像为 72 DPI
                scale_factor = target_dpi / current_dpi
                if scale_factor > 1.5:  # 如果图像太小，进行放大
                    new_h = int(h * scale_factor)
                    new_w = int(w * scale_factor)
                    ocr_roi = cv2.resize(ocr_roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                    print(f"图像已缩放到: {new_w}x{new_h}")
                
                # 3. 轻度去噪
                ocr_roi = cv2.fastNlMeansDenoising(ocr_roi, None, h=5, templateWindowSize=7, searchWindowSize=21)
                
                # 4. 自适应二值化（对中文文档效果更好）
                ocr_roi = cv2.adaptiveThreshold(ocr_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                cv2.THRESH_BINARY, 15, 10)
                
                # 5. 轻微形态学操作，去除噪点
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                ocr_roi = cv2.morphologyEx(ocr_roi, cv2.MORPH_OPEN, kernel)
                
                # 优化 Tesseract 配置
                custom_config = r'--oem 1 --psm 6 -l chi_sim+eng --dpi 300 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ一二三四五六七八九零百千万亿个是了我在有他这为之大来以个中上们到说国和出也要时年就那得会可对而都机自能好用家发如方成多法学行种经第然过所业还本电进下都天面理等位作里社看高很名真常队提样走情物解者种问头意只比或公被没前最样但分从当系期些第开美总定它活各其外样文话加新无政将等'

                # 对整个图像进行识别
                recognized_text = pytesseract.image_to_string(ocr_roi, config=custom_config)
                print(f"Tesseract 识别结果: {recognized_text[:100]}...")

            # 5. 后处理优化
            recognized_text = post_process_text(recognized_text)
            # 6. 词典纠错（可选）
            try:
                recognized_text = correct_text_with_dict(recognized_text)
            except Exception as e:
                print(f"词典纠错失败，使用原始识别结果：{e}")

            # 7. 显示结果
            self.txt_ocr_result.setText(recognized_text.strip())
            if paddleocr_available:
                self.lbl_status.setText("文字识别完成 ✅（使用 PaddleOCR）")
            else:
                self.lbl_status.setText("文字识别完成 ✅（使用 Tesseract）")

        except Exception as e:
            QMessageBox.critical(self, "识别失败", f"错误信息：\n{str(e)}")
            self.lbl_status.setText("文字识别失败 ❌")
            print(f"OCR识别异常：{e}")

    def get_east_text_regions(self, image):
        """使用EAST检测器获取文本区域坐标（优化版）"""
        try:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            height, width = image.shape[:2]
            new_width = (width // 32) * 32
            new_height = (height // 32) * 32
            resized = cv2.resize(image, (new_width, new_height))
            
            blob = cv2.dnn.blobFromImage(resized, 1.0, (new_width, new_height),
                                        (123.68, 116.78, 103.94), swapRB=True, crop=False)
            
            net = cv2.dnn.readNet(EAST_MODEL_PATH)
            layer_names = [
                "feature_fusion/Conv_7/Sigmoid",
                "feature_fusion/concat_3"
            ]
            
            net.setInput(blob)
            scores, geometry = net.forward(layer_names)
            
            rectangles = []
            confidences = []
            for y in range(scores.shape[2]):
                scores_data = scores[0, 0, y, :]
                x0_data = geometry[0, 0, y, :]
                x1_data = geometry[0, 1, y, :]
                x2_data = geometry[0, 2, y, :]
                x3_data = geometry[0, 3, y, :]
                angles_data = geometry[0, 4, y, :]
                
                for x in range(scores.shape[3]):
                    score = scores_data[x]
                    if score < 0.3:  # 降低阈值
                        continue
                    
                    offset_x = x * 4.0
                    offset_y = y * 4.0
                    angle = angles_data[x]
                    cos = np.cos(angle)
                    sin = np.sin(angle)
                    
                    h = x0_data[x] + x2_data[x]
                    w = x1_data[x] + x3_data[x]
                    
                    end_x = int(offset_x + cos * x1_data[x] + sin * x2_data[x])
                    end_y = int(offset_y - sin * x1_data[x] + cos * x2_data[x])
                    start_x = int(end_x - w)
                    start_y = int(end_y - h)
                    
                    # 缩放回原图像尺寸
                    scale_x = width / new_width
                    scale_y = height / new_height
                    start_x = int(start_x * scale_x)
                    start_y = int(start_y * scale_y)
                    end_x = int(end_x * scale_x)
                    end_y = int(end_y * scale_y)
                    
                    rectangles.append((start_x, start_y, end_x, end_y))
                    confidences.append(float(score))
            
            indices = cv2.dnn.NMSBoxes(rectangles, confidences, 0.3, 0.2)
            text_regions = []
            for i in indices:
                i = i[0] if isinstance(i, (list, np.ndarray)) else i
                text_regions.append(rectangles[i])
            return text_regions
        except Exception as e:
            print(f"EAST文本区域提取失败: {e}")
            return []

    def calculate_accuracy(self):
        """计算字符级准确率"""
        if self.processed_image is None:
            QMessageBox.warning(self, "警告", "请先校正文档图像")
            return

        if self.standard_text is None:
            QMessageBox.warning(self, "警告", "请先加载标准文本文件")
            return

        recognized_text = self.txt_ocr_result.toPlainText()
        if not recognized_text:
            self.recognize_text()
            recognized_text = self.txt_ocr_result.toPlainText()
            if not recognized_text:
                QMessageBox.warning(self, "警告", "无法获取识别结果")
                return

        def preprocess_text(text):
            """文本预处理"""
            text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9.,!?;:\'\"()\[\]{}]', '', text)
            return text.lower()

        standard = preprocess_text(self.standard_text)
        recognized = preprocess_text(recognized_text)

        max_len = max(len(standard), len(recognized))
        if max_len == 0:
            self.lbl_acc_display.setText("0%")
            return

        try:
            distance = Levenshtein.distance(standard, recognized)
            accuracy = (1 - distance / max_len) * 100
            self.lbl_acc_display.setText(f"{accuracy:.2f}%")
        except ImportError:
            QMessageBox.warning(self, "警告", "请安装python-Levenshtein库：pip install python-Levenshtein")
            self.lbl_acc_display.setText("字符准确率：计算失败")

        self.lbl_status.setText("准确率计算完成")

    def save_results(self):
        """保存识别结果"""
        if not self.txt_ocr_result.toPlainText() and not self.txt_table_result.toPlainText():
            QMessageBox.warning(self, "警告", "没有可保存的识别结果")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存识别结果", "", "文本文件 (*.txt)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    # 保存通用OCR结果
                    f.write("=== 通用文字识别结果 ===\n")
                    f.write(self.txt_ocr_result.toPlainText() + "\n\n")
                    # 保存表格识别结果
                    f.write("=== 表格文字提取结果 ===\n")
                    f.write(self.txt_table_result.toPlainText())

                # 保存处理后的图像
                if self.processed_image is not None:
                    reply = QMessageBox.question(
                        self, "提示", "是否同时保存处理后的图像？",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No
                    )
                    if reply == QMessageBox.Yes:
                        img_path = os.path.splitext(file_path)[0] + ".png"
                        cv2.imwrite(img_path, self.processed_image)

                self.lbl_status.setText(f"结果已保存至: {file_path}")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"保存文件失败: {str(e)}")

    # ===================== 表格检测与提取核心功能（YOLO优化） =====================
    def _detect_table_by_contour(self):
        """使用传统轮廓检测方法检测表格"""
        # 原有轮廓检测逻辑
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(self.processed_image, kernel, iterations=2)
        eroded = cv2.erode(dilated, kernel, iterations=1)
        contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        table_contours = []
        min_table_area = 5000
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_table_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / float(h)
                if 0.2 < aspect_ratio < 5.0:
                    table_contours.append(cnt)
        
        if not table_contours:
            QMessageBox.information(self, "提示", "未检测到表格区域")
            self.lbl_status.setText("表格检测完成：未发现表格")
            return
        
        # 绘制表格轮廓
        self.table_contours = table_contours
        self.table_region_image = cv2.cvtColor(self.processed_image, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(self.table_region_image, table_contours, -1, (0, 255, 0), 2)
        
        # 显示检测结果
        self.display_image(self.table_region_image, self.lbl_doc_processed)
        self.lbl_status.setText(f"表格检测完成：共检测到 {len(table_contours)} 个表格区域")
    
    def detect_table_region(self):
        """检测表格区域并标记（YOLOv8替代原轮廓检测）"""
        # 检查预处理图像
        if self.processed_image is None:
            QMessageBox.warning(self, "警告", "请先完成文档校正和预处理")
            return

        self.lbl_status.setText("正在检测表格区域（YOLOv8）...")
        
        # ========== 加载YOLO模型 ==========
        self._load_models(load_yolo=True)
        
        # 检查模型是否加载成功
        global yolo_model
        if yolo_model is None:
            QMessageBox.warning(self, "警告", "YOLO模型加载失败，将使用传统轮廓检测")
            self.lbl_status.setText("YOLO模型加载失败，使用传统轮廓检测...")
            # 直接使用传统轮廓检测
            self._detect_table_by_contour()
            return

        # ========== YOLOv8表格检测 ==========
        # 转换为RGB格式（YOLO要求）
        if len(self.processed_image.shape) == 2:
            input_image = cv2.cvtColor(self.processed_image, cv2.COLOR_GRAY2BGR)
        else:
            input_image = self.processed_image.copy()

        # YOLO推理（过滤表格相关类别）
        results = yolo_model.predict(input_image, conf=0.5)
        
        # 提取表格轮廓
        table_contours = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # 过滤表格类别（可根据实际训练模型调整类别ID）
                cls_id = int(box.cls[0])
                # YOLOv8默认类别中表格可能属于"table"（需根据自定义训练调整）
                # 如使用通用模型，可通过坐标/比例筛选表格特征区域
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1
                # 筛选表格特征（宽高比、面积）
                if 0.2 < (w/h) < 5.0 and w*h > 5000:
                    table_contours.append(np.array([[x1,y1], [x2,y1], [x2,y2], [x1,y2]]))

        # 兼容原有逻辑：如YOLO未检测到，降级使用轮廓检测
        if not table_contours:
            self.lbl_status.setText("YOLO未检测到表格，使用传统轮廓检测...")
            self._detect_table_by_contour()
            return

        # 绘制表格轮廓
        self.table_contours = table_contours
        self.table_region_image = cv2.cvtColor(self.processed_image, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(self.table_region_image, table_contours, -1, (0, 255, 0), 2)

        # 显示检测结果
        self.display_image(self.table_region_image, self.lbl_doc_processed)
        self.lbl_status.setText(f"表格检测完成：共检测到 {len(table_contours)} 个表格区域")

    def extract_table_text(self):
        """提取表格文本（使用PaddleOCR优化识别率和速度）"""
        if not self.table_contours:
            QMessageBox.warning(self, "警告", "请先检测表格区域")
            return

        self.lbl_status.setText("正在提取表格文本（PaddleOCR）...")
        QApplication.processEvents()

        # 检查PaddleOCR是否可用
        if not paddleocr_available:
            QMessageBox.warning(self, "警告", "PaddleOCR不可用，请检查安装")
            self.lbl_status.setText("PaddleOCR不可用")
            return

        table_text = ""
        
        try:
            # 禁用模型源检查，加快模型加载
            os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
            
            # 初始化PaddleOCR（只初始化一次）
            print("初始化PaddleOCR用于表格识别...")
            ocr = PaddleOCR(
                lang='ch',
                use_gpu=False,
                show_log=False,
                det_db_thresh=0.3,  # 降低检测阈值，提高召回率
                det_db_box_thresh=0.5,
                rec_batch_num=6     # 批处理数量，平衡速度和内存
            )
            print("PaddleOCR初始化成功")
            
            # 遍历每个表格区域
            for i, contour in enumerate(self.table_contours):
                table_text += f"=== 表格 {i+1} ===\n"
                
                # 获取表格边界框
                x, y, w, h = cv2.boundingRect(contour)
                table_roi = self.processed_image[y:y+h, x:x+w]
                
                # 表格区域预处理（轻量级）
                # 1. 轻微降噪
                table_roi_denoised = cv2.fastNlMeansDenoising(table_roi, None, h=3)
                # 2. 增强对比度
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                table_roi_enhanced = clahe.apply(table_roi_denoised)
                
                # 使用PaddleOCR直接识别整个表格区域
                print(f"识别表格 {i+1}...")
                result = ocr.ocr(table_roi_enhanced)
                
                # 提取识别结果并按位置排序
                cell_data = []
                if result and len(result) > 0:
                    for line in result:
                        if line and len(line) > 0:
                            for word_info in line:
                                if len(word_info) > 1 and word_info[1] and len(word_info[1]) > 0:
                                    # 获取文本和位置信息
                                    box = word_info[0]  # 文本框坐标
                                    text = word_info[1][0]  # 文本内容
                                    confidence = word_info[1][1]  # 置信度
                                    
                                    # 计算中心点
                                    center_x = sum([p[0] for p in box]) / 4
                                    center_y = sum([p[1] for p in box]) / 4
                                    
                                    cell_data.append({
                                        'text': text,
                                        'confidence': confidence,
                                        'center_x': center_x,
                                        'center_y': center_y,
                                        'box': box
                                    })
                
                # 按行排序（先按y坐标分组，再按x坐标排序）
                if cell_data:
                    # 按y坐标排序
                    cell_data.sort(key=lambda x: x['center_y'])
                    
                    # 分组为行（y坐标相近的为一行）
                    rows = []
                    current_row = [cell_data[0]]
                    row_threshold = h * 0.15  # 行间距阈值
                    
                    for cell in cell_data[1:]:
                        if abs(cell['center_y'] - current_row[0]['center_y']) < row_threshold:
                            current_row.append(cell)
                        else:
                            # 按x坐标排序当前行
                            current_row.sort(key=lambda x: x['center_x'])
                            rows.append(current_row)
                            current_row = [cell]
                    
                    # 添加最后一行
                    if current_row:
                        current_row.sort(key=lambda x: x['center_x'])
                        rows.append(current_row)
                    
                    # 格式化输出
                    for row in rows:
                        row_texts = [cell['text'] for cell in row]
                        table_text += " | ".join(row_texts) + "\n"
                    
                    table_text += f"\n（共识别 {len(cell_data)} 个文本区域）\n\n"
                else:
                    table_text += "（未识别到文本）\n\n"
            
            # 显示结果
            self.txt_table_result.setText(table_text)
            self.lbl_status.setText("表格文本提取完成 ✅（使用PaddleOCR）")
            
        except Exception as e:
            print(f"表格文字提取失败: {e}")
            import traceback
            traceback.print_exc()
            QMessageBox.warning(self, "错误", f"表格文字提取失败: {str(e)}")
            self.lbl_status.setText("表格文字提取失败")

    # ===================== 视频OCR相关方法 =====================
    def start_video_ocr(self):
        """启动视频OCR"""
        if self.is_video_ocr_active:
            QMessageBox.information(self, "提示", "视频OCR已在运行中")
            return

        self.is_video_ocr_active = True
        self.video_thread = VideoOCRThread()
        self.video_thread.frame_signal.connect(self.update_video_display)
        self.video_thread.text_detected_signal.connect(self.on_video_text_detected)
        self.video_thread.status_signal.connect(self.update_status)
        self.video_thread.start()
        self.lbl_status.setText("视频OCR已启动")

    def stop_video_ocr(self):
        """停止视频OCR"""
        if not self.is_video_ocr_active:
            return

        self.is_video_ocr_active = False
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread.wait()
        self.lbl_status.setText("视频OCR已停止")

    def update_video_display(self, q_image):
        """更新视频显示"""
        self.lbl_video_feed.setPixmap(QPixmap.fromImage(q_image))
        self.lbl_video_feed.setAlignment(Qt.AlignCenter)

    def on_video_text_detected(self, frame):
        """处理视频中检测到的文本"""
        # 保存帧并进行预处理
        self.original_image = frame
        # 自动校正（简化版）
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        self.processed_image = binary
        # 识别文本
        self.recognize_text()
        # 显示预处理后的图像
        self.display_image(binary, self.lbl_doc_processed)

    def update_status(self, message):
        """更新状态信息"""
        self.lbl_status.setText(message)

# ===================== 主函数 =====================
if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    window = DocScanWindow()
    window.show()
    sys.exit(app.exec_())