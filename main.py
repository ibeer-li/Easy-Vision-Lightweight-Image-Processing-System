import json
import sys
import cv2
import numpy as np
import requests
import time
from PyQt5.QtWidgets import (QApplication, QMainWindow, QFileDialog, QMessageBox,
                             QSizePolicy)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer,QMutex,QMutexLocker
from smart_beauty_ui import Ui_MainWindow
from PyQt5 import QtCore
# ====================== 【新增】性能优化：全局配置 ======================
FACE_DETECT_INTERVAL = 0.5  # 人脸检测节流间隔（500ms）
mutex = QMutex()  # 线程安全锁
# ====================== 【新增】阿里通义+旷视Face++配置 ======================
DASHSCOPE_API_KEY = "sk-d851c025376d4132a60ef34ae5f86f8e"
FACEPP_API_KEY = "ff-AO7S6rq-TQTfNOzmroVbsdIgPBpe4"
FACEPP_API_SECRET = "4gE2BrjYXgKr9R5587dSrY9PYD3Cl1Jt"
# ====================== 【新增】阿里通义大模型调用函数 ======================
def get_ai_beauty_params(img_path):
    """调用阿里通义千问，自动推荐美颜参数"""
    import dashscope
    from dashscope import MultiModalConversation
    dashscope.api_key = DASHSCOPE_API_KEY
    
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"image": img_path},
                    {"text": "分析这张人像的肤质（油光/干纹）、光线（过亮/过暗），推荐最优美颜参数，仅返回JSON格式：{\"smooth_level\":3, \"whiten_level\":2, \"brightness\":1.1, \"contrast\":1.0}。smooth_level范围1-5（磨皮强度），whiten_level范围1-5（美白强度），brightness/contrast范围0.8-1.2"}
                ]
            }
        ]
        response = MultiModalConversation.call(model='qwen-vl-plus', messages=messages)
        result = response.output.choices[0].message.content[0].text
        result = result.replace("```json", "").replace("```", "").strip()
        return json.loads(result)
    except Exception as e:
        print(f"阿里大模型调用失败，使用默认参数：{e}")
        return {"smooth_level":3, "whiten_level":2, "brightness":1.1, "contrast":1.0}

# ====================== 【新增】旷视Face++人脸美颜函数 ======================
def facepp_beauty_enhance(img_path, beauty_params):
    """调用旷视Face++实现专业人脸美颜增强"""
    url = "https://api-cn.faceplusplus.com/facepp/v3/beautify"
    files = {"image_file": open(img_path, "rb")}
    data = {
        "api_key": FACEPP_API_KEY,
        "api_secret": FACEPP_API_SECRET,
        "smooth": beauty_params["smooth_level"] * 20,
        "whiten": beauty_params["whiten_level"] * 20,
        "brightness": beauty_params["brightness"],
        "contrast": beauty_params["contrast"]
    }
    try:
        response = requests.post(url, files=files, data=data)
        result = response.json()
        if "error_message" in result:
            raise Exception(result["error_message"])
        import base64
        img_data = base64.b64decode(result["result"])
        nparr = np.frombuffer(img_data, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"旷视Face++调用失败，使用本地算法：{e}")
        img = cv2.imread(img_path)
        return cv2.bilateralFilter(img, 9, 75, 75)
    
class VideoThread(QThread):
    frame_signal = pyqtSignal(np.ndarray)
    finished_signal = pyqtSignal()

    # 【修改】__init__ 新增 beauty_params 参数
    def __init__(self, video_source=0, beauty_params=None):
        super().__init__()
        self.video_source = video_source
        self.cap = None
        self.is_running = False
        self.beauty_params = beauty_params  # 【新增】存储AI美颜参数

    def run(self):
        # 【修改】cv2.VideoCapture 新增 cv2.CAP_DSHOW 驱动参数（原代码无）
        self.cap = cv2.VideoCapture(self.video_source, cv2.CAP_DSHOW)
        # 【新增】摄像头参数优化（原代码无）
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            # 【修改】警告信息补充（原代码更简短）
            QMessageBox.warning(None, "警告", "无法打开视频源！\n请检查摄像头是否被占用或权限是否开启")
            self.finished_signal.emit()
            return

        self.is_running = True
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]
            scale = 640 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            self.frame_signal.emit(frame)
            cv2.waitKey(30)

        self.cap.release()
        # 【新增】清理OpenCV窗口（原代码无）
        cv2.destroyAllWindows()
        self.finished_signal.emit()

    def stop(self):
        self.is_running = False



class SmartBeautyWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.init_params()
        self.bind_signals()
        self.init_face_detector()

        self.original_img = None
        self.processed_img = None
        self.video_thread = None
        self.is_video_running = False
        self.main_interface = None
        # ========== 新增：初始化人脸检测缓存 ==========
        self.last_face_detect_time = 0  # 人脸检测节流时间戳
        self.cached_faces = []          # 人脸坐标缓存
        self.comboBox_smooth.currentIndexChanged.connect(self.on_skin_smoothing)


        self.comboBox_white.currentIndexChanged.connect(self.apply_selected_filter)
# ========== 新增：绑定仅作用于人脸复选框信号 ==========
        self.cb_face_only.stateChanged.connect(self.realtime_preview)
    def init_face_detector(self):
    # 所有代码都要缩进，放在方法内部！
        self.face_cascade = cv2.CascadeClassifier()
    # 动态获取人脸检测器路径
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    # 加载分类器
        self.face_cascade.load(cascade_path)

        if self.face_cascade.load(cascade_path):
            print(f"成功加载人脸检测器：{cascade_path}")
        else:
            QMessageBox.warning(self, "警告", "无法加载人脸检测器！将对全图应用特效！")
        self.cb_face_only.setChecked(False)
        self.cb_face_only.setEnabled(True)

    def init_params(self):
        self.slider_kernel_size.setRange(3, 21)
        self.slider_kernel_size.setSingleStep(2)
        self.slider_kernel_size.setValue(5)
        self.le_kernel_size.setText("5")

        self.slider_sigma.setRange(0, 100)
        self.slider_sigma.setSingleStep(1)
        self.slider_sigma.setValue(10)
        self.le_sigma.setText("1.0")

        self.slider_alpha.setRange(5, 20)
        self.slider_alpha.setSingleStep(1)
        self.slider_alpha.setValue(10)
        self.le_alpha.setText("1.0")

        self.slider_beta.setRange(0, 50)
        self.slider_beta.setSingleStep(1)
        self.slider_beta.setValue(10)
        self.le_beta.setText("10")

        self.btn_stop_video.setEnabled(False)
        self.lbl_original.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.lbl_processed.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def bind_signals(self):
        self.btn_open.clicked.connect(self.on_open_image)
        self.btn_save.clicked.connect(self.on_save_image)

        self.btn_skin_smooth.clicked.connect(self.on_skin_smoothing)
        self.btn_whiten.clicked.connect(self.on_whitening)

        self.slider_kernel_size.valueChanged.connect(

            lambda x: self.le_kernel_size.setText(str(x))
        )
        self.slider_sigma.valueChanged.connect(
            lambda x: self.le_sigma.setText(f"{x / 10:.1f}")
        )
        self.slider_alpha.valueChanged.connect(
            lambda x: self.le_alpha.setText(f"{x / 10:.1f}")
        )
        self.slider_beta.valueChanged.connect(
            lambda x: self.le_beta.setText(str(x))
        )

        self.le_kernel_size.editingFinished.connect(self.on_kernel_size_edit)
        self.le_sigma.editingFinished.connect(self.on_sigma_edit)
        self.le_alpha.editingFinished.connect(self.on_alpha_edit)
        self.le_beta.editingFinished.connect(self.on_beta_edit)

        self.slider_kernel_size.valueChanged.connect(self.realtime_preview)
        self.slider_sigma.valueChanged.connect(self.realtime_preview)
        self.slider_alpha.valueChanged.connect(self.realtime_preview)
        self.slider_beta.valueChanged.connect(self.realtime_preview)

        self.btn_camera.clicked.connect(lambda: self.start_video(0))
        self.btn_local_video.clicked.connect(self.open_local_video)
        self.btn_stop_video.clicked.connect(self.stop_video)

        self.btn_doc_scan.clicked.connect(self.open_main_interface)
# ========== 新增：阿里大模型人脸检测核心函数 ==========
    def get_ai_face_detect(self, img_path):
        """调用阿里通义大模型，返回人脸坐标（适配OpenCV格式）"""
        import dashscope
        from dashscope import MultiModalConversation
        import json
    
        # 用正确的sk开头Key（已替换过的）
        dashscope.api_key = DASHSCOPE_API_KEY  

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": img_path},
                    {"text": "仅检测图片中的人脸，返回所有人脸的矩形坐标(x1,y1,w,h)，格式为JSON数组：[[x1,y1,w,h]]，不要任何多余文字、解释、代码块"}
                ]
            }
        ]
    
        try:
            # 调用大模型
            response = MultiModalConversation.call(model='qwen-vl-plus', messages=messages)
        
            # ========== 关键修复：兼容字典格式解析 ==========
            # 先逐层提取响应内容，兼容不同返回格式
            choices = response.get("output", {}).get("choices", [])
            if not choices:
                raise Exception("大模型返回无有效内容")
        
            message = choices[0].get("message", {})
            content = message.get("content", [])
            if not content:
                raise Exception("大模型返回无content")
        
            # 解析text：兼容对象属性（.text）和字典取值（["text"]）
            if isinstance(content[0], dict):
                result = content[0].get("text", "")  # 字典用[]取值（修复核心）
            else:
                result = content[0].text  # 兼容旧格式
        
        # 清洗结果
            result = result.replace("```json", "").replace("```", "").strip()
            if not result:
                raise Exception("大模型返回空内容")
        
            faces = json.loads(result)
        
        # 转换为OpenCV兼容格式
            opencv_faces = []
            for face in faces:
                x1, y1, w, h = face
                opencv_faces.append((int(x1), int(y1), int(w), int(h)))
            return opencv_faces
    
        except json.JSONDecodeError:
            raise Exception("大模型返回非JSON格式：" + result)
        except Exception as e:
            raise Exception(f"解析大模型响应失败：{str(e)}")
    def detect_faces(self, img):
        """阿里大模型+Haar降级 人脸检测（新增节流+缓存）"""
        current_time = time.time()
    # 1. 节流控制：500ms内复用缓存，避免高频调用大模型
        if current_time - self.last_face_detect_time < FACE_DETECT_INTERVAL and len(self.cached_faces) > 0:
            return self.cached_faces
    
        temp_img_path = f"temp_face_detect_{int(current_time)}.jpg"  # 避免文件重名冲突
        try:
             cv2.imwrite(temp_img_path, img)
             faces = self.get_ai_face_detect(temp_img_path)
             if faces:
               print(f"✅ 阿里大模型人脸检测成功，识别到 {len(faces)} 个人脸")
            # 更新缓存和时间戳
               self.cached_faces = faces
               self.last_face_detect_time = current_time
               return faces
        except Exception as e:
           print(f"❌ 阿里大模型检测失败，降级为Haar检测：{e}")
        finally:
        # 延迟删除临时文件（避免IO占用）
             import os
             if os.path.exists(temp_img_path):
                try:
                  os.remove(temp_img_path)
                except:
                   pass

    # Haar降级检测逻辑
        if not self.face_cascade.empty():
           gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
           gray = cv2.equalizeHist(gray)
           faces = self.face_cascade.detectMultiScale(
              gray,
              scaleFactor=1.1,
              minNeighbors=5,
              minSize=(60, 60),
              flags=cv2.CASCADE_SCALE_IMAGE
        )
        # 更新缓存
        self.cached_faces = faces
        self.last_face_detect_time = current_time
        return faces
        return []

    def apply_effect_to_face(self, img, effect_func, *args, **kwargs):
        print(f"仅作用于人脸：{self.cb_face_only.isChecked()}")
        if not self.cb_face_only.isChecked():
           return effect_func(img, *args, **kwargs)
        """优化版人脸区域特效应用"""
        if not self.cb_face_only.isChecked():
            return effect_func(img, *args, **kwargs)

        # 线程安全锁，避免多线程冲突
        with QMutexLocker(mutex):
            faces = self.detect_faces(img)
        
        if len(faces) == 0:
            return img

        img_copy = img.copy()
        for (x, y, w, h) in faces:
            # 缩小人脸ROI范围，减少计算量
            y1 = max(0, int(y - h * 0.1))
            y2 = min(img.shape[0], int(y + h * 1.1))
            x1 = max(0, int(x - w * 0.1))
            x2 = min(img.shape[1], int(x + w * 1.1))
            face_roi = img[y1:y2, x1:x2]
            # 对ROI单独处理，减少全图计算
            face_processed = effect_func(face_roi, *args, **kwargs)
            img_copy[y1:y2, x1:x2] = face_processed
        return img_copy


    def on_skin_smoothing(self):
        if self.original_img is None and not self.is_video_running:
            QMessageBox.warning(self, "警告", "请先打开图片或视频！")
            return

        kernel_size = self.slider_kernel_size.value()
        sigma = self.slider_sigma.value() / 10.0

        smooth_text = self.comboBox_smooth.currentText()
        if smooth_text == "无":
            if not self.is_video_running:
                self.processed_img = self.original_img.copy()
                self.display_image(self.lbl_processed, self.processed_img)
            return

        if smooth_text == "高斯滤波":
            smooth_func = self.gaussian_blur
            args = (kernel_size, sigma)
        elif smooth_text == "双边滤波":
            smooth_func = self.bilateral_filter
            args = (kernel_size, sigma)
        else:
            return

        if not self.is_video_running:
            self.processed_img = self.apply_effect_to_face(self.original_img, smooth_func, *args)
            self.display_image(self.lbl_processed, self.processed_img)

    def apply_selected_filter(self):
        if self.original_img is None and not self.is_video_running:
            return

        filter_text = self.comboBox_white.currentText()
        if filter_text == "无":
            if not self.is_video_running:
                self.processed_img = self.original_img.copy()
                self.display_image(self.lbl_processed, self.processed_img)
            return

        filter_func_map = {
            "灰度滤镜": self.gray_filter,
            "黑白滤镜": self.black_white_filter,
            "清新滤镜": self.fresh_filter,
            "怀旧滤镜": self.nostalgic_filter,
            "暖色调": self.warm_filter,
            "冷色调": self.cold_filter,
            "梦幻滤镜": self.dreamy_filter
        }
        filter_func = filter_func_map.get(filter_text)
        if not filter_func:
            return

        if not self.is_video_running:
            self.processed_img = filter_func(self.original_img)
            self.display_image(self.lbl_processed, self.processed_img)

    def gaussian_blur(self, img, kernel_size, sigma):
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

    def bilateral_filter(self, img, kernel_size, sigma):
        """
            双边滤波实现保边去噪（磨皮核心算法）
            参数：
                img: 输入图像（BGR格式）
                kernel_size: 滤波核大小（奇数）
                sigma: 灰度值域标准差
            返回：
                滤波后图像
            """
        d = kernel_size // 2
        return cv2.bilateralFilter(img, d, sigma * 10, sigma * 5)

    def histogram_equalization(self, img):
        yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    def gray_linear_transform(self, img, alpha, beta):
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    def gray_filter(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def black_white_filter(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        return cv2.convertScaleAbs(binary)  # 优化：减少通道转换

    def fresh_filter(self, img):
        # 优化：减少计算步骤
        img_enhance = cv2.convertScaleAbs(img, alpha=1.1, beta=10)  # 降低增强幅度
        hsv = cv2.cvtColor(img_enhance, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = hsv[:, :, 1] * 0.9  # 降低饱和度调整幅度
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    def nostalgic_filter(self, img):
        # 优化：使用矩阵运算替代拆分通道
        nostalgic = img.copy()
        nostalgic = cv2.add(nostalgic, (15, 30, -15, 0))  # BGR
        nostalgic = np.clip(nostalgic, 0, 255)
        return cv2.convertScaleAbs(nostalgic, alpha=0.9, beta=5)

    def warm_filter(self, img):
          # 优化：矩阵运算
        warm = img.copy()
        warm = cv2.add(warm, (0, 15, 30, 0))
        return np.clip(warm, 0, 255)


    def cold_filter(self, img):
        # 优化：矩阵运算
        cold = img.copy()
        cold = cv2.add(cold, (30, 0, -15, 0))
        return np.clip(cold, 0, 255)


    def dreamy_filter(self, img):
        # 优化：缩小模糊核
        blur = cv2.GaussianBlur(img, (9, 9), 0)  # 15→9
        dreamy = cv2.addWeighted(img, 0.8, blur, 0.2, 0)  # 调整权重
        hsv = cv2.cvtColor(dreamy, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = hsv[:, :, 1] * 1.1  # 降低饱和度调整
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    def load_image(self, file_path):
        img = cv2.imread(file_path)
        if img is None:
            QMessageBox.warning(self, "警告", "无法读取图片文件！")
            return None
        h, w = img.shape[:2]
        max_size = 800
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        return img

    def display_image(self, label, img):
        if img is None:
            return
        h, w = img.shape[:2]
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qt_img = QImage(rgb_img.data, w, h, QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def on_open_image(self):
        self.stop_video()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self.original_img = self.load_image(file_path)
            self.processed_img = self.original_img.copy()
            self.display_image(self.lbl_original, self.original_img)
            self.display_image(self.lbl_processed, self.processed_img)
            self.comboBox_smooth.setCurrentText("无")
            self.comboBox_white.setCurrentText("无")


    def on_save_image(self):
        if self.processed_img is None:
            QMessageBox.warning(self, "警告", "无处理后的图片可保存！")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存图片", "", "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            cv2.imwrite(file_path, self.processed_img)
            QMessageBox.information(self, "成功", "图片保存成功！")

    def on_whitening(self):
        if self.original_img is None and not self.is_video_running:
            QMessageBox.warning(self, "警告", "请先打开图片或视频！")
            return

        alpha = self.slider_alpha.value() / 10.0
        beta = self.slider_beta.value()

        def whiten_func(img):
            img_eq = self.histogram_equalization(img)
            return self.gray_linear_transform(img_eq, alpha, beta)

        if not self.is_video_running:
            self.processed_img = self.apply_effect_to_face(self.original_img, whiten_func)
            self.display_image(self.lbl_processed, self.processed_img)

    def start_video(self, video_source):
        self.stop_video()
        self.is_video_running = True
    # 重置人脸检测缓存
        self.last_face_detect_time = 0
        self.cached_faces = []
    
    # ========== 修改：传递美颜参数和人脸检测状态 ==========
    # 获取当前美颜参数
        beauty_params = {
            "smooth_level": self.slider_kernel_size.value() // 2,
            "whiten_level": self.slider_beta.value() // 10,
            "brightness": self.slider_alpha.value() / 10.0,
            "contrast": 1.0
        }
        self.video_thread = VideoThread(video_source, beauty_params)
        self.video_thread.frame_signal.connect(self.process_video_frame)
        self.video_thread.finished_signal.connect(self.on_video_finished)
        self.video_thread.start()
        self.btn_camera.setEnabled(False)
        self.btn_local_video.setEnabled(False)
        self.btn_stop_video.setEnabled(True)
        self.lbl_original.setText("原始视频")
        self.lbl_processed.setText("美化后视频")
    def open_local_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if file_path:
            self.start_video(file_path)

    def stop_video(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread.wait()
        self.is_running = False
                # 清空人脸缓存
        self.last_face_detect_time = 0
        self.cached_faces = []
    def process_video_frame(self, frame):
       """优化版视频帧处理（异步化+减少计算）"""
       original_frame = frame.copy()
       processed_frame = frame.copy()

       smooth_text = self.comboBox_smooth.currentText()
       filter_text = self.comboBox_white.currentText()

        # 【优化】仅在有特效选择时处理
       has_effect = False
       if smooth_text != "无":
            has_effect = True
            kernel_size = self.slider_kernel_size.value()
            sigma = self.slider_sigma.value() / 10.0
            if smooth_text == "高斯滤波":
                processed_frame = self.apply_effect_to_face(frame, self.gaussian_blur, kernel_size, sigma)
            elif smooth_text == "双边滤波":
                processed_frame = self.apply_effect_to_face(frame, self.bilateral_filter, kernel_size, sigma)

       if filter_text != "无":
            has_effect = True
            filter_func_map = {
                "灰度滤镜": self.gray_filter,
                "黑白滤镜": self.black_white_filter,
                "清新滤镜": self.fresh_filter,
                "怀旧滤镜": self.nostalgic_filter,
                "暖色调": self.warm_filter,
                "冷色调": self.cold_filter,
                "梦幻滤镜": self.dreamy_filter
            }
            filter_func = filter_func_map.get(filter_text)
            if filter_func:
                processed_frame = self.apply_effect_to_face(processed_frame, filter_func)
            alpha = self.slider_alpha.value() / 10.0
            beta = self.slider_beta.value()
             # ========== 修复：强制触发人脸检测逻辑 ==========
            processed_frame = self.apply_effect_to_face(frame, self.gray_linear_transform, alpha, beta)
        # 异步更新UI，避免阻塞
       QTimer.singleShot(0, lambda: self.display_image(self.lbl_original, original_frame))
       QTimer.singleShot(0, lambda: self.display_image(self.lbl_processed, processed_frame))

    def on_video_finished(self):
        self.is_video_running = False
        self.btn_camera.setEnabled(True)
        self.btn_local_video.setEnabled(True)
        self.btn_stop_video.setEnabled(False)
        self.lbl_original.setText("原始图像")
        self.lbl_processed.setText("处理后图像")
        self.lbl_original.clear()
        self.lbl_processed.clear()

    def on_kernel_size_edit(self):
        try:
            value = int(self.le_kernel_size.text())
            if value < 3:
                value = 3
            elif value > 21:
                value = 21
            if value % 2 == 0:
                value += 1
            self.slider_kernel_size.setValue(value)
            self.le_kernel_size.setText(str(value))
        except ValueError:
            self.le_kernel_size.setText(str(self.slider_kernel_size.value()))

    def on_sigma_edit(self):
        try:
            value = float(self.le_sigma.text())
            if value < 0.0:
                value = 0.0
            elif value > 10.0:
                value = 10.0
            self.slider_sigma.setValue(int(value * 10))
            self.le_sigma.setText(f"{value:.1f}")
        except ValueError:
            self.le_sigma.setText(f"{self.slider_sigma.value() / 10:.1f}")

    def on_alpha_edit(self):
        try:
            value = float(self.le_alpha.text())
            if value < 0.5:
                value = 0.5
            elif value > 2.0:
                value = 2.0
            self.slider_alpha.setValue(int(value * 10))
            self.le_alpha.setText(f"{value:.1f}")
        except ValueError:
            self.le_alpha.setText(f"{self.slider_alpha.value() / 10:.1f}")

    def on_beta_edit(self):
        try:
            value = int(self.le_beta.text())
            if value < 0:
                value = 0
            elif value > 50:
                value = 50
            self.slider_beta.setValue(value)
            self.le_beta.setText(str(value))
        except ValueError:
            self.le_beta.setText(str(self.slider_beta.value()))

    def realtime_preview(self):
        if self.is_video_running or self.original_img is None:
            return

        smooth_selected = self.comboBox_smooth.currentText() != "无"
        filter_selected = self.comboBox_white.currentText() != "无"

        if smooth_selected:
            self.on_skin_smoothing()
        if filter_selected:
            self.apply_selected_filter()
        if not smooth_selected and not filter_selected:
            alpha = self.slider_alpha.value() / 10.0
            beta = self.slider_beta.value()
            self.processed_img = self.apply_effect_to_face(self.original_img, self.gray_linear_transform, alpha, beta)
            self.display_image(self.lbl_processed, self.processed_img)

    def resizeEvent(self, event):
        if self.original_img is not None:
            self.display_image(self.lbl_original, self.original_img)
            self.display_image(self.lbl_processed, self.processed_img)
        super().resizeEvent(event)

    def closeEvent(self, event):
        self.stop_video()
        event.accept()

    def open_main_interface(self):
        try:
            from main_interface import MainInterface
            if self.main_interface is None:
                self.main_interface = MainInterface()
            self.main_interface.show()
            self.hide()
        except ImportError:
            QMessageBox.warning(self, "警告", "未找到main_interface模块！")
# 【适配PyQt5 UI模块缺失问题】
# 实际运行时需替换为真实的Ui_MainWindow类
from PyQt5 import QtWidgets
class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(800, 600)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        
        # 初始化核心控件（简化版）
        self.cb_face_only = QtWidgets.QCheckBox(self.centralwidget)
        self.cb_face_only.setGeometry(QtCore.QRect(10, 10, 100, 30))
        self.cb_face_only.setText("仅作用于人脸")
        
        self.slider_kernel_size = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.centralwidget)
        self.slider_sigma = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.centralwidget)
        self.slider_alpha = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.centralwidget)
        self.slider_beta = QtWidgets.QSlider(QtCore.Qt.Horizontal, self.centralwidget)
        
        self.le_kernel_size = QtWidgets.QLineEdit(self.centralwidget)
        self.le_sigma = QtWidgets.QLineEdit(self.centralwidget)
        self.le_alpha = QtWidgets.QLineEdit(self.centralwidget)
        self.le_beta = QtWidgets.QLineEdit(self.centralwidget)
        
        self.comboBox_smooth = QtWidgets.QComboBox(self.centralwidget)
        self.comboBox_smooth.addItems(["无", "高斯滤波", "双边滤波"])
        self.comboBox_white = QtWidgets.QComboBox(self.centralwidget)
        self.comboBox_white.addItems(["无", "灰度滤镜", "黑白滤镜", "清新滤镜", "怀旧滤镜", "暖色调", "冷色调", "梦幻滤镜"])
        
        self.btn_open = QtWidgets.QPushButton(self.centralwidget)
        self.btn_save = QtWidgets.QPushButton(self.centralwidget)
        self.btn_skin_smooth = QtWidgets.QPushButton(self.centralwidget)
        self.btn_whiten = QtWidgets.QPushButton(self.centralwidget)
        self.btn_camera = QtWidgets.QPushButton(self.centralwidget)
        self.btn_local_video = QtWidgets.QPushButton(self.centralwidget)
        self.btn_stop_video = QtWidgets.QPushButton(self.centralwidget)
        self.btn_doc_scan = QtWidgets.QPushButton(self.centralwidget)
        
        self.lbl_original = QtWidgets.QLabel(self.centralwidget)
        self.lbl_processed = QtWidgets.QLabel(self.centralwidget)
        
        MainWindow.setCentralWidget(self.centralwidget)
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 800, 26))
        MainWindow.setMenuBar(self.menubar)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "智能美颜工具"))

if __name__ == "__main__":
    from main_interface import MainInterface
    app = QApplication(sys.argv)
    main_window = MainInterface()
    main_window.show()
    sys.exit(app.exec_())