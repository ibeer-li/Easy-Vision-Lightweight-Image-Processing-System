环境配置文档
 
1. 编程语言：Python 3.11；

​
2. 核心库版本：
​
- OpenCV-Python [4.12.0.88]、NumPy 2.2.6、PyQt5 5.15.9
​
- PyTorch、Ultralytics（YOLOv8）、PaddlePaddle、PaddleOCR
​
- Tesseract-OCR 5.3.3、pytesseract 0.3.13、scipy 1.16.3
​
- PyYAML、requests（阿里通义大模型 API 调用）

​
3. 环境配置步骤：

a) 安装 Python 3.11 环境，配置系统环境变量；

b) 通过 pip 安装基础依赖库：
 pip install opencv-python numpy pyqt5 pytesseract scipy pyyaml

 
c) 安装深度学习框架与模型库：
 
 pip install torch torchvision ultralytics paddlepaddle paddleocr

d) 安装 Tesseract-OCR，配置系统路径，确保 pytesseract 可调用；

e) 下载 Haar Cascade 人脸检测器文件，配置文件路径；

f) 配置阿里通义大模型 API Key 与接口地址；

g) 运行 test_module_parts 中的 main.py  启动系统。