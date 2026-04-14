易视觉：轻量化智能图像处理系统
本项目为计算机设计大赛参赛作品，基于 Python + OpenCV + YOLOv8 + 超分辨率算法 + OCR 实现轻量化图像处理、目标检测、文字识别、图像增强等功能。

📁 文件夹与文件说明（你当前目录结构）
 1. 核心代码文件（.py）
- **main.py** —— 项目主程序入口，启动整个系统
- **doc_scan_ui.py** —— 文档扫描/文字识别功能模块
- **ui.py** —— 系统界面逻辑
- **super_resolution.py** —— 图像超分辨率（清晰度增强）功能
- **ultra_image.py** —— 图像优化/增强工具类
- **yolo.py** —— YOLOv8 目标检测功能实现

2. UI 界面文件（.ui）
- **doc_scan.ui** —— 文字识别界面
- **Homo.ui** —— 图像变换界面
- **ui.ui** —— 主界面
- **ultra.ui** —— 图像增强界面

 3. 资源文件夹
- **file/** —— 存放临时处理文件、输出结果、配置文件
- **fx/** —— 图像特效/滤镜功能模块
- **icon/** —— 界面图标资源
- **models/** —— 模型配置目录（实际模型文件见网盘）
- **picture/** —— 测试图片、示例图、界面素材
- **stitch_photo/** —— 图像拼接模块

 4. 大文件说明（因 GitHub 限制不在此仓库）
以下文件为第三方模型/依赖，
已上传至百度网盘：https://pan.baidu.com/s/11KztY-jMLcXqjn0hWsNa1w?pwd=b8vq
- yolov8m.pt（目标检测模型）
- EDSR_x2.pb（超分辨率模型）
- frozen_east_text_detection.pb（文字检测模型）
- tesseract-ocr-w64-setup（OCR 工具安装包）

---
 🧩 实现功能
1. 图像清晰度增强（超分辨率）
2. 目标检测（YOLOv8）
3. 文字识别（OCR）
4. 文档扫描与矫正
5. 图像拼接、特效处理
6. 轻量化本地运行

---

📌 运行说明
1. 下载网盘内模型文件并放入项目根目录
2. 安装 Python 依赖库
3. 运行 main.py 启动系统