from PyQt5.QtWidgets import QMainWindow, QApplication
from main_interface_ui import Ui_MainInterface

import sys

class MainInterface(QMainWindow, Ui_MainInterface):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.bind_signals()
        # 存储模块窗口实例
        self.beauty_window = None
        self.docscan_window = None
        self.joint_window = None

    def bind_signals(self):
        """绑定主界面按钮槽函数"""
        self.btn_go_beauty.clicked.connect(self.open_beauty_module)
        self.btn_go_docscan.clicked.connect(self.open_docscan_module)
        self.btn_go_joint.clicked.connect(self.open_joint_module)

    def open_beauty_module(self):
        """打开美颜模块，隐藏主界面"""
        # 直接在函数内部导入，避免循环导入
        try:
            from smart_beauty_ui import Ui_MainWindow
            from main import SmartBeautyWindow  # 导入美颜模块窗口类

            if self.beauty_window is None:
                self.beauty_window = SmartBeautyWindow()
            self.beauty_window.show()
            self.hide()  # 隐藏主界面
        except ImportError:
            print("无法导入美颜模块，可能是循环导入问题")
            # 可以在这里添加错误处理

    def open_docscan_module(self):
        """打开文档识别模块，隐藏主界面"""
        from doc_scan_window import DocScanWindow  # 导入文档识别模块窗口类

        if self.docscan_window is None:
            self.docscan_window = DocScanWindow()
        self.docscan_window.show()
        self.hide()  # 隐藏主界面

    def open_joint_module(self):
        """打开图像拼接模块，隐藏主界面"""
        from image_stitcher import ImageStitcherApp  # 导入图像拼接模块窗口类

        if self.joint_window is None:
            self.joint_window = ImageStitcherApp()
        self.joint_window.show()
        self.hide()  # 隐藏主界面