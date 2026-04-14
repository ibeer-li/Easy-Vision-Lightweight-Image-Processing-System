import sys
import os
import cv2
import numpy as np
from PyQt5 import QtGui, QtCore, QtWidgets
from PyQt5.QtWidgets import (QApplication, QMainWindow, QFileDialog,
                             QMessageBox, QListView)
from PyQt5.QtGui import QPixmap, QImage, QIcon, QStandardItemModel, QStandardItem
from PyQt5.QtCore import Qt, pyqtSignal

# 导入你的UI文件
from image_stitcher_ui import Ui_ImageStitcherWindow

# 添加特征算法模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'fx'))
try:
    from SIFT import MultiBandImageStitcher
    from ORB import stitch_images
except ImportError as e:
    print(f"无法导入拼接模块: {e}")


    # 占位实现（保证程序运行）
    class MultiBandImageStitcher:
        def __init__(self, match_ratio=0.75):
            self.match_ratio = match_ratio

        def stitch(self, img1, img2):
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]
            stitched = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
            stitched[:h1, :w1] = img1
            stitched[:h2, w1:w1 + w2] = img2
            return stitched, None


    def stitch_images(path1, path2, num_keypoints=500):
        img1 = cv2.imread(path1)
        img2 = cv2.imread(path2)
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        stitched = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        stitched[:h1, :w1] = img1
        stitched[:h2, w1:w1 + w2] = img2
        return cv2.cvtColor(stitched, cv2.COLOR_BGR2RGB)


class ImageStitcherApp(QMainWindow, Ui_ImageStitcherWindow):
    back_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setupUi(self)

        # 初始化变量
        self.images = []  # 原始添加的图像列表
        self.image_paths = []  # 图像路径
        self.sorted_images = []  # 自适应排序后的图像列表
        self.valid_images = []  # 筛选后的有效图像
        self.valid_image_paths = []  # 有效图像路径
        self.stitched_image = None
        self.main_interface = None
        self.MATCH_THRESHOLD = 20  # 有效匹配阈值（可根据实际调整）

        # QListView适配
        self.image_model = QStandardItemModel()
        self.list_images.setModel(self.image_model)
        self.list_images.setViewMode(QListView.IconMode)
        self.list_images.setIconSize(QtCore.QSize(150, 150))
        self.list_images.setSpacing(10)
        self.list_images.setResizeMode(QListView.Adjust)

        # 连接信号与槽
        self.btn_add_image.clicked.connect(self.add_images)
        self.btn_remove_image.clicked.connect(self.remove_selected_image)
        self.btn_stitch.clicked.connect(self.perform_stitching)
        self.btn_save.clicked.connect(self.save_stitched_image)
        self.btn_reset.clicked.connect(self.reset_interface)
        self.back_main.clicked.connect(self.return_to_main)

        # 滑块设置和值显示标签
        self.setup_sliders()

    def setup_sliders(self):
        """设置滑动条和对应的值显示标签"""
        # 特征点数量滑块
        self.sliderMaxFeatures.setRange(100, 2000)
        self.sliderMaxFeatures.setValue(500)
        self.sliderMaxFeatures.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.sliderMaxFeatures.setTickInterval(100)

        # 匹配阈值滑块
        self.sliderMatchThresh.setRange(1, 100)
        self.sliderMatchThresh.setValue(75)
        self.sliderMatchThresh.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.sliderMatchThresh.setTickInterval(10)

        # 创建值显示标签（动态添加到布局中）
        self.labelMaxFeaturesValue = QtWidgets.QLabel("500")
        self.labelMatchThreshValue = QtWidgets.QLabel("0.75")

        # 将值显示标签添加到布局中
        self.horizontalLayout_2.addWidget(self.labelMaxFeaturesValue)
        self.horizontalLayout_2.addWidget(self.labelMatchThreshValue)

        # 连接滑动条值改变信号
        self.sliderMaxFeatures.valueChanged.connect(self.update_max_features_display)
        self.sliderMatchThresh.valueChanged.connect(self.update_match_thresh_display)

        # 初始化显示
        self.update_max_features_display(self.sliderMaxFeatures.value())
        self.update_match_thresh_display(self.sliderMatchThresh.value())

    def update_max_features_display(self, value):
        """更新特征点数量显示"""
        self.labelMaxFeaturesValue.setText(str(value))

    def update_match_thresh_display(self, value):
        """更新匹配阈值显示"""
        threshold = value / 100.0
        self.labelMatchThreshValue.setText(f"{threshold:.2f}")

    def return_to_main(self):
        try:
            from main_interface import MainInterface
            if self.main_interface is None:
                self.main_interface = MainInterface()
            self.main_interface.show()
            self.hide()
        except ImportError:
            QMessageBox.information(self, "提示", "未找到主界面模块，程序将退出")
            self.close()

    def add_images(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "选择图像", "", "图像文件 (*.png *.jpg *.jpeg *.bmp)"
        )
        if not file_paths:
            return

        for path in file_paths:
            if path in self.image_paths:
                QMessageBox.information(self, "提示", f"图像 {os.path.basename(path)} 已添加")
                continue
            img = cv2.imread(path)
            if img is None:
                QMessageBox.warning(self, "警告", f"无法读取图像: {os.path.basename(path)}")
                continue
            self.images.append(img)
            self.image_paths.append(path)
            self._add_image_to_list(path, img)

    def _add_image_to_list(self, path, img):
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb_img.shape[:2]
        scale = min(150 / w, 150 / h)
        resized = cv2.resize(rgb_img, (int(w * scale), int(h * scale)))
        q_img = QImage(resized.data, resized.shape[1], resized.shape[0],
                       resized.strides[0], QImage.Format_RGB888)

        item = QStandardItem()
        item.setIcon(QIcon(QPixmap.fromImage(q_img)))
        item.setText(os.path.basename(path))
        item.setEditable(False)
        self.image_model.appendRow(item)

    def remove_selected_image(self):
        selected_indexes = self.list_images.selectedIndexes()
        if not selected_indexes:
            QMessageBox.warning(self, "警告", "请先选中要移除的图像")
            return

        for index in sorted(selected_indexes, reverse=True):
            row = index.row()
            self.image_model.removeRow(row)
            self.images.pop(row)
            self.image_paths.pop(row)

    # ========== 特征提取与匹配（复用） ==========
    def extract_features(self, img, feature_method="SIFT", max_features=None):
        """提取图像特征点和描述子"""
        if max_features is None:
            max_features = self.sliderMaxFeatures.value()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if feature_method == "SIFT":
            sift = cv2.SIFT_create(nfeatures=max_features)
            kp, des = sift.detectAndCompute(gray, None)
        elif feature_method == "ORB":
            orb = cv2.ORB_create(nfeatures=max_features)
            kp, des = orb.detectAndCompute(gray, None)
        else:
            raise ValueError(f"不支持的特征算法: {feature_method}")

        return kp, des

    def calculate_matching_score(self, des1, des2, feature_method="SIFT", match_thresh=None):
        """计算两幅图像的匹配分数（匹配数越多，分数越高）"""
        if match_thresh is None:
            match_thresh = self.sliderMatchThresh.value() / 100.0

        if des1 is None or des2 is None:
            return 0

        # 选择匹配器
        if feature_method == "SIFT":
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(des1, des2, k=2)
        elif feature_method == "ORB":
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des1, des2, k=2)
        else:
            return 0

        # 应用Lowe's比率测试筛选优质匹配
        good_matches = []
        for m, n in matches:
            if m.distance < match_thresh * n.distance:
                good_matches.append(m)

        return len(good_matches)  # 匹配分数 = 优质匹配数

    # ========== 错误图像排除核心函数 ==========
    def filter_invalid_images(self, feature_method="SIFT"):
        """筛选排除错误图像，保留同一场景的有效图像"""
        if len(self.images) < 2:
            return self.images.copy(), self.image_paths.copy(), []
        # 获取当前滑动条值
        max_features = self.sliderMaxFeatures.value()
        match_thresh = self.sliderMatchThresh.value() / 100.0

        # 1. 提取所有图像的特征
        features = []
        for img in self.images:
            kp, des = self.extract_features(img, feature_method, max_features)
            features.append((kp, des))

        # 2. 计算每幅图像的有效匹配数（匹配数≥阈值的数量）
        n = len(self.images)
        valid_count = np.zeros(n, dtype=int)  # 每幅图像的有效匹配数
        score_matrix = np.zeros((n, n), dtype=int)

        # 构建匹配矩阵并统计有效匹配数
        for i in range(n):
            for j in range(i + 1, n):
                des1 = features[i][1]
                des2 = features[j][1]
                score = self.calculate_matching_score(des1, des2, feature_method, match_thresh)
                score_matrix[i][j] = score
                score_matrix[j][i] = score

                # 统计有效匹配
                if score >= self.MATCH_THRESHOLD:
                    valid_count[i] += 1
                    valid_count[j] += 1

        # 3. 筛选有效图像（有效匹配数≥1），记录错误图像
        valid_images = []
        valid_paths = []
        invalid_paths = []

        for idx in range(n):
            if valid_count[idx] >= 1:
                valid_images.append(self.images[idx])
                valid_paths.append(self.image_paths[idx])
            else:
                invalid_paths.append(os.path.basename(self.image_paths[idx]))

        return valid_images, valid_paths, invalid_paths

    # ========== 自适应排序（复用，适配有效图像） ==========
    def sort_images_by_features(self, images, feature_method="SIFT"):
        """基于特征匹配自动排序有效图像"""
        if len(images) < 2:
            return images.copy()
        # 获取当前滑动条值
        max_features = self.sliderMaxFeatures.value()
        match_thresh = self.sliderMatchThresh.value() / 100.0
        # 1. 提取所有图像的特征
        features = []
        for img in images:
            kp, des = self.extract_features(img, feature_method, max_features)
            features.append((kp, des))

        # 2. 构建匹配分数矩阵
        n = len(images)
        score_matrix = np.zeros((n, n), dtype=int)
        for i in range(n):
            for j in range(i + 1, n):
                des1 = features[i][1]
                des2 = features[j][1]
                score = self.calculate_matching_score(des1, des2, feature_method, match_thresh)
                score_matrix[i][j] = score
                score_matrix[j][i] = score

        # 3. 找到起始图像（最左侧）
        total_scores = np.sum(score_matrix, axis=1)
        start_idx = np.argmin(total_scores)

        # 4. 贪心排序
        sorted_idxs = [start_idx]
        remaining_idxs = [i for i in range(n) if i != start_idx]

        while remaining_idxs:
            current_idx = sorted_idxs[-1]
            max_score = -1
            next_idx = -1
            for idx in remaining_idxs:
                if score_matrix[current_idx][idx] > max_score:
                    max_score = score_matrix[current_idx][idx]
                    next_idx = idx
            if max_score < self.MATCH_THRESHOLD // 2:
                QMessageBox.warning(self, "警告", "部分有效图像匹配度过低，排序可能不准确")
            sorted_idxs.append(next_idx)
            remaining_idxs.remove(next_idx)

        # 5. 按序排列图像
        sorted_images = [images[idx] for idx in sorted_idxs]
        return sorted_images

    # ========== 先排除错误图像，再排序拼接 ==========
    def perform_stitching(self):
        if len(self.images) < 2:
            QMessageBox.warning(self, "警告", "请至少添加两幅图像")
            return

        try:
            feature_method = self.cb_feature.currentText()
            max_features = self.sliderMaxFeatures.value()
            match_thresh = self.sliderMatchThresh.value() / 100.0

            # 显示当前参数
            QtWidgets.QMessageBox.information(self, "参数设置",
                                              f"当前参数：\n特征点算法：{feature_method}\n"
                                              f"特征点数量：{max_features}\n"
                                              f"匹配阈值：{match_thresh:.2f}")

            # 步骤1：排除错误图像
            QMessageBox.information(self, "提示", "正在筛选有效图像（排除错误图像），请稍候...")
            self.valid_images, self.valid_image_paths, invalid_paths = self.filter_invalid_images(
                feature_method=feature_method
            )

            # 提示排除结果
            if invalid_paths:
                invalid_str = "\n- " + "\n- ".join(invalid_paths)
                QtWidgets.QMessageBox.information(self, "筛选结果",
                                        f"已排除以下错误图像：{invalid_str}\n\n剩余有效图像数量：{len(self.valid_images)}")
            else:
                QtWidgets.QMessageBox.information(self, "筛选结果", "未检测到错误图像，所有图像均有效")

            # 检查有效图像数量
            if len(self.valid_images) < 2:
                QMessageBox.warning(self, "警告", f"有效图像数量不足（仅{len(self.valid_images)}张），无法拼接")
                return

            # 步骤2：对有效图像自适应排序
            QMessageBox.information(self, "提示", "正在自动识别图像顺序，请稍候...")
            self.sorted_images = self.sort_images_by_features(
                self.valid_images,
                feature_method=feature_method
            )

            # 步骤3：按排序后的顺序拼接
            stitched_result = self.sorted_images[0].copy()
            for i in range(1, len(self.sorted_images)):
                img_next = self.sorted_images[i]
                if feature_method == "SIFT":
                    stitcher = MultiBandImageStitcher(match_ratio=match_thresh)
                    stitched_result, _ = stitcher.stitch(stitched_result, img_next)
                elif feature_method == "ORB":
                    temp_path1 = f"temp_{i - 1}.png"
                    temp_path2 = f"temp_{i}.png"
                    cv2.imwrite(temp_path1, stitched_result)
                    cv2.imwrite(temp_path2, img_next)
                    stitched_rgb = stitch_images(temp_path1, temp_path2, num_keypoints=max_features)
                    stitched_result = cv2.cvtColor(stitched_rgb, cv2.COLOR_RGB2BGR)
                    # 清理临时文件
                    if os.path.exists(temp_path1):
                        os.remove(temp_path1)
                    if os.path.exists(temp_path2):
                        os.remove(temp_path2)

                if stitched_result is None:
                    raise ValueError(f"第{i + 1}幅图像拼接失败")

            self.stitched_image = stitched_result
            self.display_image(self.stitched_image, self.lbl_add)
            QMessageBox.information(self, "成功", "错误图像已排除，图像已自动排序并拼接完成！")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"拼接失败: {str(e)}")
            # 清理临时文件
            for i in range(len(self.images)):
                temp_path1 = f"temp_{i - 1}.png"
                temp_path2 = f"temp_{i}.png"
                if os.path.exists(temp_path1):
                    os.remove(temp_path1)
                if os.path.exists(temp_path2):
                    os.remove(temp_path2)

    def display_image(self, cv_image, label):
        if cv_image is None:
            return

        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        h, w, c = rgb_image.shape
        label_width = label.width()
        label_height = label.height()

        scale = min(label_width / w, label_height / h)
        new_width = int(w * scale)
        new_height = int(h * scale)

        resized_image = cv2.resize(rgb_image, (new_width, new_height))
        q_image = QImage(
            resized_image.data,
            resized_image.shape[1],
            resized_image.shape[0],
            resized_image.strides[0],
            QImage.Format_RGB888
        )
        label.setPixmap(QPixmap.fromImage(q_image))

    def save_stitched_image(self):
        if self.stitched_image is None:
            QMessageBox.warning(self, "警告", "没有可保存的拼接图像")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存拼接图像", "", "PNG图像 (*.png);;JPEG图像 (*.jpg);;所有文件 (*)"
        )

        if file_path:
            try:
                if not any(file_path.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.bmp']):
                    file_path += '.png'
                cv2.imwrite(file_path, self.stitched_image)
                QMessageBox.information(self, "成功", f"图像已保存到:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存图像失败: {str(e)}")

    def reset_interface(self):
        """重置所有状态"""
        self.images = []
        self.image_paths = []
        self.sorted_images = []
        self.valid_images = []
        self.valid_image_paths = []
        self.stitched_image = None
        self.image_model.clear()
        self.lbl_add.setText("拼接结果")
        self.sliderMaxFeatures.setValue(500)
        self.sliderMatchThresh.setValue(75)

        # 更新显示标签
        self.update_max_features_display(500)
        self.update_match_thresh_display(75)

        # 清理临时文件
        for i in range(10):
            temp_path1 = f"temp_{i}.png"
            if os.path.exists(temp_path1):
                os.remove(temp_path1)