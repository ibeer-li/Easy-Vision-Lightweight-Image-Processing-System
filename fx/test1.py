import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import warnings

warnings.filterwarnings('ignore')


class FeatureExtractor:
    """特征提取与匹配模块"""

    def __init__(self, nfeatures=5000, contrastThreshold=0.04, edgeThreshold=10, sigma=1.6):
        """
        初始化SIFT特征检测器

        参数:
        nfeatures: 保留的最佳特征数量
        contrastThreshold: 对比度阈值，用于过滤弱特征
        edgeThreshold: 边缘阈值
        sigma: 高斯模糊参数
        """
        # 创建SIFT特征检测器
        self.sift = cv2.SIFT_create(
            nfeatures=nfeatures,
            contrastThreshold=contrastThreshold,
            edgeThreshold=edgeThreshold,
            sigma=sigma
        )

        # 创建FLANN匹配器
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    def detect_and_compute(self, image):
        """
        检测图像中的特征点和描述子

        参数:
        image: 输入图像

        返回:
        keypoints: 特征点
        descriptors: 特征描述子
        """
        # 转换为灰度图像
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 检测特征点和计算描述子
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)

        return keypoints, descriptors

    def match_features(self, desc1, desc2, ratio_thresh=0.75):
        """
        匹配两幅图像的特征点

        参数:
        desc1: 第一幅图像的描述子
        desc2: 第二幅图像的描述子
        ratio_thresh: 最近邻距离比率阈值

        返回:
        good_matches: 筛选后的匹配对
        """
        # 使用KNN匹配
        matches = self.flann.knnMatch(desc1, desc2, k=2)

        # 应用Lowe's比率测试筛选匹配
        good_matches = []
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

        return good_matches

    def draw_matches(self, img1, kp1, img2, kp2, matches, max_matches=50):
        """
        绘制特征点匹配

        参数:
        img1, img2: 输入图像
        kp1, kp2: 特征点
        matches: 匹配对
        max_matches: 最大显示匹配数量

        返回:
        output_img: 显示匹配的图像
        """
        # 限制显示的匹配数量
        if len(matches) > max_matches:
            matches = matches[:max_matches]

        # 绘制匹配
        output_img = cv2.drawMatches(
            img1, kp1, img2, kp2, matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        return output_img


class CylindricalProjector:
    """柱面投影模块"""

    def __init__(self, focal_length=None):
        """
        初始化柱面投影器

        参数:
        focal_length: 焦距，如果为None则根据图像宽度估计
        """
        self.focal_length = focal_length

    def project_image(self, image, focal_length=None):
        """
        将图像投影到柱面

        参数:
        image: 输入图像
        focal_length: 焦距

        返回:
        projected: 柱面投影后的图像
        """
        if focal_length is None:
            if self.focal_length is None:
                # 默认使用图像宽度作为焦距
                focal_length = image.shape[1] / 2
            else:
                focal_length = self.focal_length

        h, w = image.shape[:2]
        center_x = w / 2
        center_y = h / 2

        # 创建输出图像
        projected = np.zeros_like(image)

        # 对于输出图像的每个像素
        for y in range(h):
            for x in range(w):
                # 柱面投影公式
                theta = np.arctan((x - center_x) / focal_length)
                h_ = (y - center_y) / np.sqrt((x - center_x) ** 2 + focal_length ** 2)

                # 计算原图像坐标
                src_x = focal_length * np.tan(theta) + center_x
                src_y = focal_length * h_ + center_y

                # 双线性插值
                if 0 <= src_x < w - 1 and 0 <= src_y < h - 1:
                    x1, y1 = int(src_x), int(src_y)
                    x2, y2 = x1 + 1, y1 + 1

                    # 计算权重
                    a = src_x - x1
                    b = src_y - y1

                    # 插值
                    for c in range(image.shape[2]):
                        val = (1 - a) * (1 - b) * image[y1, x1, c] + \
                              a * (1 - b) * image[y1, x2, c] + \
                              (1 - a) * b * image[y2, x1, c] + \
                              a * b * image[y2, x2, c]
                        projected[y, x, c] = np.clip(val, 0, 255)

        return projected.astype(np.uint8)

    def project_images(self, images, focal_length=None):
        """
        批量投影图像

        参数:
        images: 图像列表
        focal_length: 焦距

        返回:
        projected_images: 投影后的图像列表
        """
        projected_images = []
        for img in images:
            projected = self.project_image(img, focal_length)
            projected_images.append(projected)

        return projected_images


class HomographyEstimator:
    """单应性矩阵估计模块"""

    def __init__(self, ransac_thresh=5.0, max_iters=2000):
        """
        初始化单应性矩阵估计器

        参数:
        ransac_thresh: RANSAC算法阈值
        max_iters: 最大迭代次数
        """
        self.ransac_thresh = ransac_thresh
        self.max_iters = max_iters

    def estimate_homography(self, kp1, kp2, matches):
        """
        估计两幅图像间的单应性矩阵

        参数:
        kp1, kp2: 特征点
        matches: 匹配对

        返回:
        H: 单应性矩阵
        mask: 内点掩码
        """
        if len(matches) < 4:
            print(f"匹配点数量不足: {len(matches)} < 4")
            return None, None

        # 提取匹配点坐标
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # 使用RANSAC估计单应性矩阵
        H, mask = cv2.findHomography(
            src_pts, dst_pts,
            cv2.RANSAC,
            ransacReprojThreshold=self.ransac_thresh,
            maxIters=self.max_iters
        )

        # 计算内点数量
        inliers = np.sum(mask)
        inlier_ratio = inliers / len(matches) if len(matches) > 0 else 0
        print(f"匹配点总数: {len(matches)}, 内点数量: {inliers}, 内点比例: {inlier_ratio:.2f}")

        return H, mask

    def warp_image(self, img, H, output_size=None):
        """
        应用单应性变换

        参数:
        img: 输入图像
        H: 单应性矩阵
        output_size: 输出图像大小

        返回:
        warped: 变换后的图像
        """
        if output_size is None:
            h, w = img.shape[:2]
            output_size = (w * 2, h)

        # 应用单应性变换
        warped = cv2.warpPerspective(img, H, output_size)

        return warped


class ImageBlender:
    """图像融合模块"""

    def __init__(self, blend_width=20):
        """
        初始化图像融合器

        参数:
        blend_width: 融合区域宽度
        """
        self.blend_width = blend_width

    def simple_merge(self, img1, img2):
        """
        简单合并两张图像（直接覆盖）

        参数:
        img1: 基准图像
        img2: 待融合图像

        返回:
        merged: 融合后的图像
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 创建输出图像
        output_h = max(h1, h2)
        output_w = w1 + w2
        merged = np.zeros((output_h, output_w, 3), dtype=np.uint8)

        # 将第一张图像放在左边
        merged[:h1, :w1] = img1

        # 将第二张图像放在右边
        merged[:h2, w1:w1 + w2] = img2

        return merged

    def alpha_blend(self, img1, img2, overlap_start, overlap_end):
        """
        使用alpha混合处理拼接缝

        参数:
        img1: 基准图像
        img2: 待融合图像
        overlap_start: 重叠区域起始位置
        overlap_end: 重叠区域结束位置

        返回:
        blended: 融合后的图像
        """
        h, w = img1.shape[:2]
        blended = img1.copy()

        # 计算重叠区域宽度
        overlap_width = overlap_end - overlap_start

        # 对重叠区域进行alpha混合
        for x in range(overlap_start, overlap_end):
            # 计算alpha值（从1到0线性过渡）
            alpha = 1.0 - (x - overlap_start) / overlap_width

            # 对每个通道进行混合
            for c in range(3):
                blended[:, x, c] = (alpha * img1[:, x, c] +
                                    (1 - alpha) * img2[:, x, c]).astype(np.uint8)

        # 将非重叠区域的img2复制到结果中
        blended[:, overlap_end:] = img2[:, overlap_end:]

        return blended

    def multiband_blend(self, img1, img2, overlap_start, overlap_end, num_bands=5):
        """
        使用多频段混合处理拼接缝

        参数:
        img1: 基准图像
        img2: 待融合图像
        overlap_start: 重叠区域起始位置
        overlap_end: 重叠区域结束位置
        num_bands: 频段数量

        返回:
        blended: 融合后的图像
        """
        h, w = img1.shape[:2]
        blended = np.zeros_like(img1)

        # 分离重叠区域和非重叠区域
        non_overlap_left = img1[:, :overlap_start]
        overlap_region1 = img1[:, overlap_start:overlap_end]
        overlap_region2 = img2[:, overlap_start:overlap_end]
        non_overlap_right = img2[:, overlap_end:]

        # 对每个通道分别进行多频段混合
        for c in range(3):
            # 获取重叠区域
            region1 = overlap_region1[:, :, c].astype(np.float32)
            region2 = overlap_region2[:, :, c].astype(np.float32)

            # 创建高斯金字塔
            gp1 = [region1]
            gp2 = [region2]

            for i in range(num_bands):
                region1 = cv2.pyrDown(region1)
                region2 = cv2.pyrDown(region2)
                gp1.append(region1)
                gp2.append(region2)

            # 创建拉普拉斯金字塔
            lp1 = [gp1[num_bands - 1]]
            lp2 = [gp2[num_bands - 1]]

            for i in range(num_bands - 1, 0, -1):
                size = (gp1[i - 1].shape[1], gp1[i - 1].shape[0])
                ge1 = cv2.pyrUp(gp1[i], dstsize=size)
                ge2 = cv2.pyrUp(gp2[i], dstsize=size)

                lp1.append(gp1[i - 1] - ge1)
                lp2.append(gp2[i - 1] - ge2)

            # 混合拉普拉斯金字塔
            LS = []
            for la, lb in zip(lp1, lp2):
                rows, cols = la.shape

                # 创建混合掩码
                blend_mask = np.zeros((rows, cols), dtype=np.float32)
                for col in range(cols):
                    alpha = 1.0 - col / cols
                    blend_mask[:, col] = alpha

                # 混合
                ls = la * blend_mask + lb * (1.0 - blend_mask)
                LS.append(ls)

            # 重建混合后的图像
            blended_overlap = LS[0]
            for i in range(1, num_bands):
                size = (LS[i].shape[1], LS[i].shape[0])
                blended_overlap = cv2.pyrUp(blended_overlap, dstsize=size)
                blended_overlap = blended_overlap + LS[i]

            # 限制像素值范围
            blended_overlap = np.clip(blended_overlap, 0, 255).astype(np.uint8)

            # 将混合后的区域放回完整图像
            blended[:, :overlap_start, c] = non_overlap_left[:, :, c]
            blended[:, overlap_start:overlap_end, c] = blended_overlap
            blended[:, overlap_end:, c] = non_overlap_right[:, :, c]

        return blended

    def remove_black_borders(self, image):
        """
        移除图像的黑边

        参数:
        image: 输入图像

        返回:
        cropped: 裁剪后的图像
        bbox: 边界框 (x, y, w, h)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 创建二值图像，非黑色像素为白色
        _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        # 找到非黑色区域的轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return image, (0, 0, image.shape[1], image.shape[0])

        # 找到最大的轮廓
        largest_contour = max(contours, key=cv2.contourArea)

        # 获取边界矩形
        x, y, w, h = cv2.boundingRect(largest_contour)

        # 裁剪图像
        cropped = image[y:y + h, x:x + w]

        return cropped, (x, y, w, h)


class ImageStitcher:
    """图像拼接主类"""

    def __init__(self, focal_length=None, blend_method='alpha'):
        """
        初始化图像拼接器

        参数:
        focal_length: 柱面投影焦距
        blend_method: 融合方法 ('simple', 'alpha', 'multiband')
        """
        self.feature_extractor = FeatureExtractor()
        self.projector = CylindricalProjector(focal_length)
        self.homography_estimator = HomographyEstimator()
        self.blender = ImageBlender()
        self.blend_method = blend_method

    def stitch(self, img1, img2, show_matches=False):
        """
        拼接两幅图像

        参数:
        img1, img2: 输入图像
        show_matches: 是否显示匹配点

        返回:
        result: 拼接结果
        """
        print("步骤1: 柱面投影...")
        # 柱面投影
        img1_proj = self.projector.project_image(img1)
        img2_proj = self.projector.project_image(img2)

        print("步骤2: 特征检测与匹配...")
        # 特征检测
        kp1, desc1 = self.feature_extractor.detect_and_compute(img1_proj)
        kp2, desc2 = self.feature_extractor.detect_and_compute(img2_proj)

        # 特征匹配
        matches = self.feature_extractor.match_features(desc1, desc2)

        if show_matches:
            # 显示匹配结果
            matches_img = self.feature_extractor.draw_matches(
                img1_proj, kp1, img2_proj, kp2, matches
            )
            plt.figure(figsize=(15, 10))
            plt.imshow(cv2.cvtColor(matches_img, cv2.COLOR_BGR2RGB))
            plt.title("特征点匹配结果")
            plt.axis('off')
            plt.show()

        print("步骤3: 估计单应性矩阵...")
        # 估计单应性矩阵
        H, mask = self.homography_estimator.estimate_homography(kp1, kp2, matches)

        if H is None:
            print("无法估计单应性矩阵，尝试简单拼接")
            return self.blender.simple_merge(img1_proj, img2_proj)

        print("步骤4: 图像变换...")
        # 计算输出图像大小
        h1, w1 = img1_proj.shape[:2]
        h2, w2 = img2_proj.shape[:2]

        # 计算变换后图像的角点
        corners1 = np.array([[0, 0], [0, h1], [w1, h1], [w1, 0]], dtype=np.float32).reshape(-1, 1, 2)
        corners2 = np.array([[0, 0], [0, h2], [w2, h2], [w2, 0]], dtype=np.float32).reshape(-1, 1, 2)
        corners2_transformed = cv2.perspectiveTransform(corners2, H)

        # 合并角点
        all_corners = np.concatenate([corners1, corners2_transformed], axis=0)

        # 计算输出图像大小
        [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

        output_size = (x_max - x_min, y_max - y_min)

        # 计算平移矩阵
        translation_matrix = np.array([[1, 0, -x_min],
                                       [0, 1, -y_min],
                                       [0, 0, 1]])

        # 应用平移矩阵
        H_translated = translation_matrix.dot(H)

        # 变换图像
        warped_img2 = cv2.warpPerspective(img2_proj, H_translated, output_size)

        # 创建全景图基底
        panorama = np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)

        # 将第一张图像放置到正确位置
        panorama[-y_min:h1 - y_min, -x_min:w1 - x_min] = img1_proj

        print("步骤5: 图像融合...")
        # 找到重叠区域
        overlap_mask = np.all(panorama != 0, axis=2) & np.all(warped_img2 != 0, axis=2)
        overlap_indices = np.where(overlap_mask)

        if len(overlap_indices[0]) > 0:
            # 计算重叠区域的x坐标范围
            overlap_x_min = np.min(overlap_indices[1])
            overlap_x_max = np.max(overlap_indices[1])

            # 使用选择的融合方法
            if self.blend_method == 'simple':
                # 简单合并：img2覆盖重叠区域
                panorama[overlap_mask] = warped_img2[overlap_mask]
                # 添加img2的非重叠部分
                non_overlap_mask = ~overlap_mask & np.any(warped_img2 != 0, axis=2)
                panorama[non_overlap_mask] = warped_img2[non_overlap_mask]

            elif self.blend_method == 'alpha':
                # Alpha混合
                for y in range(output_size[1]):
                    row1 = panorama[y]
                    row2 = warped_img2[y]

                    # 找到重叠的列
                    overlap_cols = np.where(overlap_mask[y])[0]
                    if len(overlap_cols) > 0:
                        overlap_start = overlap_cols[0]
                        overlap_end = overlap_cols[-1] + 1
                        overlap_width = overlap_end - overlap_start

                        # 对每个重叠列进行alpha混合
                        for i, x in enumerate(range(overlap_start, overlap_end)):
                            alpha = 1.0 - i / overlap_width
                            panorama[y, x] = (alpha * row1[x] + (1 - alpha) * row2[x]).astype(np.uint8)

                    # 添加img2的非重叠部分
                    non_overlap_cols = np.where(~overlap_mask[y] & np.any(warped_img2[y] != 0, axis=1))[0]
                    panorama[y, non_overlap_cols] = warped_img2[y, non_overlap_cols]

            elif self.blend_method == 'multiband':
                # 多频段混合（简化版）
                # 这里使用alpha混合作为多频段混合的替代
                for y in range(output_size[1]):
                    row1 = panorama[y]
                    row2 = warped_img2[y]

                    # 找到重叠的列
                    overlap_cols = np.where(overlap_mask[y])[0]
                    if len(overlap_cols) > 0:
                        overlap_start = overlap_cols[0]
                        overlap_end = overlap_cols[-1] + 1

                        # 对重叠区域进行混合
                        blended_row = self.blender.alpha_blend(
                            row1.reshape(1, -1, 3),
                            row2.reshape(1, -1, 3),
                            overlap_start,
                            overlap_end
                        )
                        panorama[y] = blended_row.reshape(-1, 3)

                    # 添加img2的非重叠部分
                    non_overlap_cols = np.where(~overlap_mask[y] & np.any(warped_img2[y] != 0, axis=1))[0]
                    panorama[y, non_overlap_cols] = warped_img2[y, non_overlap_cols]
        else:
            # 没有重叠区域，简单拼接
            panorama = self.blender.simple_merge(panorama, warped_img2)

        print("步骤6: 移除黑边...")
        # 移除黑边
        result, bbox = self.blender.remove_black_borders(panorama)

        return result


def main():
    """主函数"""
    # 读取图像
    print("读取图像...")
    img1 = cv2.imread(r'C:\Users\34944\Desktop\Image_Qt1\stitch_photo\stitch1_1.jpg')  # 请替换为您的第一张图像路径
    img2 = cv2.imread(r'C:\Users\34944\Desktop\Image_Qt1\stitch_photo\stitch1_2.jpg')  # 请替换为您的第二张图像路径

    # 检查图像是否成功加载
    if img1 is None or img2 is None:
        # 如果图像文件不存在，创建示例图像
        print("未找到图像文件，创建示例图像...")
        img1 = np.zeros((400, 400, 3), dtype=np.uint8)
        img2 = np.zeros((400, 400, 3), dtype=np.uint8)

        # 创建一些简单的图案
        cv2.rectangle(img1, (50, 50), (350, 350), (0, 0, 255), -1)
        cv2.circle(img1, (200, 200), 100, (255, 0, 0), -1)

        cv2.rectangle(img2, (50, 50), (350, 350), (0, 255, 0), -1)
        cv2.circle(img2, (250, 200), 100, (0, 255, 255), -1)

        # 添加一些文本
        cv2.putText(img1, "Image 1", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(img2, "Image 2", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # 显示原始图像
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title("图像1")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title("图像2")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # 创建图像拼接器
    stitcher = ImageStitcher(focal_length=500, blend_method='alpha')

    # 执行拼接
    print("开始图像拼接...")
    result = stitcher.stitch(img1, img2, show_matches=True)

    # 显示拼接结果
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("拼接结果")
    plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()