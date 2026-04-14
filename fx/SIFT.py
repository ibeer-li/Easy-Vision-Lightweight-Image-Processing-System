import cv2
import numpy as np


class MultiBandImageStitcher:
    """
    多频段融合图像拼接器
    支持SIFT特征检测、RANSAC单应性矩阵估计和多频段融合
    """
    def __init__(self, overlap_width=150, pyramid_levels=5, match_ratio=0.75):
        """
        初始化拼接器

        Args:
            overlap_width: 重叠区域宽度（像素）
            pyramid_levels: 金字塔层数
            match_ratio: 特征匹配比例阈值
        """
        self.overlap_width = overlap_width
        self.pyramid_levels = pyramid_levels
        self.match_ratio = match_ratio
        self.H = None  # 单应性矩阵

    def detect_and_match_features(self, image1, image2):
        """
        检测图像特征并进行匹配

        Args:
            image1: 左侧图像
            image2: 右侧图像

        Returns:
            matches: 匹配的特征点对
            kp1: 图像1的关键点
            kp2: 图像2的关键点
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

        # 使用SIFT检测关键点和描述符
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(gray1, None)
        kp2, des2 = sift.detectAndCompute(gray2, None)

        # 暴力匹配
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        raw_matches = matcher.knnMatch(des1, des2, 2)

        # 筛选好的匹配点
        good_matches = []
        good_kp1_idx = []
        good_kp2_idx = []

        for matchA, matchB in raw_matches:
            if matchA.distance < matchB.distance * self.match_ratio:
                good_matches.append(matchA)
                good_kp1_idx.append(matchA.queryIdx)
                good_kp2_idx.append(matchA.trainIdx)

        return good_matches, kp1, kp2, good_kp1_idx, good_kp2_idx

    def compute_homography(self, kp1, kp2, good_kp1_idx, good_kp2_idx):
        """
        计算单应性矩阵

        Args:
            kp1: 图像1的关键点
            kp2: 图像2的关键点
            good_kp1_idx: 图像1中好的匹配点索引
            good_kp2_idx: 图像2中好的匹配点索引

        Returns:
            H: 单应性矩阵
            status: RANSAC状态
        """
        if len(good_kp1_idx) > 4:
            # 获取匹配点的坐标
            pts1 = np.float32([kp1[i].pt for i in good_kp1_idx])
            pts2 = np.float32([kp2[i].pt for i in good_kp2_idx])

            # 使用RANSAC计算单应性矩阵
            H, status = cv2.findHomography(pts2, pts1, cv2.RANSAC)
            self.H = H
            return H, status
        else:
            raise ValueError("没有找到足够的匹配点进行单应性矩阵计算")

    def create_blending_mask(self, img1_shape, img2_shape, H):
        """
        创建融合掩码

        Args:
            img1_shape: 图像1的形状
            img2_shape: 图像2的形状
            H: 单应性矩阵

        Returns:
            mask: 融合掩码
        """
        height, width = img1_shape[0], img1_shape[1] + img2_shape[1]
        mask = np.zeros((height, width), dtype=np.float32)

        # 计算变换后右图的边界
        corners = np.array([[0, 0, 1],
                            [0, img2_shape[0], 1],
                            [img2_shape[1], 0, 1],
                            [img2_shape[1], img2_shape[0], 1]])

        transformed_corners = []
        for corner in corners:
            pt = np.dot(H, corner)
            pt = pt / pt[2]
            transformed_corners.append(pt[:2])

        transformed_corners = np.array(transformed_corners)
        min_x = int(np.min(transformed_corners[:, 0]))

        # 创建渐变掩码
        blend_start = max(min_x - self.overlap_width // 2, img1_shape[1] - self.overlap_width)
        blend_end = min(min_x + self.overlap_width // 2, img1_shape[1] + self.overlap_width)

        # 左侧区域（完全使用img1）
        mask[:, :blend_start] = 0

        # 重叠区域（渐变）
        for x in range(blend_start, blend_end):
            if x < blend_end:
                alpha = (x - blend_start) / (blend_end - blend_start)
                mask[:, x] = alpha

        # 右侧区域（完全使用img2）
        mask[:, blend_end:] = 1

        return mask

    def multi_band_blending(self, img1, img2, mask):
        """
        多频段融合

        Args:
            img1: 左侧图像
            img2: 右侧图像
            mask: 融合掩码

        Returns:
            blended_image: 融合后的图像
        """
        # 生成高斯金字塔
        gauss_pyr1 = [img1.astype(np.float32)]
        gauss_pyr2 = [img2.astype(np.float32)]
        gauss_mask = [mask.astype(np.float32)]

        for i in range(self.pyramid_levels - 1):
            img1_down = cv2.pyrDown(gauss_pyr1[i])
            img2_down = cv2.pyrDown(gauss_pyr2[i])
            mask_down = cv2.pyrDown(gauss_mask[i])

            gauss_pyr1.append(img1_down)
            gauss_pyr2.append(img2_down)
            gauss_mask.append(mask_down)

        # 生成拉普拉斯金字塔
        laplace_pyr1 = []
        laplace_pyr2 = []

        for i in range(self.pyramid_levels - 1):
            size = (gauss_pyr1[i].shape[1], gauss_pyr1[i].shape[0])
            img1_up = cv2.pyrUp(gauss_pyr1[i + 1], dstsize=size)
            img2_up = cv2.pyrUp(gauss_pyr2[i + 1], dstsize=size)

            laplace_pyr1.append(gauss_pyr1[i] - img1_up)
            laplace_pyr2.append(gauss_pyr2[i] - img2_up)

        # 最后一层直接使用高斯金字塔
        laplace_pyr1.append(gauss_pyr1[-1])
        laplace_pyr2.append(gauss_pyr2[-1])

        # 融合拉普拉斯金字塔
        blended_pyr = []
        for i in range(self.pyramid_levels):
            # 调整掩码大小以匹配当前金字塔层
            if i < len(gauss_mask):
                mask_resized = gauss_mask[i]
            else:
                mask_resized = cv2.resize(gauss_mask[-1],
                                          (laplace_pyr1[i].shape[1], laplace_pyr1[i].shape[0]))

            # 确保掩码是3通道（如果是彩色图像）
            if len(mask_resized.shape) == 2 and len(laplace_pyr1[i].shape) == 3:
                mask_resized = np.stack([mask_resized] * 3, axis=2)

            # 融合
            blended = laplace_pyr1[i] * (1 - mask_resized) + laplace_pyr2[i] * mask_resized
            blended_pyr.append(blended)

        # 重建图像
        result = blended_pyr[-1]
        for i in range(self.pyramid_levels - 2, -1, -1):
            size = (blended_pyr[i].shape[1], blended_pyr[i].shape[0])
            result = cv2.pyrUp(result, dstsize=size) + blended_pyr[i]

        return np.clip(result, 0, 255).astype(np.uint8)

    def warp_image(self, image, H, output_size):
        """
        对图像进行透视变换

        Args:
            image: 输入图像
            H: 单应性矩阵
            output_size: 输出图像大小 (width, height)

        Returns:
            warped_image: 变换后的图像
        """
        return cv2.warpPerspective(image, H, output_size)

    def crop_black_borders(self, image):
        """
        裁剪图像的黑边

        Args:
            image: 输入图像

        Returns:
            cropped_image: 裁剪后的图像
        """
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 找到非黑色像素的位置
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        # 找到所有非黑色像素的坐标
        coords = cv2.findNonZero(thresh)

        if coords is not None:
            # 获取边界矩形
            x, y, w, h = cv2.boundingRect(coords)
            # 裁剪图像
            cropped = image[y:y + h, x:x + w]
            return cropped
        return image

    def stitch(self, image_left, image_right, show_matches=False):
        """
        主拼接函数

        Args:
            image_left: 左侧图像
            image_right: 右侧图像
            show_matches: 是否显示特征匹配

        Returns:
            result: 拼接结果
            matches_img: 特征匹配图像（如果show_matches=True）
        """
        print("开始图像拼接...")

        # 1. 特征检测与匹配
        print("步骤1: 特征检测与匹配...")
        matches, kp1, kp2, good_kp1_idx, good_kp2_idx = self.detect_and_match_features(
            image_left, image_right
        )

        print(f"找到 {len(matches)} 个好的匹配点")

        # 2. 计算单应性矩阵
        print("步骤2: 计算单应性矩阵...")
        H, status = self.compute_homography(kp1, kp2, good_kp1_idx, good_kp2_idx)
        print(f"单应性矩阵:\n{H}")

        # 3. 确定输出画布大小
        output_width = image_left.shape[1] + image_right.shape[1]
        output_height = image_left.shape[0]

        # 4. 变换右侧图像
        print("步骤3: 变换右侧图像...")
        warped_right = self.warp_image(image_right, H, (output_width, output_height))

        # 5. 创建融合掩码
        print("步骤4: 创建融合掩码...")
        blend_mask = self.create_blending_mask(image_left.shape, image_right.shape, H)

        # 扩展掩码为3通道
        if len(blend_mask.shape) == 2:
            blend_mask_3ch = np.stack([blend_mask] * 3, axis=2)
        else:
            blend_mask_3ch = blend_mask

        # 6. 准备用于融合的图像
        img1_full = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        img1_full[0:image_left.shape[0], 0:image_left.shape[1]] = image_left
        img2_full = warped_right

        # 7. 多频段融合
        print("步骤5: 多频段融合...")
        result_blended = self.multi_band_blending(img1_full, img2_full, blend_mask_3ch)

        # 8. 处理非重叠区域
        # 左侧非重叠区域
        left_non_overlap = (blend_mask < 0.01)
        if len(left_non_overlap.shape) == 2:
            left_non_overlap = np.stack([left_non_overlap] * 3, axis=2)
        result_blended[left_non_overlap] = img1_full[left_non_overlap]

        # 右侧非重叠区域
        right_non_overlap = (blend_mask > 0.99)
        if len(right_non_overlap.shape) == 2:
            right_non_overlap = np.stack([right_non_overlap] * 3, axis=2)
        result_blended[right_non_overlap] = img2_full[right_non_overlap]

        # 9. 裁剪黑边
        print("步骤6: 裁剪黑边...")
        result_cropped = self.crop_black_borders(result_blended)

        # 10. 如果需要，绘制特征匹配
        matches_img = None
        if show_matches:
            matches_img = cv2.drawMatches(
                image_left, kp1, image_right, kp2, matches, None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )

        print("图像拼接完成!")
        return result_cropped, matches_img