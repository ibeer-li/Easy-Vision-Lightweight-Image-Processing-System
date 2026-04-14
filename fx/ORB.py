import cv2
import numpy as np
import warnings

warnings.filterwarnings('ignore')


class ImageStitcher:
    """
    图像拼接类，使用ORB特征检测和多频段融合
    """

    def __init__(self, num_keypoints=50, num_bands=5):
        """
        初始化图像拼接器

        参数:
        num_keypoints: 用于匹配的特征点数量
        num_bands: 多频段融合的金字塔层数
        """
        self.num_keypoints = num_keypoints
        self.num_bands = num_bands
        self.orb = cv2.ORB_create()
        self.bf = cv2.BFMatcher(normType=cv2.NORM_HAMMING, crossCheck=True)

    def _multi_band_blending(self, img1, img2, mask1, mask2):
        """
        多频段融合算法

        参数:
        img1, img2: 输入图像 (已对齐)
        mask1, mask2: 对应图像的掩码

        返回:
        融合后的图像
        """
        # 确保输入图像为浮点类型
        img1_float = img1.astype(np.float32)
        img2_float = img2.astype(np.float32)

        # 计算权重掩码
        weight1 = mask1.astype(np.float32) / 255.0
        weight2 = mask2.astype(np.float32) / 255.0

        # 在重叠区域，权重需要归一化
        overlap = np.logical_and(mask1 > 0, mask2 > 0)
        if np.any(overlap):
            # 创建距离场
            from scipy import ndimage

            # 计算到各自图像边界的距离
            dist1 = ndimage.distance_transform_edt(mask1)
            dist2 = ndimage.distance_transform_edt(mask2)

            # 归一化权重
            total_dist = dist1 + dist2
            # 避免除以零
            total_dist[total_dist == 0] = 1

            weight1 = dist1 / total_dist
            weight2 = dist2 / total_dist

        # 扩展权重到3个通道
        weight1_3ch = np.repeat(weight1[:, :, np.newaxis], 3, axis=2)
        weight2_3ch = np.repeat(weight2[:, :, np.newaxis], 3, axis=2)

        # 初始化高斯金字塔
        gaussian_pyramid1 = [img1_float]
        gaussian_pyramid2 = [img2_float]
        weight_pyramid1 = [weight1_3ch]
        weight_pyramid2 = [weight2_3ch]

        # 构建高斯金字塔
        for i in range(self.num_bands - 1):
            # 对图像进行高斯模糊和下采样
            gaussian1 = cv2.pyrDown(gaussian_pyramid1[-1])
            gaussian2 = cv2.pyrDown(gaussian_pyramid2[-1])

            # 对权重进行高斯模糊和下采样
            weight1_down = cv2.pyrDown(weight_pyramid1[-1])
            weight2_down = cv2.pyrDown(weight_pyramid2[-1])

            gaussian_pyramid1.append(gaussian1)
            gaussian_pyramid2.append(gaussian2)
            weight_pyramid1.append(weight1_down)
            weight_pyramid2.append(weight2_down)

        # 构建拉普拉斯金字塔
        laplacian_pyramid1 = []
        laplacian_pyramid2 = []

        for i in range(self.num_bands - 1):
            # 计算当前层的高斯上采样
            upsampled1 = cv2.pyrUp(gaussian_pyramid1[i + 1],
                                   dstsize=(gaussian_pyramid1[i].shape[1], gaussian_pyramid1[i].shape[0]))
            upsampled2 = cv2.pyrUp(gaussian_pyramid2[i + 1],
                                   dstsize=(gaussian_pyramid2[i].shape[1], gaussian_pyramid2[i].shape[0]))

            # 计算拉普拉斯金字塔层
            laplacian1 = gaussian_pyramid1[i] - upsampled1
            laplacian2 = gaussian_pyramid2[i] - upsampled2

            laplacian_pyramid1.append(laplacian1)
            laplacian_pyramid2.append(laplacian2)

        # 最后层是高斯金字塔的最后一层
        laplacian_pyramid1.append(gaussian_pyramid1[-1])
        laplacian_pyramid2.append(gaussian_pyramid2[-1])

        # 混合拉普拉斯金字塔
        blended_pyramid = []
        for i in range(self.num_bands):
            # 混合当前层
            blended = (laplacian_pyramid1[i] * weight_pyramid1[i] +
                       laplacian_pyramid2[i] * weight_pyramid2[i])
            blended_pyramid.append(blended)

        # 重建图像
        reconstructed = blended_pyramid[-1]
        for i in range(self.num_bands - 2, -1, -1):
            # 上采样
            reconstructed = cv2.pyrUp(reconstructed,
                                      dstsize=(blended_pyramid[i].shape[1], blended_pyramid[i].shape[0]))
            # 加上当前层的拉普拉斯分量
            reconstructed = reconstructed + blended_pyramid[i]

        # 确保值在有效范围内
        reconstructed = np.clip(reconstructed, 0, 255)

        return reconstructed.astype(np.uint8)

    def _draw_matches(self, img1, img2, kp1, kp2, matches, matches_to_draw=20):
        """
        绘制特征匹配图

        参数:
        img1, img2: 输入图像
        kp1, kp2: 特征点
        matches: 匹配对
        matches_to_draw: 要绘制的匹配对数量

        返回:
        特征匹配图
        """
        # 限制绘制的匹配对数量
        matches_to_draw = min(matches_to_draw, len(matches))
        matches_to_show = matches[:matches_to_draw]

        # 创建匹配图
        match_img = cv2.drawMatches(
            img1, kp1,
            img2, kp2,
            matches_to_show,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        return match_img

    def stitch(self, image1_path, image2_path, show_matches=False, matches_to_draw=20):
        """
        拼接两幅图像

        参数:
        image1_path: 第一幅图像路径
        image2_path: 第二幅图像路径
        show_matches: 是否返回特征匹配图
        matches_to_draw: 特征匹配图中显示的匹配对数量

        返回:
        如果show_matches为True: 返回(拼接图像, 特征匹配图)
        如果show_matches为False: 只返回拼接图像
        """
        # 读取图像
        img1 = cv2.imdecode(np.fromfile(image1_path, dtype=np.uint8), 1)
        if img1 is None:
            raise ValueError(f"无法读取图像: {image1_path}")
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)

        img2 = cv2.imdecode(np.fromfile(image2_path, dtype=np.uint8), 1)
        if img2 is None:
            raise ValueError(f"无法读取图像: {image2_path}")
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

        # 检测特征和描述符
        kp1, des1 = self.orb.detectAndCompute(img1, None)
        kp2, des2 = self.orb.detectAndCompute(img2, None)

        if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
            raise ValueError("图像特征点不足，无法进行匹配")

        # 特征匹配
        matches = self.bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) < 4:
            raise ValueError("匹配点不足，无法计算单应性矩阵")

        # 使用最佳匹配点
        good_matches = matches[:self.num_keypoints]

        # 提取匹配点坐标
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # 计算单应性矩阵
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

        if H is None:
            raise ValueError("无法计算单应性矩阵，请检查图像是否有足够的重叠区域")

        # 获取图像尺寸
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 计算变换后的角点
        corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
        transformed_corners2 = cv2.perspectiveTransform(corners2, H)

        # 计算输出图像尺寸
        all_corners = np.concatenate((
            np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2),
            transformed_corners2
        ), axis=0)

        [x_min, y_min] = np.int32(all_corners.min(axis=0).flatten() - 0.5)
        [x_max, y_max] = np.int32(all_corners.max(axis=0).flatten() + 0.5)

        # 计算平移变换矩阵
        translation_matrix = np.array([[1, 0, -x_min],
                                       [0, 1, -y_min],
                                       [0, 0, 1]], dtype=np.float32)

        # 计算输出图像尺寸
        output_width = int(x_max - x_min)
        output_height = int(y_max - y_min)

        # 变换图像
        result1 = cv2.warpPerspective(img1, translation_matrix, (output_width, output_height))
        H_combined = np.dot(translation_matrix, H)
        result2 = cv2.warpPerspective(img2, H_combined, (output_width, output_height))

        # 创建掩码
        mask1 = cv2.warpPerspective(
            np.ones((h1, w1), dtype=np.uint8) * 255,
            translation_matrix,
            (output_width, output_height)
        )
        mask2 = cv2.warpPerspective(
            np.ones((h2, w2), dtype=np.uint8) * 255,
            H_combined,
            (output_width, output_height)
        )

        # 多频段融合
        stitched_image = self._multi_band_blending(result1, result2, mask1, mask2)

        if show_matches:
            # 生成特征匹配图
            match_img = self._draw_matches(img1, img2, kp1, kp2, matches, matches_to_draw)
            return stitched_image, match_img
        else:
            return stitched_image


def stitch_images(image1_path, image2_path, output_path=None, show_matches=False,
                  matches_to_draw=20, num_keypoints=50, num_bands=5):
    """
    拼接两幅图像的主函数

    参数:
    image1_path: 第一幅图像路径
    image2_path: 第二幅图像路径
    output_path: 拼接结果保存路径，如果为None则不保存
    show_matches: 是否返回特征匹配图
    matches_to_draw: 特征匹配图中显示的匹配对数量
    num_keypoints: 用于匹配的特征点数量
    num_bands: 多频段融合的金字塔层数

    返回:
    如果show_matches为True: 返回(拼接图像, 特征匹配图)
    如果show_matches为False: 只返回拼接图像
    """
    # 创建拼接器对象
    stitcher = ImageStitcher(num_keypoints=num_keypoints, num_bands=num_bands)

    try:
        if show_matches:
            stitched_img, match_img = stitcher.stitch(
                image1_path, image2_path,
                show_matches=True,
                matches_to_draw=matches_to_draw
            )

            # 保存结果
            if output_path:
                # 保存拼接图像
                stitched_bgr = cv2.cvtColor(stitched_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(output_path, stitched_bgr)
                print(f"拼接图像已保存到: {output_path}")

                # 保存特征匹配图
                match_output_path = output_path.replace('.', '_matches.')
                match_bgr = cv2.cvtColor(match_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(match_output_path, match_bgr)
                print(f"特征匹配图已保存到: {match_output_path}")

            return stitched_img, match_img
        else:
            stitched_img = stitcher.stitch(image1_path, image2_path, show_matches=False)

            # 保存结果
            if output_path:
                stitched_bgr = cv2.cvtColor(stitched_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(output_path, stitched_bgr)
                print(f"拼接图像已保存到: {output_path}")

            return stitched_img

    except Exception as e:
        print(f"图像拼接失败: {str(e)}")
        return None