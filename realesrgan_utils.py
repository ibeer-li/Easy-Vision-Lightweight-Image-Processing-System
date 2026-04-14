"""
Real-ESRGAN 超分辨率工具
简化版实现，使用 OpenCV 的 DNN 模块
"""

import cv2
import numpy as np
import os


class RealESRGANUpscaler:
    """Real-ESRGAN 超分辨率工具类（简化版）"""
    
    def __init__(self, model_path=None, device=None):
        self.device = device if device else ('cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu')
        self.model = None
        self.model_path = model_path
        self.scale = 4
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            print("警告：未找到 Real-ESRGAN 模型，将使用传统插值方法")
            
    def load_model(self, model_path):
        """加载预训练模型"""
        try:
            # 使用 OpenCV DNN 加载 ONNX 模型
            self.model = cv2.dnn.readNetFromONNX(model_path)
            if self.model is not None:
                print(f"Real-ESRGAN 模型加载成功: {model_path}")
                # 设置后端
                if self.device == 'cuda':
                    self.model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    self.model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            else:
                print("模型加载失败")
        except Exception as e:
            print(f"加载模型失败: {e}")
            self.model = None
            
    def preprocess(self, img):
        """预处理图像"""
        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 归一化到 [0, 1]
        img = img.astype(np.float32) / 255.0
        return img
        
    def postprocess(self, output):
        """后处理输出"""
        # 裁剪到 [0, 1]
        output = np.clip(output, 0, 1)
        # 转换到 [0, 255]
        output = (output * 255.0).astype(np.uint8)
        # RGB to BGR
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        return output
        
    def upscale(self, img, outscale=4):
        """
        对图像进行超分辨率处理
        
        Args:
            img: 输入图像 (BGR格式)
            outscale: 输出缩放倍数
            
        Returns:
            超分辨率后的图像
        """
        h, w = img.shape[:2]
        
        if self.model is not None:
            try:
                # 预处理
                img_rgb = self.preprocess(img)
                
                # 创建 blob
                blob = cv2.dnn.blobFromImage(img_rgb, 1.0, (w, h), (0, 0, 0), swapRB=False, crop=False)
                
                # 设置输入
                self.model.setInput(blob)
                
                # 推理
                output = self.model.forward()
                
                # 后处理
                output = output.squeeze(0).transpose(1, 2, 0)
                sr_img = self.postprocess(output)
                
                # 调整输出尺寸
                if outscale != self.scale:
                    sr_h = int(h * outscale)
                    sr_w = int(w * outscale)
                    sr_img = cv2.resize(sr_img, (sr_w, sr_h), interpolation=cv2.INTER_LANCZOS4)
                    
                return sr_img
            except Exception as e:
                print(f"Real-ESRGAN 推理失败: {e}")
                # 降级到传统插值
                pass
        
        # 使用传统插值方法（降级方案）
        sr_h = int(h * outscale)
        sr_w = int(w * outscale)
        sr_img = cv2.resize(img, (sr_w, sr_h), interpolation=cv2.INTER_LANCZOS4)
        
        # 应用锐化增强细节
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sr_img = cv2.filter2D(sr_img, -1, kernel)
        
        return sr_img


def download_realesrgan_model(model_dir='models'):
    """
    下载 Real-ESRGAN 预训练模型
    
    Args:
        model_dir: 模型保存目录
        
    Returns:
        模型路径
    """
    import urllib.request
    
    os.makedirs(model_dir, exist_ok=True)
    
    # Real-ESRGAN x4 ONNX 模型
    # 新的下载地址
    model_url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.onnx'
    model_path = os.path.join(model_dir, 'RealESRGAN_x4plus.onnx')
    
    if not os.path.exists(model_path):
        print(f"正在下载 Real-ESRGAN 模型...")
        print(f"模型将保存到: {model_path}")
        try:
            urllib.request.urlretrieve(model_url, model_path)
            print("模型下载完成！")
        except Exception as e:
            print(f"模型下载失败: {e}")
            print("将使用传统插值方法")
            return None
    else:
        print(f"模型已存在: {model_path}")
        
    return model_path


# 全局变量，用于缓存模型
_realesrgan_upscaler = None


def get_realesrgan_upscaler(model_path=None):
    """
    获取 Real-ESRGAN 超分辨率工具（单例模式）
    
    Args:
        model_path: 模型路径，如果为 None 则自动下载
        
    Returns:
        RealESRGANUpscaler 实例
    """
    global _realesrgan_upscaler
    
    if _realesrgan_upscaler is None:
        if model_path is None:
            model_path = download_realesrgan_model()
        _realesrgan_upscaler = RealESRGANUpscaler(model_path)
        
    return _realesrgan_upscaler


def upscale_image(img, outscale=4, model_path=None):
    """
    对图像进行超分辨率处理（便捷函数）
    
    Args:
        img: 输入图像 (BGR格式)
        outscale: 输出缩放倍数
        model_path: 模型路径
        
    Returns:
        超分辨率后的图像
    """
    upscaler = get_realesrgan_upscaler(model_path)
    return upscaler.upscale(img, outscale)


if __name__ == '__main__':
    # 测试
    print("Real-ESRGAN 工具类已加载")
    print(f"使用设备: {'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'}")
