import requests

def download_file(url, filename):
    """下载文件"""
    print(f"正在下载 {filename}...")
    try:
        # 添加 headers 模拟浏览器访问
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, stream=True, headers=headers)
        response.raise_for_status()  # 检查请求是否成功
        
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        
        print(f"下载完成: {filename}")
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False

# 下载 FSRCNN_x2.pb
url = "https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/dnn_superres/src/models/fsrcnn/FSRCNN_x2.pb"
filename = "FSRCNN_x2.pb"
download_file(url, filename)

# 下载 ESPCN_x2.pb
url = "https://raw.githubusercontent.com/opencv/opencv_contrib/master/modules/dnn_superres/src/models/espcn/ESPCN_x2.pb"
filename = "ESPCN_x2.pb"
download_file(url, filename)