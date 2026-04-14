# 直接运行文档扫描模块（带调试信息）
import sys
import traceback
from PyQt5.QtWidgets import QApplication

print("开始导入 DocScanWindow...")
try:
    from doc_scan_window import DocScanWindow
    print("DocScanWindow 导入成功")
except Exception as e:
    print(f"导入失败: {e}")
    traceback.print_exc()
    sys.exit(1)

if __name__ == "__main__":
    print("创建 QApplication...")
    app = QApplication(sys.argv)
    print("创建 DocScanWindow...")
    window = DocScanWindow()
    print("显示窗口...")
    window.show()
    print("进入事件循环...")
    sys.exit(app.exec_())
