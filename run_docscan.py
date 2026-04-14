# 直接运行文档扫描模块
import sys
from PyQt5.QtWidgets import QApplication
from doc_scan_window import DocScanWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DocScanWindow()
    window.show()
    sys.exit(app.exec_())
