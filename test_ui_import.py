# 测试 UI 导入
print("开始测试 UI 导入...")

try:
    from doc_scan_ui import Ui_DocScanWindow
    print("✓ UI 导入成功")
except Exception as e:
    print(f"✗ UI 导入失败: {e}")
    import traceback
    traceback.print_exc()

print("测试完成")
