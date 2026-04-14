# 测试导入 DocScanWindow 类
print("开始测试导入 DocScanWindow 类...")

try:
    from doc_scan_window import DocScanWindow
    print("✓ DocScanWindow 类导入成功")
except Exception as e:
    print(f"✗ DocScanWindow 类导入失败: {e}")
    import traceback
    traceback.print_exc()

print("测试完成")
