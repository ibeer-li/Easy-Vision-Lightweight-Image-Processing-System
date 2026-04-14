# 测试导入 doc_scan_window 模块
print("开始测试导入 doc_scan_window 模块...")

try:
    # 只导入模块，不创建实例
    import doc_scan_window
    print("✓ doc_scan_window 模块导入成功")
    
except Exception as e:
    print(f"✗ doc_scan_window 模块导入失败: {e}")
    import traceback
    traceback.print_exc()

print("导入测试完成")
