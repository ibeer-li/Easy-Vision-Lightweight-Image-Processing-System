#!/usr/bin/env python3
# 测试文档识别模块是否能够正常打开

print("测试文档识别模块导入...")
try:
    from doc_scan_window import DocScanWindow
    print("✅ 成功导入DocScanWindow类")
    
    # 测试创建实例
    print("测试创建DocScanWindow实例...")
    window = DocScanWindow()
    print("✅ 成功创建DocScanWindow实例")
    
    print("🎉 文档识别模块测试通过！")
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()
