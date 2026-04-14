"""
测试 doc_scan_window.py 中的 EDSR 加载
"""

import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("测试 doc_scan_window.py 中的 EDSR 加载...")

# 导入模块
try:
    from doc_scan_window import sr_model, load_super_resolution_model, EDSR_MODEL_PATH
    print("✅ 成功导入 doc_scan_window 模块")
    
except Exception as e:
    print(f"❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 检查 sr_model 状态
print(f"\nsr_model 状态: {sr_model}")
print(f"sr_model 类型: {type(sr_model)}")

# 重新加载模型
try:
    print(f"\n重新加载 EDSR 模型: {EDSR_MODEL_PATH}")
    test_model = load_super_resolution_model(EDSR_MODEL_PATH)
    print(f"重新加载结果: {test_model}")
    print(f"重新加载类型: {type(test_model)}")
    
    if test_model != 'opencv':
        print("✅ EDSR 模型加载成功")
    else:
        print("❌ EDSR 模型加载失败，使用 OpenCV")
        
except Exception as e:
    print(f"❌ 加载失败: {e}")
    import traceback
    traceback.print_exc()

print("\n测试完成!")
