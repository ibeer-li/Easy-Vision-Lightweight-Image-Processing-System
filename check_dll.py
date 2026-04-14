"""
检查 c10.dll 的依赖项
"""
import os
import sys

def find_dll_in_path(dll_name):
    """在 PATH 中查找 DLL"""
    for path in os.environ.get('PATH', '').split(';'):
        dll_path = os.path.join(path, dll_name)
        if os.path.exists(dll_path):
            return dll_path
    
    # 检查 System32 和 SysWOW64
    system_root = os.environ.get('SystemRoot', 'C:\\Windows')
    for subdir in ['System32', 'SysWOW64']:
        dll_path = os.path.join(system_root, subdir, dll_name)
        if os.path.exists(dll_path):
            return dll_path
    
    return None

def check_c10_dependencies():
    """检查 c10.dll 的依赖"""
    torch_lib = r"C:\Users\33175\AppData\Local\Programs\Python\Python311\Lib\site-packages\torch\lib"
    c10_path = os.path.join(torch_lib, "c10.dll")
    
    print("=" * 60)
    print("检查 c10.dll 依赖")
    print("=" * 60)
    print(f"\nc10.dll 路径: {c10_path}")
    print(f"文件存在: {os.path.exists(c10_path)}")
    
    # 使用 pefile 分析依赖
    try:
        import pefile
        pe = pefile.PE(c10_path)
        
        print("\n依赖的 DLL 文件:")
        print("-" * 60)
        
        if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                dll_name = entry.dll.decode('utf-8', errors='ignore')
                found_path = find_dll_in_path(dll_name)
                status = "✓" if found_path else "✗ 缺失"
                location = f" ({found_path})" if found_path else ""
                print(f"  {status} {dll_name}{location}")
        else:
            print("  无法获取导入表")
            
    except ImportError:
        print("\n请先安装 pefile: pip install pefile")
    except Exception as e:
        print(f"\n分析失败: {e}")
    
    # 检查关键的运行时库
    print("\n" + "=" * 60)
    print("检查关键的 MSVC 运行时库")
    print("=" * 60)
    
    msvc_dlls = [
        'vcruntime140.dll',
        'vcruntime140_1.dll',
        'msvcp140.dll',
        'msvcp140_1.dll',
        'msvcp140_2.dll',
        'api-ms-win-crt-runtime-l1-1-0.dll',
        'api-ms-win-crt-heap-l1-1-0.dll',
        'api-ms-win-crt-string-l1-1-0.dll',
    ]
    
    for dll in msvc_dlls:
        found_path = find_dll_in_path(dll)
        status = "✓" if found_path else "✗ 缺失"
        print(f"  {status} {dll}")
    
    # 检查 Intel OpenMP
    print("\n" + "=" * 60)
    print("检查 Intel OpenMP")
    print("=" * 60)
    
    openmp_dlls = [
        'libiomp5md.dll',
        'libiompstubs5md.dll',
    ]
    
    for dll in openmp_dlls:
        found_path = find_dll_in_path(dll)
        if not found_path:
            found_path = os.path.join(torch_lib, dll)
        status = "✓" if found_path and os.path.exists(found_path) else "✗ 缺失"
        print(f"  {status} {dll}")

if __name__ == "__main__":
    check_c10_dependencies()
