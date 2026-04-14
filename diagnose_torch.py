"""
PyTorch DLL 问题诊断脚本
"""
import os
import sys
import subprocess

def check_dll_dependencies(dll_path):
    """检查 DLL 的依赖项"""
    try:
        import pefile
        pe = pefile.PE(dll_path)
        
        print(f"\n检查 DLL: {dll_path}")
        print("-" * 50)
        
        missing_dlls = []
        
        if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                dll_name = entry.dll.decode('utf-8', errors='ignore')
                # 检查系统是否能找到这个 DLL
                found = False
                for path in os.environ['PATH'].split(';'):
                    if os.path.exists(os.path.join(path, dll_name)):
                        found = True
                        break
                if not found:
                    # 检查 System32
                    system32 = os.path.join(os.environ['SystemRoot'], 'System32')
                    syswow64 = os.path.join(os.environ['SystemRoot'], 'SysWOW64')
                    if os.path.exists(os.path.join(system32, dll_name)) or \
                       os.path.exists(os.path.join(syswow64, dll_name)):
                        found = True
                
                status = "✓" if found else "✗ 缺失"
                if not found:
                    missing_dlls.append(dll_name)
                print(f"  {status} {dll_name}")
        
        return missing_dlls
    except Exception as e:
        print(f"检查失败: {e}")
        return []

def main():
    print("=" * 60)
    print("PyTorch DLL 问题诊断")
    print("=" * 60)
    
    # 1. 检查 Python 版本
    print(f"\nPython 版本: {sys.version}")
    print(f"Python 路径: {sys.executable}")
    print(f"系统平台: {sys.platform}")
    
    # 2. 检查 PyTorch 安装路径
    try:
        import torch
        torch_path = torch.__file__
        print(f"\nPyTorch 安装路径: {torch_path}")
        print(f"PyTorch 版本: {torch.__version__}")
    except ImportError as e:
        print(f"\n✗ 无法导入 PyTorch: {e}")
        torch_path = None
    
    # 3. 检查 torch/lib 目录
    if torch_path:
        torch_lib = os.path.join(os.path.dirname(torch_path), 'lib')
        print(f"\nPyTorch lib 目录: {torch_lib}")
        
        if os.path.exists(torch_lib):
            print(f"目录存在: ✓")
            
            # 列出关键的 DLL 文件
            key_dlls = ['c10.dll', 'torch_python.dll', 'torch.dll', 'fbgemm.dll']
            print("\n关键 DLL 文件检查:")
            for dll in key_dlls:
                dll_full_path = os.path.join(torch_lib, dll)
                exists = os.path.exists(dll_full_path)
                status = "✓ 存在" if exists else "✗ 缺失"
                print(f"  {status} {dll}")
                
                if exists and dll == 'c10.dll':
                    # 检查 c10.dll 的依赖
                    missing = check_dll_dependencies(dll_full_path)
                    if missing:
                        print(f"\n  ⚠ c10.dll 缺少以下依赖:")
                        for m in missing:
                            print(f"    - {m}")
        else:
            print(f"目录存在: ✗")
    
    # 4. 检查环境变量
    print("\n" + "=" * 60)
    print("环境变量检查")
    print("=" * 60)
    
    # 检查 PATH
    path_dirs = os.environ.get('PATH', '').split(';')
    print(f"\nPATH 中的目录数: {len(path_dirs)}")
    
    # 检查是否包含 torch/lib
    torch_in_path = False
    for p in path_dirs:
        if 'torch' in p.lower() and 'lib' in p.lower():
            print(f"  ✓ 找到 torch/lib 在 PATH: {p}")
            torch_in_path = True
    
    if not torch_in_path:
        print("  ⚠ torch/lib 不在 PATH 环境变量中")
    
    # 5. 尝试修复建议
    print("\n" + "=" * 60)
    print("修复建议")
    print("=" * 60)
    
    print("""
如果上述检查发现问题，请尝试以下方法：

方法 1: 重新安装 PyTorch (推荐)
   pip uninstall torch torchvision -y
   pip cache purge
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

方法 2: 安装依赖包
   pip install mkl-service
   
方法 3: 检查 Intel MKL
   PyTorch 需要 Intel MKL 库，尝试安装:
   pip install intel-openmp

方法 4: 降级 PyTorch 版本
   如果 2.10.0 有问题，可以尝试 2.0.1:
   pip uninstall torch torchvision -y
   pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
""")

if __name__ == "__main__":
    main()
