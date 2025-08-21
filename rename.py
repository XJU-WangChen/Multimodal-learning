# 用于对切割后的图片进行重命名
import os

def rename_png_files(directory):
    # 确保路径存在
    if not os.path.exists(directory):
        print(f"路径不存在: {directory}")
        return

    # 获取目录中的所有 .png 文件，按文件名排序
    # files = sorted([f for f in os.listdir(directory) if f.lower().endswith('.png')])
    files = sorted([f for f in os.listdir(directory) if f.lower().endswith('.jpg')])

    # 遍历文件并重命名
    for index, file_name in enumerate(files,start=5000):
        old_path = os.path.join(directory, file_name)
        new_name = f"{index:04d}.jpg"  # 生成新的文件名（例如：0000.png）
        new_path = os.path.join(directory, new_name)

        # 重命名文件
        os.rename(old_path, new_path)
        print(f"重命名: {file_name} -> {new_name}")

# 使用示例
target_directory = r"E:\workfiles\pythonProject3\raw8"  # 修改为你的目标目录路径
rename_png_files(target_directory)
