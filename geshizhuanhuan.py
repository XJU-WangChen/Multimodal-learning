from PIL import Image
import os


def convert_png_to_jpg(source_dir, target_dir):
    # 确保目标目录存在，如果不存在则创建
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # 遍历源目录中的所有文件
    for filename in os.listdir(source_dir):
        if filename.endswith('.png'):
            # 构建完整的文件路径
            file_path = os.path.join(source_dir, filename)
            # 打开图片
            img = Image.open(file_path)
            # 构建新的文件名，将.png替换为.jpg
            new_filename = os.path.splitext(filename)[0] + '.jpg'
            new_file_path = os.path.join(target_dir, new_filename)
            # 保存为jpg格式
            img.save(new_file_path, 'JPEG')
            print(f'Converted {filename} to {new_filename}')


# 使用示例
source_directory = r'E:\raw\400张'  # 替换为你的源目录路径
target_directory = r'E:\raw\400张'  # 替换为你的目标目录路径
convert_png_to_jpg(source_directory, target_directory)