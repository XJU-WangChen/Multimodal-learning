# 用于删除分割后重复的图片
import os
import hashlib
from PIL import Image

def calculate_image_hash(image_path):
    """
    计算图片的哈希值
    """
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")  # 确保一致的颜色模式
            img = img.resize((100, 100))  # 缩放图片以加速计算
            image_bytes = img.tobytes()
            return hashlib.md5(image_bytes).hexdigest()
    except Exception as e:
        print(f"无法处理图片 {image_path}，错误: {e}")
        return None

def find_and_remove_duplicates(directory):
    """
    检测目录下的重复图片并删除其中一个
    """
    if not os.path.isdir(directory):
        print(f"{directory} 不是一个有效的目录")
        return

    hash_map = {}
    duplicates = []

    for root, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(root, file)
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                image_hash = calculate_image_hash(file_path)
                if image_hash:
                    if image_hash in hash_map:
                        duplicates.append(file_path)
                    else:
                        hash_map[image_hash] = file_path

    # 删除重复图片
    for duplicate in duplicates:
        try:
            os.remove(duplicate)
            print(f"删除重复图片: {duplicate}")
        except Exception as e:
            print(f"无法删除 {duplicate}，错误: {e}")

    print(f"操作完成，共删除 {len(duplicates)} 张重复图片。")

# 示例用法
directory_path = r'E:\workfiles\pythonProject3\raw8'   # 替换为你的目标目录
find_and_remove_duplicates(directory_path)
