import os
import shutil

def copy_json_and_images(source_folder, target_folder):
    # 确保目标文件夹存在，如果不存在则创建
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(source_folder):
        if filename.endswith('.json'):
            # 获取JSON文件的完整路径
            json_file_path = os.path.join(source_folder, filename)
            # 复制JSON文件到目标文件夹
            shutil.copy2(json_file_path, target_folder)

            # 获取JSON文件的名称（不包含扩展名）
            base_name = os.path.splitext(filename)[0]
            # 常见的图片文件扩展名
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
            for ext in image_extensions:
                # 构造可能的图片文件名
                image_filename = base_name + ext
                image_file_path = os.path.join(source_folder, image_filename)
                # 检查图片文件是否存在
                if os.path.isfile(image_file_path):
                    # 复制图片文件到目标文件夹
                    shutil.copy2(image_file_path, target_folder)

if __name__ == "__main__":
    # 源文件夹路径，你需要将其替换为实际的源文件夹路径
    source_folder =r'E:\workfiles\pythonProject3\raw5'
    # 目标文件夹路径，你需要将其替换为实际的目标文件夹路径
    target_folder = r'E:\workfiles\pythonProject3\data1'
    copy_json_and_images(source_folder, target_folder)
    print("复制完成！")