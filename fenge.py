# 用于分割图片
from PIL import Image
import os

def process_images_in_directory(input_dir, output_dir, tile_size=(512, 512), overlap=(128, 128)):
    # 检查输出目录是否存在，不存在则创建
    os.makedirs(output_dir, exist_ok=True)

    # 遍历输入目录中的所有文件
    for file_name in os.listdir(input_dir):
        input_path = os.path.join(input_dir, file_name)

        # 检查是否是文件并且是图像文件
        if os.path.isfile(input_path) and file_name.lower().endswith(('png', 'jpg', 'jpeg', 'tiff', 'bmp', 'gif')):
            print(f"正在处理图像: {file_name}")

            # 打开图像并识别图像大小和格式
            with Image.open(input_path) as img:
                width, height = img.size
                img_format = img.format
                print(f"图像大小: {width}x{height}")
                print(f"图像格式: {img_format}")

                # 初始化计数器
                tile_count = 0
                tile_width, tile_height = tile_size
                overlap_width, overlap_height = overlap

                # 确定步长（步长小于块大小，表示会有重叠部分）
                step_x = tile_width - overlap_width
                step_y = tile_height - overlap_height

                # 遍历整个图像，确保覆盖所有区域
                for i in range(0, width, step_x):
                    for j in range(0, height, step_y):
                        # 确保块不会超出边界
                        end_x = min(i + tile_width, width)
                        end_y = min(j + tile_height, height)
                        start_x = max(0, end_x - tile_width)
                        start_y = max(0, end_y - tile_height)

                        # 计算当前块的区域
                        box = (start_x, start_y, end_x, end_y)
                        tile = img.crop(box)

                        # 保存块
                        tile_filename = f"{os.path.splitext(file_name)[0]}_{tile_count}.png"
                        tile_path = os.path.join(output_dir, tile_filename)
                        tile.save(tile_path, format='JPEG')
                        tile_count += 1

                print(f"图像 {file_name} 分割完成，共分割出 {tile_count} 个子图像。")

# 使用示例
input_directory = r"E:\workfiles\pythonProject3\raw"
output_directory = r"E:\workfiles\pythonProject3\raw8"
process_images_in_directory(input_directory, output_directory, tile_size=(512, 512), overlap=(128, 128))
