import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


# 1. 自定义数据集
class CottonDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# 2. 图像预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. 数据准备
image_paths = ["path_to_image1.jpg", "path_to_image2.jpg"]  # 替换为实际图片路径
labels = [1500, 1700]  # 替换为实际产量数据
X_train, X_test, y_train, y_test = train_test_split(image_paths, labels, test_size=0.2, random_state=42)

train_dataset = CottonDataset(X_train, y_train, transform=transform)
test_dataset = CottonDataset(X_test, y_test, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


# 4. 使用预训练模型提取特征
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        base_model = models.resnet50(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-1])  # 去掉最后的分类层

    def forward(self, x):
        with torch.no_grad():  # 冻结预训练模型权重
            features = self.feature_extractor(x)
        return features.view(features.size(0), -1)  # 展平成向量


# 5. 回归模型
class RegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(RegressionModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        return self.fc(x)


# 6. 构建整体模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_extractor = FeatureExtractor().to(device)
regression_model = RegressionModel(input_dim=2048).to(device)  # ResNet50 输出特征维度为 2048

# 7. 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(regression_model.parameters(), lr=1e-3)


# 8. 训练回归模型
def train_model(feature_extractor, regression_model, train_loader, criterion, optimizer, num_epochs=10):
    regression_model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)

            # 提取特征
            features = feature_extractor(images)

            # 前向传播
            outputs = regression_model(features)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}")


# 9. 测试模型
def evaluate_model(feature_extractor, regression_model, test_loader):
    regression_model.eval()
    predictions, ground_truths = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            features = feature_extractor(images)
            outputs = regression_model(features).cpu().numpy()
            predictions.extend(outputs.flatten())
            ground_truths.extend(labels)

    mse = mean_squared_error(ground_truths, predictions)
    print(f"Test MSE: {mse:.4f}")
    return predictions, ground_truths


# 运行训练和测试
train_model(feature_extractor, regression_model, train_loader, criterion, optimizer, num_epochs=10)
predictions, ground_truths = evaluate_model(feature_extractor, regression_model, test_loader)

