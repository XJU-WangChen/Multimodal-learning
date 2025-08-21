class MultiModalDataset(Dataset):
    def __init__(self, image_paths, tabular_features, labels, transform=None):
        self.image_paths = image_paths
        self.tabular_features = tabular_features
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        tabular_feature = self.tabular_features[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(tabular_feature, dtype=torch.float32), label


# 样例数据
image_paths = ["path_to_image1.jpg", "path_to_image2.jpg"]  # 图像路径
tabular_features = [[30.5, 100], [25.7, 90]]  # 株高和株数
labels = [1500, 1700]  # 产量

# 分割数据集
X_train_images, X_test_images, X_train_tabular, X_test_tabular, y_train, y_test = train_test_split(
    image_paths, tabular_features, labels, test_size=0.2, random_state=42
)

# 构建多模态数据集
train_dataset = MultiModalDataset(X_train_images, X_train_tabular, y_train, transform=transform)
test_dataset = MultiModalDataset(X_test_images, X_test_tabular, y_test, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


class MultiModalRegressionModel(nn.Module):
    def __init__(self, image_feature_dim, tabular_feature_dim):
        super(MultiModalRegressionModel, self).__init__()

        # 图像特征提取
        self.image_feature_extractor = FeatureExtractor()

        # 全连接层处理表格数据
        self.tabular_fc = nn.Sequential(
            nn.Linear(tabular_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64)
        )

        # 融合层和回归层
        self.fc = nn.Sequential(
            nn.Linear(image_feature_dim + 64, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, image, tabular_data):
        # 提取图像特征
        image_features = self.image_feature_extractor(image)

        # 处理表格特征
        tabular_features = self.tabular_fc(tabular_data)

        # 合并特征
        combined_features = torch.cat((image_features, tabular_features), dim=1)

        # 回归输出
        output = self.fc(combined_features)
        return output


# 参数设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultiModalRegressionModel(image_feature_dim=2048, tabular_feature_dim=2).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)


# 训练
def train_multi_modal_model(model, train_loader, criterion, optimizer, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, tabular_data, labels in train_loader:
            images = images.to(device)
            tabular_data = tabular_data.to(device)
            labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)

            # 前向传播
            outputs = model(images, tabular_data)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}")


# 测试
def evaluate_multi_modal_model(model, test_loader):
    model.eval()
    predictions, ground_truths = [], []
    with torch.no_grad():
        for images, tabular_data, labels in test_loader:
            images = images.to(device)
            tabular_data = tabular_data.to(device)
            outputs = model(images, tabular_data).cpu().numpy()
            predictions.extend(outputs.flatten())
            ground_truths.extend(labels)

    mse = mean_squared_error(ground_truths, predictions)
    print(f"Test MSE: {mse:.4f}")
    return predictions, ground_truths


# 运行训练和测试
train_multi_modal_model(model, train_loader, criterion, optimizer, num_epochs=10)
predictions, ground_truths = evaluate_multi_modal_model(model, test_loader)
