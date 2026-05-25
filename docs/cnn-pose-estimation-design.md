# CNN 位姿估计方案设计

## 1. 动机与目标

### 1.1 为什么要做

当前 pipeline 的传统方法（PnP、像素比率法）在合成数据上已达到毫米级精度。但它们的共同局限：

- 依赖完整的角点检测 → 遮挡、运动模糊、极端角度下直接失效
- 缺乏不确定性估计 → 不知道"这次估计有多可靠"

CNN 路线不是要替代传统方法，而是要覆盖传统方法的**失效域**。

### 1.2 路线规划

```
第一阶段: 复现传统方法
  用同样完整的角点检测 + 裁剪，验证 CNN 能否学到 PnP 的几何映射
  目的: 建立 baseline，搭建完整的数据-训练-评估管线

第二阶段: 扩展失效域
  生成遮挡/模糊数据 → 移除对角点检测的依赖 → 全图热点图 + 回归
  目的: 真正发挥 CNN 的优势
```

本文档只涉及第一阶段。

## 2. 数据管线

### 2.1 数据来源

现有 `data/dataset/` 下的合成数据：
- 14 张正面逼近: z=0.20~1.50m
- 7 张水平偏移: x=-0.30~0.30, z=0.60m
- 11 张偏航: yaw=-25°~25°, z=0.60m
- 11 张俯仰: pitch=-10°~10°, z=0.60m
- 约 60 张随机位姿

合计约 103 张。每张图有对应的 JSON 真值文件。

对于训练 CNN，这个量很小。可以在训练时做数据增强（随机旋转、亮度抖动、加噪声），也可以扩充数据集规模。

### 2.2 输入构造

每张样本产生三个东西：

| 名称 | 形状 | 内容 |
|---|---|---|
| `crop` | `(3, 224, 224)` | 标签裁剪图，RGB，归一化到 [0,1] |
| `pos` | `(2,)` | 标签中心归一化坐标，范围 [-1, 1] |
| `target` | `(6,)` | 真值位姿: [tx, ty, tz, yaw, pitch, roll] |

裁剪流程：

```
全图 1920×1080
  ↓ corners_2d 来自 JSON 真值（也可用 detectMarkers 检测结果）
  ↓ cv2.boundingRect → (x, y, w, h)
  ↓ 向外扩 20% margin
  ↓ 裁剪 → (≈margin*2+w, ≈margin*2+h, 3) → 等比例缩放 + pad 到 224×224
  ↓
crop (3, 224, 224)
```

位置编码：

```
cx = mean(corners_2d[:, 0])    # 标签中心 u
cy = mean(corners_2d[:, 1])    # 标签中心 v

# 以图像中心为原点，归一化到 [-1, 1]
pos_x = (cx - cx_center) / (width / 2)    # 正 = 右侧
pos_y = (cy - cy_center) / (height / 2)   # 正 = 下方
```

裁剪图提供标签的外观信息（尺寸、变形、旋转）→ 用于回归 tz, yaw, pitch, roll。

位置编码提供标签在画面中的绝对位置 → 用于回归 tx, ty。

### 2.3 数据划分

按类型划分：

```
训练集: face_approach + random（~74 张）
验证集: sweep_x + yaw + pitch 的组合中随机取 20%
测试集: 剩余的 yaw/pitch 数据（~15 张）
```

类别不平衡问题: face_approach 的 z 值在 0.2~1.5 之间均匀分布，但 random 集集中在 0.3~1.0。验证时按距离分 band 评估，与 experiment.evaluate 现有逻辑一致。

## 3. 网络结构

### 3.1 整体架构

```
crop (B,3,224,224)          pos (B,2)
         │                      │
    backbone                    │
         │                      │
    feat (B,D) ─── concat ──────┤
         │                      │
         │          (B, D+2)    │
         │              │       │
         │           head       │
         │              │       │
         └────── out (B,6) ─────┘
                   │
   [tx, ty, tz, yaw, pitch, roll]
```

backbone 负责从像素到特征。head 负责从特征到位姿。两部分完全解耦，可以分别替换。

### 3.2 Backbone 设计（自己搭版本）

```python
class TinyBackbone(nn.Module):
    """自己搭建的 backbone: (B,3,224,224) → (B,64)"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16),
            nn.ReLU(), nn.MaxPool2d(2),       # → (B,16,112,112)

            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2),       # → (B,32,56,56)

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2),       # → (B,64,28,28)

            nn.AdaptiveAvgPool2d(1),          # → (B,64,1,1)
            nn.Flatten(),                      # → (B,64)
        )
        self.output_dim = 64

    def forward(self, x):
        return self.conv(x)
```

每层的特征图变化：

```
输入:  (B, 3,  224, 224)     # 原始图像
Layer1: (B, 16, 112, 112)     # 16 个边缘检测器
Layer2: (B, 32, 56,  56 )     # 32 个纹理检测器
Layer3: (B, 64, 28,  28 )     # 64 个区域检测器
输出:  (B, 64)               # 64 维特征向量
```

卷积层的 channels: 3→16→32→64，逐渐增加（层越深，提取的信息越抽象）。

特征图尺寸: 224→112→56→28，每次池化缩小一半（空间信息逐渐压缩到通道中）。

### 3.3 Backbone 设计（ResNet-18 版本）

```python
backbone = models.resnet18(weights='DEFAULT')
# 默认 ResNet-18 的最后一层是 fc(512, 1000)，用于 ImageNet 分类
backbone.fc = nn.Identity()      # 去掉分类头，保留特征提取部分
backbone.output_dim = 512

# 适配 224×224 输入（默认 ResNet 第一层是 7x7 卷积+步长4，太大了）
backbone.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
backbone.maxpool = nn.Identity() # 去掉第一层池化
```

与 TinyBackbone 的对比：

| 对比项 | TinyBackbone | ResNet-18 |
|---|---|---|
| 参数量 | ~3.7 万 | ~1100 万 |
| 特征维度 | 64 | 512 |
| 层数 | 3 层卷积 | 18 层（残差连接） |
| 预训练 | 无 | ImageNet 1400 万张 |
| 推理速度 | ~500 FPS | ~200 FPS |

### 3.4 Head 设计

```python
class PoseHead(nn.Module):
    """位姿回归头: (B, D+2) → (B, 6)"""

    def __init__(self, feat_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(feat_dim + 2, 128),     # 融合位置编码
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 6),                 # 6 个自由度
        )

    def forward(self, feat, pos):
        x = torch.cat([feat, pos], dim=1)
        return self.fc(x)
```

注意第二个 Linear 后面没有 Softmax，也没有 Sigmoid——输出的是原始数值，单位与真值一致。

## 4. 训练设计

### 4.1 损失函数

6 个输出的量纲不同，不能直接加 MSE：

| 输出 | 范围 | 损失权重 | 单位 |
|---|---|---|---|
| tx | [-0.5, 0.5] | 1.0 | 米 |
| ty | [-0.3, 0.3] | 1.0 | 米 |
| tz | [0.2, 1.5] | 1.0 | 米 |
| yaw | [-60, 60] | 0.01 | 度 |
| pitch | [-40, 40] | 0.01 | 度 |
| roll | [-10, 10] | 0.01 | 度 |

```python
loss_t = F.mse_loss(out[:, :3], target[:, :3])          # 位置误差（米²）
loss_r = F.mse_loss(out[:, 3:], target[:, 3:]) * 0.01  # 角度误差（度²）
loss = loss_t + loss_r
```

角度权重设为 0.01 是因为角度数值大（~几十度），米数值小（~零点几米），不缩放的话网络会忽略位置只学角度。

### 4.2 训练参数

```python
batch_size = 16           # 数据量小，batch 不宜太大
learning_rate = 1e-4      # Adam 默认
epochs = 200              # 数据量小，需要更多 epoch
scheduler = ReduceLROnPlateau(patience=10, factor=0.5)
early_stop = 20           # 验证集 20 epoch 不下降就停

# 数据增强（在线）
transforms = Compose([
    RandomRotation(5),            # 小角度旋转（模拟手持抖动）
    ColorJitter(0.05, 0.05),      # 亮度饱和度微调
    RandomAffine(0, translate=0.02),  # 微小平移
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.224]),
])
```

Normalize 的均值和标准差来自 ImageNet 统计，对预训练模型是必须的（输入分布需要匹配预训练时的分布）。对 TinyBackbone 影响不大。

### 4.3 评估指标

每个自由度的 MAE 和 RMSE，以及与传统方法的直接对比：

| 自由度 | 传统方法 | CNN 预期 | 说明 |
|---|---|---|---|
| tz | PnP: ±0.01m | ? | 距离是最容易学的 |
| tx, ty | PnP: ±0.01m | ? | 依赖位置编码 |
| yaw, pitch | PnP: ±1° | ? | 依赖透视变形 |
| roll | PnP: ±0.5° | ? | 依赖图案旋转 |

## 5. 控制变量实验

### 5.1 实验矩阵

```
实验     backbone       预训练     head          预期结果
─────────────────────────────────────────────────────────
A1      TinyBackbone    无        Linear(66,6)   baseline，CNN 最简形式
A2      TinyBackbone    无        MLP(66→128→6)  看加一层 FC 是否有帮助
B       TinyBackbone    有(注)    MLP(66→128→6)  看预训练 backbone 的效果
C       ResNet-18       有        MLP(514→128→6)  看更深的网络效果
```

注：TinyBackbone 的"预训练"是指先用同样的数据自编码器预训练，或者用更大的合成数据集预训练。这是一个可能的中间方案。

### 5.2 实验 A1 的具体结构

为了方便你理解，实验 A1 跟你 MNIST 分类器的对比：

```
MNIST 分类:                    本任务 A1:
──────────────────────────────────────────────────
输入: (1, 28, 28)              输入: (3, 224, 224) + (2,)
backbone: 3 层卷积 → 64 维     backbone: 3 层卷积 → 64 维
head: Linear(64, 10)            head: Linear(66, 6)
输出: 10 个分类概率              输出: 6 个数值
loss: CrossEntropyLoss          loss: MSELoss
指标: 准确率                     指标: MAE/RMSE
```

结构几乎一样，区别只有：
- 输入从 1 通道变 3 通道
- 输出从 10 类变 6 个回归值
- 损失函数从交叉熵变 MSE
- 多了一个位置编码 (2,) 拼接到特征上

## 6. 与传统方法对比

### 6.1 集成方式

训练好的模型注册到 `vision/measure.py`，自动参与 `experiment.evaluate` 评估：

```python
_model_cache = None
def measure_cnn_pose(corners, K, tag_size, dist_coeffs=None):
    global _model_cache
    if _model_cache is None:
        _model_cache = load_model("checkpoints/best_a1.pth")

    crop = extract_crop(current_image, corners)
    pos = compute_position(corners, image_width=1920, image_height=1080)

    with torch.no_grad():
        out = _model_cache(crop, pos)  # (6,)

    return {"distance_m": float(torch.norm(out[0:3])),
            "tvec": out[0:3].tolist(),
            "rvec": euler_to_rvec(out[3], out[4], out[5])}

register("cnn_pose", measure_cnn_pose, gt="eucl")
```

### 6.2 评估输出

运行 `python -m experiment.evaluate` 后，`distance_cnn_pose` 跟 `distance_pnp`、`distance_pixel_ratio` 并列对比：

| Method | MAE(m) | RMSE(m) | Band1 | Band2 | Band3 |
|---|---|---|---|---|---|
| pixel_ratio | 0.023 | 0.031 | 0.008 | 0.025 | 0.087 |
| pnp | 0.008 | 0.012 | 0.004 | 0.009 | 0.031 |
| cnn_pose(A1) | ? | ? | ? | ? | ? |
| cnn_pose(C) | ? | ? | ? | ? | ? |

## 7. 文件清单

```
project root/
├── docs/
│   └── cnn-pose-estimation-design.md    ← 本文档
├── cnn/
│   ├── __init__.py
│   ├── dataset.py                       # TagCropDataset、数据加载
│   ├── backbone.py                      # TinyBackbone、ResNet 封装
│   ├── head.py                          # PoseHead
│   ├── train.py                         # 训练循环、验证、checkpoint
│   └── predict.py                       # 推理接口，供 vision/measure.py 调用
├── vision/measure.py                           # 新增 register("cnn_pose", ...)
└── configs/
    └── train_cnn.json                   # 训练超参数配置
```
