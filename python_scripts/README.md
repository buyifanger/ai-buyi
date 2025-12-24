# 打印机信号恢复训练系统

完整的信号采集、处理和训练系统，支持降采样参数配置和训练checkpoint管理。

## 目录结构

```
python_scripts/
├── config.py                 # 配置文件（降采样、训练参数等）
├── signal_processing.py      # 信号处理模块（降采样、特征提取）
├── train.py                  # 训练脚本（支持checkpoint）
└── README.md                 # 本文档
```

## 核心功能

### 1. 降采样参数配置

**问题**：如何确定合理的降采样参数？

**解决方案**：

#### 方法一：使用预定义配置（推荐）

系统提供4种预定义配置，适用于不同场景：

| 配置名称 | 降采样因子 | 目标采样率 | 有效带宽 | 适用场景 |
|---------|-----------|-----------|---------|---------|
| `high_quality` | 8 | 4 MHz | 2 MHz | 高质量模式，初步探索 |
| `balanced` | 16 | 2 MHz | 1 MHz | **默认配置**，平衡性能和质量 |
| `fast` | 32 | 1 MHz | 500 kHz | 快速模式，低频信号 |
| `ultra_fast` | 64 | 500 kHz | 250 kHz | 超快模式，已知低频信号 |

**查看所有配置**：
```bash
python config.py
```

#### 方法二：自动分析信号（精确）

如果不确定使用哪个配置，可以先分析信号的频谱特性：

```python
from config import analyze_signal_bandwidth

# 分析信号文件，自动推荐配置
suggested_config = analyze_signal_bandwidth(
    'D:/project/Python/recover_tp_py/IQ/rx888_fix_32Msps_20231224_120000_rx888.cf32',
    sample_rate=32e6,
    plot=True  # 生成频谱图
)
```

这会：
1. 分析信号的功率谱
2. 确定有效信号带宽和最高频率
3. 根据奈奎斯特定理计算最小采样率
4. 推荐合适的降采样配置
5. 生成频谱图保存到 `spectrum_analysis.png`

#### 方法三：理论计算

根据打印机信号特性手动计算：

1. **确定最高频率成分** (f_max)
   - 热敏打印机典型频率范围：几kHz到几十kHz
   - 电磁辐射主要集中在低频段

2. **应用奈奎斯特定理**
   ```
   目标采样率 ≥ 2 × f_max × 安全系数
   安全系数通常取 1.5-2.5
   ```

3. **计算降采样因子**
   ```
   降采样因子 = 原始采样率(32MHz) / 目标采样率
   ```

4. **选择2的幂次**
   - 为了计算效率，选择最接近的2的幂次（8, 16, 32, 64等）

### 2. 信号处理（降采样）

#### 批量处理IQ文件

```bash
# 使用balanced配置处理所有IQ文件
python signal_processing.py D:/project/Python/recover_tp_py/IQ balanced

# 使用high_quality配置
python signal_processing.py D:/project/Python/recover_tp_py/IQ high_quality
```

#### 在代码中使用

```python
from signal_processing import SignalProcessor

# 创建信号处理器
processor = SignalProcessor('balanced')

# 处理单个文件
processor.process_iq_file(
    'path/to/rx888_fix_32Msps_20231224_120000_rx888.cf32',
    save_metadata=True
)
```

**输出**：
- `*_ds16.cf32`：降采样后的IQ数据
- `*_ds16.json`：降采样元数据（包含采样率、样本数等）

### 3. 训练与Checkpoint管理

**核心特性**：
- ✅ 自动保存训练checkpoint
- ✅ 支持从任意checkpoint恢复训练
- ✅ 自动保存最优模型
- ✅ 训练历史记录和可视化
- ✅ Early stopping防止过拟合
- ✅ 自动清理旧checkpoint

#### 从头开始训练

```bash
python train.py --data_dir D:/project/Python/recover_tp_py/IQ --epochs 100
```

#### 从上次中断处恢复训练

```bash
# 自动加载最新的checkpoint
python train.py --resume

# 指定checkpoint
python train.py --resume --checkpoint path/to/checkpoint_epoch_050.pth
```

#### 查看所有checkpoint

```bash
python train.py --list_checkpoints
```

输出示例：
```
找到 3 个checkpoint:
====================================================================================================
1. checkpoint_epoch_050_loss_0.1234.pth
   Epoch: 50  Loss: 0.1234  Size: 5.2MB
   Time: 2023-12-24T15:30:45.123456

2. checkpoint_epoch_045_loss_0.1345.pth
   Epoch: 45  Loss: 0.1345  Size: 5.2MB
   Time: 2023-12-24T15:25:30.654321
...
```

#### 配置Checkpoint保存策略

在 `config.py` 中修改：

```python
class TrainingConfig:
    SAVE_CHECKPOINT_EVERY = 5      # 每5个epoch保存一次
    KEEP_LAST_N_CHECKPOINTS = 3    # 只保留最近3个checkpoint
    SAVE_BEST_ONLY = True          # 单独保存最优模型
    EARLY_STOPPING_PATIENCE = 10   # 10个epoch无改善则停止
```

#### 在代码中使用Checkpoint

```python
from train import CheckpointManager, Trainer
from config import TrainingConfig

# 创建checkpoint管理器
checkpoint_manager = CheckpointManager()

# 创建训练器
trainer = Trainer(model, train_loader, val_loader)

# 从checkpoint恢复
if trainer.resume_from_checkpoint():
    print("成功恢复训练")
else:
    print("从头开始训练")

# 继续训练
trainer.train(num_epochs=100, resume=True)
```

### 4. 完整工作流程

#### 步骤1：采集数据

```python
# 运行采集脚本（你现有的capture_print_sync.py）
python capture_print_sync.py
```

输出：
- `*_rx888.cf32`：原始IQ数据（32 MHz）
- `*_mic.wav`：音频数据
- `*_target.json`：训练标签
- `*_manifest.json`：元数据

#### 步骤2：分析信号（可选，首次运行推荐）

```python
from config import analyze_signal_bandwidth

# 分析一个采集文件，确定最佳降采样配置
analyze_signal_bandwidth(
    'D:/project/Python/recover_tp_py/IQ/rx888_fix_32Msps_20231224_120000_rx888.cf32',
    plot=True
)
```

输出：
```
信号分析结果：
  有效带宽: 1.2 MHz
  最高频率: 0.8 MHz
  建议最小采样率: 2.0 MHz
  建议降采样因子: 16
  建议使用配置: balanced
```

#### 步骤3：批量降采样

```bash
# 使用建议的配置处理所有数据
python signal_processing.py D:/project/Python/recover_tp_py/IQ balanced
```

#### 步骤4：训练模型

```bash
# 首次训练
python train.py --epochs 100 --downsample balanced

# 如果训练被中断，恢复训练
python train.py --resume --epochs 100
```

#### 步骤5：查看训练结果

训练完成后，会生成：
- `checkpoints/`：所有训练checkpoint
  - `checkpoint_epoch_XXX.pth`：定期保存的checkpoint
  - `latest_checkpoint.txt`：最新checkpoint的引用
- `models/`：最优模型
  - `best_model.pth`：验证损失最低的模型
- `training_history.json`：完整训练历史
- `training_curves.png`：训练曲线图

## 配置文件说明

### 修改降采样配置

编辑 `config.py`：

```python
class DownsampleConfig:
    # 使用不同的默认配置
    DEFAULT_CONFIG = "fast"  # 改为fast模式
    
    # 或添加自定义配置
    DOWNSAMPLE_CONFIGS = {
        "custom": {
            "factor": 20,
            "target_rate": 1.6e6,
            "description": "我的自定义配置",
            "bandwidth": 800e3,
        },
        # ... 其他配置
    }
```

### 修改训练配置

编辑 `config.py`：

```python
class TrainingConfig:
    # 模型和训练参数
    MODEL_TYPE = "transformer"
    BATCH_SIZE = 64              # 增大batch size
    LEARNING_RATE = 5e-4         # 调整学习率
    NUM_EPOCHS = 200             # 更多epoch
    
    # Checkpoint策略
    SAVE_CHECKPOINT_EVERY = 10   # 每10个epoch保存
    KEEP_LAST_N_CHECKPOINTS = 5  # 保留5个checkpoint
    EARLY_STOPPING_PATIENCE = 20 # 更长的耐心
    
    # 数据处理
    SEQUENCE_LENGTH = 2000       # 更长的序列
```

## 常见问题

### Q1：如何选择降采样配置？

**A**：按以下顺序：
1. 如果是首次使用，建议使用 `balanced` 配置（默认）
2. 如果有足够时间和存储空间，使用 `high_quality` 获得最佳质量
3. 如果需要快速迭代，使用 `fast` 或 `ultra_fast`
4. 如果不确定，运行 `analyze_signal_bandwidth()` 自动分析

### Q2：降采样会丢失信息吗？

**A**：只要遵循以下原则，不会丢失有效信息：
- 目标采样率 ≥ 2 × 最高频率（奈奎斯特定理）
- 使用抗混叠滤波器（系统自动处理）
- 系统已内置合理的抗混叠滤波器设计

### Q3：训练中断了怎么办？

**A**：非常简单：
```bash
# 直接恢复，自动加载最新checkpoint
python train.py --resume

# 查看有哪些checkpoint可用
python train.py --list_checkpoints
```

### Q4：想回到之前某个epoch重新训练？

**A**：指定checkpoint文件：
```bash
python train.py --resume --checkpoint checkpoints/checkpoint_epoch_030.pth
```

### Q5：checkpoint占用空间太大？

**A**：调整保留数量：
```python
# 在config.py中
class TrainingConfig:
    KEEP_LAST_N_CHECKPOINTS = 2  # 只保留最近2个
```

### Q6：如何查看训练历史？

**A**：训练完成后查看：
- `models/training_history.json`：完整数据（JSON格式）
- `models/training_curves.png`：可视化图表

或在代码中：
```python
import json

with open('models/training_history.json', 'r') as f:
    history = json.load(f)

print(f"最优验证损失: {history['best_val_loss']}")
print(f"最优验证准确率: {history['best_val_acc']}")
print(f"总训练时间: {history['total_time_formatted']}")
```

## 高级用法

### 自定义模型

在 `train.py` 中修改模型架构：

```python
class MyCustomModel(nn.Module):
    def __init__(self, input_dim=2, num_classes=5):
        super().__init__()
        # 你的模型架构
        self.conv1 = nn.Conv1d(...)
        self.lstm = nn.LSTM(...)
        # ...
    
    def forward(self, x):
        # 前向传播
        return output

# 在main()中使用
model = MyCustomModel(input_dim=2, num_classes=5)
```

### 自定义特征提取

在 `signal_processing.py` 中的 `FeatureExtractor` 类添加方法：

```python
class FeatureExtractor:
    def extract_my_features(self, signal_data):
        # 自定义特征提取逻辑
        features = ...
        return features
```

### 学习率调度

在 `train.py` 的 `Trainer` 类中添加：

```python
from torch.optim.lr_scheduler import ReduceLROnPlateau

class Trainer:
    def __init__(self, ...):
        # ...
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
    
    def train(self, ...):
        # 在每个epoch后
        self.scheduler.step(val_loss)
```

## 性能优化建议

1. **GPU加速**：如果有NVIDIA GPU，安装CUDA版PyTorch
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **数据加载优化**：增加DataLoader的workers
   ```python
   train_loader = DataLoader(..., num_workers=4)
   ```

3. **混合精度训练**（需要GPU）：
   ```python
   from torch.cuda.amp import autocast, GradScaler
   
   scaler = GradScaler()
   with autocast():
       output = model(data)
       loss = criterion(output, target)
   ```

## 依赖安装

```bash
pip install numpy scipy torch sounddevice soundfile matplotlib
```

## 文件结构示例

```
D:/project/Python/recover_tp_py/
├── IQ/                                    # 数据目录
│   ├── rx888_fix_32Msps_20231224_120000_rx888.cf32
│   ├── rx888_fix_32Msps_20231224_120000_rx888_ds16.cf32  # 降采样后
│   ├── rx888_fix_32Msps_20231224_120000_rx888_ds16.json
│   ├── rx888_fix_32Msps_20231224_120000_target.json
│   └── ...
├── checkpoints/                           # Checkpoint目录
│   ├── checkpoint_epoch_005_loss_0.2345.pth
│   ├── checkpoint_epoch_010_loss_0.1789.pth
│   ├── checkpoint_epoch_015_loss_0.1234.pth
│   └── latest_checkpoint.txt
├── models/                                # 模型目录
│   ├── best_model.pth                     # 最优模型
│   ├── training_history.json              # 训练历史
│   └── training_curves.png                # 训练曲线
└── spectrum_analysis.png                  # 信号分析图
```

## 总结

这套系统解决了您提出的两个核心问题：

### 1. 降采样参数确定
- ✅ 提供4种预定义配置，覆盖大多数场景
- ✅ 自动信号分析功能，推荐最佳配置
- ✅ 理论指导，可自定义配置
- ✅ 内置抗混叠滤波器，保证信号质量

### 2. 训练checkpoint管理
- ✅ 自动保存checkpoint，不怕训练中断
- ✅ 一键恢复训练，无需手动管理
- ✅ 保存最优模型，自动追踪最佳性能
- ✅ 训练历史完整记录，可回溯任何epoch
- ✅ 智能清理，节省存储空间

**开始使用**：
```bash
# 1. 查看配置
python config.py

# 2. 分析信号（首次使用）
python -c "from config import analyze_signal_bandwidth; analyze_signal_bandwidth('your_file.cf32')"

# 3. 处理数据
python signal_processing.py D:/project/Python/recover_tp_py/IQ balanced

# 4. 训练模型
python train.py --epochs 100

# 5. 如果中断，恢复训练
python train.py --resume
```
