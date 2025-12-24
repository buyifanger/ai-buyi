#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练脚本：支持checkpoint保存和恢复

特性：
1. 自动保存训练checkpoint
2. 支持从checkpoint恢复训练
3. 保存最优模型
4. 训练历史记录
5. Early stopping
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple

from config import (
    TrainingConfig,
    DownsampleConfig,
    CHECKPOINT_DIR,
    MODEL_DIR,
    IQ_DIR
)
from signal_processing import SignalProcessor, FeatureExtractor


class CheckpointManager:
    """Checkpoint管理器：负责保存和加载训练状态"""
    
    def __init__(self, checkpoint_dir=CHECKPOINT_DIR, keep_last_n=None):
        """
        初始化Checkpoint管理器
        
        参数：
            checkpoint_dir: checkpoint保存目录
            keep_last_n: 保留最近N个checkpoint（None表示保留所有）
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n or TrainingConfig.KEEP_LAST_N_CHECKPOINTS
        
        print(f"Checkpoint管理器初始化:")
        print(f"  保存目录: {self.checkpoint_dir}")
        print(f"  保留最近 {self.keep_last_n} 个checkpoint")
    
    def save_checkpoint(self,
                       epoch: int,
                       model: nn.Module,
                       optimizer: optim.Optimizer,
                       loss: float,
                       metrics: Dict,
                       config: Dict,
                       is_best: bool = False):
        """
        保存checkpoint
        
        参数：
            epoch: 当前epoch
            model: 模型
            optimizer: 优化器
            loss: 当前损失
            metrics: 评估指标字典
            config: 训练配置
            is_best: 是否是最优模型
        """
        # 准备checkpoint数据
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'metrics': metrics,
            'config': config,
            'timestamp': datetime.now().isoformat()
        }
        
        # 常规checkpoint
        checkpoint_name = f"checkpoint_epoch_{epoch:03d}_loss_{loss:.4f}.pth"
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        torch.save(checkpoint, checkpoint_path)
        print(f"  保存checkpoint: {checkpoint_name}")
        
        # 如果是最优模型，额外保存一份
        if is_best:
            best_path = MODEL_DIR / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"  ✓ 保存最优模型: best_model.pth")
        
        # 保存最新的checkpoint引用
        latest_path = self.checkpoint_dir / "latest_checkpoint.txt"
        with open(latest_path, 'w') as f:
            f.write(checkpoint_name)
        
        # 清理旧的checkpoint
        self._cleanup_old_checkpoints()
        
        return checkpoint_path
    
    def load_checkpoint(self,
                       checkpoint_path: Optional[str] = None,
                       model: Optional[nn.Module] = None,
                       optimizer: Optional[optim.Optimizer] = None) -> Dict:
        """
        加载checkpoint
        
        参数：
            checkpoint_path: checkpoint路径（None表示加载最新的）
            model: 模型（如果提供，会自动加载权重）
            optimizer: 优化器（如果提供，会自动加载状态）
        
        返回：
            checkpoint字典
        """
        if checkpoint_path is None:
            # 加载最新的checkpoint
            checkpoint_path = self._get_latest_checkpoint()
            if checkpoint_path is None:
                print("未找到checkpoint")
                return None
        
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            print(f"Checkpoint不存在: {checkpoint_path}")
            return None
        
        print(f"加载checkpoint: {checkpoint_path.name}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 打印checkpoint信息
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Loss: {checkpoint['loss']:.4f}")
        print(f"  时间: {checkpoint.get('timestamp', 'N/A')}")
        
        # 加载模型权重
        if model is not None and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("  ✓ 模型权重已加载")
        
        # 加载优化器状态
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("  ✓ 优化器状态已加载")
        
        return checkpoint
    
    def _get_latest_checkpoint(self) -> Optional[Path]:
        """获取最新的checkpoint路径"""
        latest_file = self.checkpoint_dir / "latest_checkpoint.txt"
        if latest_file.exists():
            with open(latest_file, 'r') as f:
                checkpoint_name = f.read().strip()
            checkpoint_path = self.checkpoint_dir / checkpoint_name
            if checkpoint_path.exists():
                return checkpoint_path
        
        # 如果latest_checkpoint.txt不存在，查找最新的.pth文件
        checkpoints = sorted(self.checkpoint_dir.glob("checkpoint_epoch_*.pth"))
        if checkpoints:
            return checkpoints[-1]
        
        return None
    
    def _cleanup_old_checkpoints(self):
        """清理旧的checkpoint文件"""
        if self.keep_last_n is None or self.keep_last_n <= 0:
            return
        
        # 获取所有checkpoint文件（按创建时间排序）
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_epoch_*.pth"),
            key=lambda p: p.stat().st_mtime
        )
        
        # 保留最近N个，删除其余的
        if len(checkpoints) > self.keep_last_n:
            to_delete = checkpoints[:-self.keep_last_n]
            for cp in to_delete:
                cp.unlink()
                print(f"  清理旧checkpoint: {cp.name}")
    
    def list_checkpoints(self) -> List[Dict]:
        """列出所有可用的checkpoint"""
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_epoch_*.pth"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        
        result = []
        for cp in checkpoints:
            try:
                ckpt = torch.load(cp, map_location='cpu')
                result.append({
                    'path': str(cp),
                    'name': cp.name,
                    'epoch': ckpt.get('epoch', '?'),
                    'loss': ckpt.get('loss', '?'),
                    'timestamp': ckpt.get('timestamp', '?'),
                    'size_mb': cp.stat().st_size / 1024 / 1024
                })
            except Exception as e:
                print(f"无法读取checkpoint {cp.name}: {e}")
        
        return result


class TrainingHistory:
    """训练历史记录器"""
    
    def __init__(self, save_dir=MODEL_DIR):
        """
        初始化训练历史记录器
        
        参数：
            save_dir: 保存目录
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': [],
            'epoch_time': []
        }
        
        self.start_time = time.time()
    
    def add_epoch(self, epoch: int, train_loss: float, val_loss: float,
                  train_acc: float, val_acc: float, lr: float, epoch_time: float):
        """添加一个epoch的记录"""
        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_acc'].append(val_acc)
        self.history['learning_rate'].append(lr)
        self.history['epoch_time'].append(epoch_time)
    
    def save(self, filename="training_history.json"):
        """保存训练历史到JSON文件"""
        history_path = self.save_dir / filename
        
        # 添加总训练时间
        total_time = time.time() - self.start_time
        
        data = {
            'history': self.history,
            'total_epochs': len(self.history['train_loss']),
            'total_time_sec': total_time,
            'total_time_formatted': self._format_time(total_time),
            'best_val_loss': min(self.history['val_loss']) if self.history['val_loss'] else None,
            'best_val_acc': max(self.history['val_acc']) if self.history['val_acc'] else None,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(history_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n训练历史已保存: {history_path}")
        return history_path
    
    def plot(self, filename="training_curves.png"):
        """绘制训练曲线"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # Loss曲线
            axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
            axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].set_title('Loss Curves')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            
            # Accuracy曲线
            axes[0, 1].plot(self.history['train_acc'], label='Train Acc')
            axes[0, 1].plot(self.history['val_acc'], label='Val Acc')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].set_title('Accuracy Curves')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            
            # Learning Rate
            axes[1, 0].plot(self.history['learning_rate'])
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].grid(True)
            
            # Epoch Time
            axes[1, 1].plot(self.history['epoch_time'])
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Time (seconds)')
            axes[1, 1].set_title('Time per Epoch')
            axes[1, 1].grid(True)
            
            plt.tight_layout()
            plot_path = self.save_dir / filename
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"训练曲线已保存: {plot_path}")
            plt.close()
            
        except ImportError:
            print("matplotlib未安装，跳过绘图")
    
    @staticmethod
    def _format_time(seconds: float) -> str:
        """格式化时间"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class SignalDataset(Dataset):
    """信号数据集"""
    
    def __init__(self, data_dir, processor: SignalProcessor, feature_extractor: FeatureExtractor):
        """
        初始化数据集
        
        参数：
            data_dir: 数据目录
            processor: 信号处理器
            feature_extractor: 特征提取器
        """
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.feature_extractor = feature_extractor
        
        # 查找所有manifest文件
        self.manifest_files = sorted(self.data_dir.glob("*_manifest.json"))
        print(f"找到 {len(self.manifest_files)} 个数据文件")
        
        # 加载所有数据
        self.samples = []
        self.labels = []
        self._load_all_data()
    
    def _load_all_data(self):
        """加载所有数据"""
        for manifest_path in self.manifest_files:
            try:
                with open(manifest_path, 'r', encoding='utf-8') as f:
                    manifest = json.load(f)
                
                # 读取IQ数据
                iq_file = self.data_dir / manifest['files']['iq_cf32']
                if not iq_file.exists():
                    print(f"  跳过（IQ文件不存在）: {iq_file.name}")
                    continue
                
                # 读取标签
                target_file = self.data_dir / manifest['files']['target_json']
                with open(target_file, 'r', encoding='utf-8') as f:
                    target_data = json.load(f)
                    symbols = target_data['symbols']
                
                # 加载信号
                signal_data = np.fromfile(str(iq_file), dtype=np.complex64)
                
                # 降采样
                downsampled = self.processor.downsample_signal(signal_data)
                
                # 提取特征
                features = self.feature_extractor.extract_raw_iq(
                    downsampled,
                    segment_length=TrainingConfig.SEQUENCE_LENGTH
                )
                
                # 将标签转换为类别索引
                label_to_idx = {label: idx for idx, label in enumerate(TrainingConfig.SYMBOL_CLASSES)}
                labels_idx = [label_to_idx[sym] for sym in symbols if sym in label_to_idx]
                
                # 确保样本数和标签数匹配
                min_len = min(len(features), len(labels_idx))
                self.samples.extend(features[:min_len])
                self.labels.extend(labels_idx[:min_len])
                
                print(f"  加载: {manifest_path.name} -> {min_len} 样本")
                
            except Exception as e:
                print(f"  加载失败 {manifest_path.name}: {e}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.samples[idx]), torch.LongTensor([self.labels[idx]])


class SimpleTransformer(nn.Module):
    """简单的Transformer模型（示例）"""
    
    def __init__(self, input_dim=2, d_model=128, nhead=4, num_layers=2, num_classes=5):
        super().__init__()
        
        self.embedding = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)
    
    def forward(self, x):
        # x: (batch, seq_len, 2)
        x = self.embedding(x)  # (batch, seq_len, d_model)
        x = self.transformer(x)  # (batch, seq_len, d_model)
        x = x.mean(dim=1)  # Global average pooling (batch, d_model)
        x = self.classifier(x)  # (batch, num_classes)
        return x


class Trainer:
    """训练器"""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config: TrainingConfig = TrainingConfig,
                 device: str = 'cpu'):
        """
        初始化训练器
        
        参数：
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 训练配置
            device: 设备（cpu或cuda）
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # 优化器和损失函数
        self.optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        self.criterion = nn.CrossEntropyLoss()
        
        # Checkpoint管理器和训练历史
        self.checkpoint_manager = CheckpointManager()
        self.history = TrainingHistory()
        
        # 早停机制
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # 起始epoch（用于恢复训练）
        self.start_epoch = 0
    
    def resume_from_checkpoint(self, checkpoint_path: Optional[str] = None):
        """
        从checkpoint恢复训练
        
        参数：
            checkpoint_path: checkpoint路径（None表示加载最新的）
        """
        checkpoint = self.checkpoint_manager.load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer
        )
        
        if checkpoint is not None:
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_val_loss = checkpoint.get('metrics', {}).get('best_val_loss', float('inf'))
            print(f"\n✓ 从Epoch {checkpoint['epoch']} 恢复训练")
            print(f"  当前最优验证损失: {self.best_val_loss:.4f}")
            return True
        else:
            print("\n从头开始训练")
            return False
    
    def train_epoch(self) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device).squeeze()
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        return avg_loss, accuracy
    
    def validate(self) -> Tuple[float, float]:
        """验证"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device).squeeze()
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        return avg_loss, accuracy
    
    def train(self, num_epochs: Optional[int] = None, resume: bool = False):
        """
        训练模型
        
        参数：
            num_epochs: 训练epoch数（None表示使用配置中的值）
            resume: 是否从checkpoint恢复
        """
        if num_epochs is None:
            num_epochs = self.config.NUM_EPOCHS
        
        # 恢复训练
        if resume:
            self.resume_from_checkpoint()
        
        print(f"\n{'='*80}")
        print(f"开始训练: Epoch {self.start_epoch + 1} -> {num_epochs}")
        print(f"{'='*80}")
        
        for epoch in range(self.start_epoch, num_epochs):
            epoch_start_time = time.time()
            
            # 训练和验证
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()
            
            epoch_time = time.time() - epoch_start_time
            
            # 记录历史
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history.add_epoch(epoch + 1, train_loss, val_loss, train_acc, val_acc, current_lr, epoch_time)
            
            # 打印进度
            print(f"\nEpoch {epoch + 1}/{num_epochs} [{epoch_time:.1f}s]")
            print(f"  Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}  Val Acc:   {val_acc:.4f}")
            
            # 判断是否是最优模型
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                print(f"  ✓ 新的最优模型！")
            else:
                self.patience_counter += 1
            
            # 保存checkpoint
            if (epoch + 1) % self.config.SAVE_CHECKPOINT_EVERY == 0:
                metrics = {
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_acc': train_acc,
                    'val_acc': val_acc,
                    'best_val_loss': self.best_val_loss
                }
                
                config_dict = {
                    'model_type': self.config.MODEL_TYPE,
                    'batch_size': self.config.BATCH_SIZE,
                    'learning_rate': self.config.LEARNING_RATE,
                    'num_classes': self.config.NUM_CLASSES
                }
                
                self.checkpoint_manager.save_checkpoint(
                    epoch=epoch + 1,
                    model=self.model,
                    optimizer=self.optimizer,
                    loss=val_loss,
                    metrics=metrics,
                    config=config_dict,
                    is_best=is_best
                )
            
            # Early stopping检查
            if self.patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                print(f"\n早停触发！验证损失已 {self.patience_counter} 个epoch未改善")
                break
        
        print(f"\n{'='*80}")
        print("训练完成！")
        print(f"{'='*80}")
        
        # 保存训练历史
        self.history.save()
        self.history.plot()
        
        print(f"\n最优验证损失: {self.best_val_loss:.4f}")
        print(f"最优模型已保存到: {MODEL_DIR / 'best_model.pth'}")


def main():
    """主函数：演示如何使用训练脚本"""
    import argparse
    
    parser = argparse.ArgumentParser(description='训练脚本')
    parser.add_argument('--data_dir', type=str, default=str(IQ_DIR),
                       help='数据目录')
    parser.add_argument('--epochs', type=int, default=TrainingConfig.NUM_EPOCHS,
                       help='训练epoch数')
    parser.add_argument('--resume', action='store_true',
                       help='从checkpoint恢复训练')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='指定checkpoint路径')
    parser.add_argument('--downsample', type=str, default='balanced',
                       choices=['high_quality', 'balanced', 'fast', 'ultra_fast'],
                       help='降采样配置')
    parser.add_argument('--list_checkpoints', action='store_true',
                       help='列出所有checkpoint')
    
    args = parser.parse_args()
    
    # 列出checkpoints
    if args.list_checkpoints:
        manager = CheckpointManager()
        checkpoints = manager.list_checkpoints()
        print(f"\n找到 {len(checkpoints)} 个checkpoint:")
        print("=" * 100)
        for i, cp in enumerate(checkpoints, 1):
            print(f"{i}. {cp['name']}")
            print(f"   Epoch: {cp['epoch']}  Loss: {cp['loss']:.4f}  Size: {cp['size_mb']:.1f}MB")
            print(f"   Time: {cp['timestamp']}")
        print("=" * 100)
        return
    
    # 检查是否有数据
    data_dir = Path(args.data_dir)
    if not data_dir.exists() or not list(data_dir.glob("*_manifest.json")):
        print(f"错误: 数据目录不存在或没有数据文件: {data_dir}")
        print("\n提示: 请先运行采集脚本生成训练数据")
        return
    
    # 初始化信号处理器和特征提取器
    print("初始化信号处理器...")
    processor = SignalProcessor(config_name=args.downsample)
    feature_extractor = FeatureExtractor(processor)
    
    # 加载数据集
    print("\n加载数据集...")
    dataset = SignalDataset(data_dir, processor, feature_extractor)
    
    if len(dataset) == 0:
        print("错误: 没有可用的训练数据")
        return
    
    # 划分训练集和验证集
    train_size = int(len(dataset) * TrainingConfig.TRAIN_VAL_SPLIT)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    
    print(f"训练集: {train_size} 样本")
    print(f"验证集: {val_size} 样本")
    
    # 创建模型
    print("\n创建模型...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    model = SimpleTransformer(
        input_dim=2,
        d_model=128,
        nhead=4,
        num_layers=2,
        num_classes=TrainingConfig.NUM_CLASSES
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=TrainingConfig,
        device=device
    )
    
    # 开始训练
    trainer.train(num_epochs=args.epochs, resume=args.resume)


if __name__ == "__main__":
    main()
