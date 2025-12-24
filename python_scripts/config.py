#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件：降采样参数和训练配置

降采样参数确定原则：
1. 目标采样率应该至少是最高频率成分的2倍（奈奎斯特定理）
2. 对于打印机信号分析，典型频率范围在几kHz到几十kHz
3. 建议的降采样策略：
   - 原始采样率 32MHz → 可以考虑降采样到 1-4MHz
   - 降采样因子 = 原始采样率 / 目标采样率
   - 常用降采样因子：8, 16, 32, 64
"""

import os
from pathlib import Path

# ========================= 路径配置 =========================
BASE_DIR = Path(r"D:\project\Python\recover_tp_py")
IQ_DIR = BASE_DIR / "IQ"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
MODEL_DIR = BASE_DIR / "models"

# 确保目录存在
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ========================= 降采样配置 =========================
class DownsampleConfig:
    """
    降采样配置类
    
    如何确定降采样参数：
    1. 首先分析信号的频谱特性（使用FFT）
    2. 确定有效信号的最高频率成分
    3. 根据奈奎斯特定理，目标采样率 >= 2 * 最高频率
    4. 考虑计算资源，选择合适的降采样因子
    """
    
    # 原始采样率（Hz）
    ORIGINAL_SAMPLE_RATE = 32e6  # 32 MHz
    
    # 降采样配置（多个级别供选择）
    DOWNSAMPLE_CONFIGS = {
        # 配置名称: (降采样因子, 目标采样率, 适用场景)
        "high_quality": {
            "factor": 8,
            "target_rate": 4e6,  # 4 MHz
            "description": "高质量模式，保留更多细节，适合初步探索和高频信号分析",
            "bandwidth": 2e6,  # 有效带宽 2 MHz
        },
        "balanced": {
            "factor": 16,
            "target_rate": 2e6,  # 2 MHz
            "description": "平衡模式，性能和质量折中，适合大多数打印机信号分析",
            "bandwidth": 1e6,  # 有效带宽 1 MHz
        },
        "fast": {
            "factor": 32,
            "target_rate": 1e6,  # 1 MHz
            "description": "快速模式，处理速度快，适合低频信号和快速迭代",
            "bandwidth": 500e3,  # 有效带宽 500 kHz
        },
        "ultra_fast": {
            "factor": 64,
            "target_rate": 500e3,  # 500 kHz
            "description": "超快模式，最快处理速度，适合已知低频信号",
            "bandwidth": 250e3,  # 有效带宽 250 kHz
        },
    }
    
    # 默认使用的配置
    DEFAULT_CONFIG = "balanced"
    
    # 抗混叠滤波器配置
    FILTER_CONFIG = {
        "filter_type": "fir",  # fir 或 iir
        "numtaps": 101,  # FIR滤波器阶数（越大越好，但计算量也越大）
        "cutoff_ratio": 0.8,  # 截止频率 = 0.8 * (目标采样率/2)
    }
    
    @classmethod
    def get_config(cls, config_name=None):
        """获取指定的降采样配置"""
        if config_name is None:
            config_name = cls.DEFAULT_CONFIG
        return cls.DOWNSAMPLE_CONFIGS.get(config_name, cls.DOWNSAMPLE_CONFIGS[cls.DEFAULT_CONFIG])
    
    @classmethod
    def print_all_configs(cls):
        """打印所有可用的降采样配置"""
        print("=" * 80)
        print("可用的降采样配置：")
        print("=" * 80)
        for name, config in cls.DOWNSAMPLE_CONFIGS.items():
            print(f"\n配置名称: {name}")
            print(f"  降采样因子: {config['factor']}")
            print(f"  目标采样率: {config['target_rate']/1e6:.1f} MHz")
            print(f"  有效带宽: {config['bandwidth']/1e3:.0f} kHz")
            print(f"  说明: {config['description']}")
        print("\n" + "=" * 80)
        print(f"当前默认配置: {cls.DEFAULT_CONFIG}")
        print("=" * 80)

# ========================= 训练配置 =========================
class TrainingConfig:
    """训练配置类"""
    
    # 模型架构
    MODEL_TYPE = "transformer"  # 或 "lstm", "cnn"
    
    # 训练超参数
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 100
    EARLY_STOPPING_PATIENCE = 10
    
    # Checkpoint配置
    SAVE_CHECKPOINT_EVERY = 5  # 每5个epoch保存一次
    KEEP_LAST_N_CHECKPOINTS = 3  # 只保留最近3个checkpoint
    SAVE_BEST_ONLY = True  # 只保存最优模型
    
    # 数据处理
    TRAIN_VAL_SPLIT = 0.8  # 80%训练，20%验证
    SEQUENCE_LENGTH = 1000  # 输入序列长度
    
    # 特征提取
    FEATURE_TYPE = "raw"  # 或 "spectrogram", "mfcc"
    
    # 目标标签类别（5类特殊符号）
    SYMBOL_CLASSES = ["WK", "BJ", "SS", "BLM", "TS"]
    NUM_CLASSES = len(SYMBOL_CLASSES)
    
    # 模型保存路径模板
    CHECKPOINT_NAME_TEMPLATE = "checkpoint_epoch_{epoch:03d}_loss_{loss:.4f}.pth"
    BEST_MODEL_NAME = "best_model.pth"
    
    @classmethod
    def get_checkpoint_path(cls, epoch, loss):
        """生成checkpoint文件路径"""
        filename = cls.CHECKPOINT_NAME_TEMPLATE.format(epoch=epoch, loss=loss)
        return CHECKPOINT_DIR / filename
    
    @classmethod
    def get_best_model_path(cls):
        """获取最优模型路径"""
        return MODEL_DIR / cls.BEST_MODEL_NAME

# ========================= 音频配置 =========================
class AudioConfig:
    """音频处理配置"""
    SAMPLE_RATE = 48000
    CHANNELS = 1
    DEVICE = None  # None表示使用默认设备

# ========================= SDR配置 =========================
class SDRConfig:
    """SDR采集配置"""
    DEV_ARGS = "driver=SDDC"
    CENTER_HZ = 16e6
    SAMPLE_RATE = 32e6
    GAIN_DB = None
    ANT_AUTO_BY_FC = True
    ANT_MANUAL = "HF"
    APPLY_MIX_NEG1 = True
    FLUSH_MS = 1000

# ========================= 打印配置 =========================
class PrinterConfig:
    """打印机配置"""
    PRINTER_NAME = "POS-58"
    PAPER_WIDTH_PX = 384
    FONT_SIZE = 28
    DPI_FEED = 203
    PRINT_SPEED_MM_S = 120
    
    # 字体路径
    SYMBOL_TTF = r"D:/project/Python/PythonPrj/symbols/PosSymbols.ttf"
    TEXT_TTF = r"C:\Windows\Fonts\simhei.ttf"
    
    # 采集时间策略
    HEAD_SEC = 1.0
    TAIL_SEC = 1.0

# ========================= 辅助函数 =========================
def analyze_signal_bandwidth(signal_path, sample_rate=32e6, plot=True):
    """
    分析信号的频谱特性，帮助确定合理的降采样参数
    
    参数：
        signal_path: 信号文件路径（.cf32格式）
        sample_rate: 采样率
        plot: 是否绘制频谱图
    
    返回：
        建议的降采样配置
    """
    import numpy as np
    
    # 读取信号（只读取前1000000个采样点用于分析）
    samples_to_read = 1000000
    signal = np.fromfile(signal_path, dtype=np.complex64, count=samples_to_read)
    
    # 计算功率谱
    fft_size = 8192
    freq = np.fft.fftshift(np.fft.fftfreq(fft_size, 1/sample_rate))
    psd = np.zeros(fft_size)
    
    num_segments = len(signal) // fft_size
    for i in range(num_segments):
        segment = signal[i*fft_size:(i+1)*fft_size]
        fft = np.fft.fftshift(np.fft.fft(segment))
        psd += np.abs(fft)**2
    
    psd /= num_segments
    psd_db = 10 * np.log10(psd + 1e-10)
    
    # 找到有效信号带宽（功率超过平均值+10dB的频率范围）
    threshold = np.mean(psd_db) + 10
    valid_indices = np.where(psd_db > threshold)[0]
    
    if len(valid_indices) > 0:
        valid_freqs = freq[valid_indices]
        bandwidth = valid_freqs.max() - valid_freqs.min()
        max_freq = np.abs(valid_freqs).max()
    else:
        bandwidth = 0
        max_freq = 0
    
    # 根据最高频率建议降采样配置
    min_sample_rate = max_freq * 2.5  # 留一些余量
    suggested_factor = int(sample_rate / min_sample_rate)
    
    # 向上取整到2的幂次
    suggested_factor = 2 ** int(np.ceil(np.log2(suggested_factor)))
    
    print(f"\n信号分析结果：")
    print(f"  有效带宽: {bandwidth/1e6:.2f} MHz")
    print(f"  最高频率: {max_freq/1e6:.2f} MHz")
    print(f"  建议最小采样率: {min_sample_rate/1e6:.2f} MHz")
    print(f"  建议降采样因子: {suggested_factor}")
    
    # 匹配到预定义的配置
    for name, config in DownsampleConfig.DOWNSAMPLE_CONFIGS.items():
        if config['factor'] == suggested_factor:
            print(f"  建议使用配置: {name}")
            return name
    
    print(f"  建议使用自定义因子: {suggested_factor}")
    
    if plot:
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 6))
            plt.plot(freq/1e6, psd_db)
            plt.axhline(y=threshold, color='r', linestyle='--', label='Threshold')
            plt.xlabel('Frequency (MHz)')
            plt.ylabel('Power (dB)')
            plt.title('Signal Spectrum Analysis')
            plt.grid(True)
            plt.legend()
            plt.savefig(BASE_DIR / 'spectrum_analysis.png', dpi=150, bbox_inches='tight')
            print(f"\n频谱图已保存到: {BASE_DIR / 'spectrum_analysis.png'}")
        except ImportError:
            print("\n注意: 未安装matplotlib，跳过绘图")
    
    return suggested_factor

if __name__ == "__main__":
    # 打印所有配置信息
    print("\n当前项目配置：")
    print("=" * 80)
    print(f"基础目录: {BASE_DIR}")
    print(f"IQ数据目录: {IQ_DIR}")
    print(f"Checkpoint目录: {CHECKPOINT_DIR}")
    print(f"模型目录: {MODEL_DIR}")
    
    print("\n")
    DownsampleConfig.print_all_configs()
    
    print("\n训练配置：")
    print("=" * 80)
    print(f"模型类型: {TrainingConfig.MODEL_TYPE}")
    print(f"Batch Size: {TrainingConfig.BATCH_SIZE}")
    print(f"Learning Rate: {TrainingConfig.LEARNING_RATE}")
    print(f"Epochs: {TrainingConfig.NUM_EPOCHS}")
    print(f"每 {TrainingConfig.SAVE_CHECKPOINT_EVERY} 个epoch保存checkpoint")
    print(f"保留最近 {TrainingConfig.KEEP_LAST_N_CHECKPOINTS} 个checkpoint")
    print("=" * 80)
