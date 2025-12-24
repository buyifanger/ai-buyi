#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信号处理模块：降采样和特征提取

包含合理的降采样实现，使用抗混叠滤波器避免频谱混叠
"""

import numpy as np
from scipy import signal
from pathlib import Path
import json

from config import DownsampleConfig, SDRConfig


class SignalProcessor:
    """信号处理器：负责降采样和特征提取"""
    
    def __init__(self, config_name=None):
        """
        初始化信号处理器
        
        参数：
            config_name: 降采样配置名称（high_quality, balanced, fast, ultra_fast）
                        如果为None，使用默认配置
        """
        self.downsample_config = DownsampleConfig.get_config(config_name)
        self.original_rate = DownsampleConfig.ORIGINAL_SAMPLE_RATE
        self.target_rate = self.downsample_config['target_rate']
        self.downsample_factor = self.downsample_config['factor']
        
        print(f"初始化信号处理器：")
        print(f"  配置: {config_name or DownsampleConfig.DEFAULT_CONFIG}")
        print(f"  原始采样率: {self.original_rate/1e6:.1f} MHz")
        print(f"  目标采样率: {self.target_rate/1e6:.1f} MHz")
        print(f"  降采样因子: {self.downsample_factor}")
        
        # 设计抗混叠滤波器
        self._design_antialiasing_filter()
    
    def _design_antialiasing_filter(self):
        """设计抗混叠滤波器（低通滤波器）"""
        filter_config = DownsampleConfig.FILTER_CONFIG
        
        # 截止频率：目标奈奎斯特频率的80%
        nyquist = self.original_rate / 2
        cutoff = (self.target_rate / 2) * filter_config['cutoff_ratio']
        
        # 归一化截止频率
        normalized_cutoff = cutoff / nyquist
        
        if filter_config['filter_type'] == 'fir':
            # 使用FIR滤波器（线性相位，无失真）
            numtaps = filter_config['numtaps']
            self.filter_coeffs = signal.firwin(
                numtaps=numtaps,
                cutoff=normalized_cutoff,
                window='hamming'
            )
            print(f"  抗混叠滤波器: FIR, {numtaps}阶, 截止频率={cutoff/1e6:.2f} MHz")
        else:
            # 使用IIR滤波器（计算效率高）
            # Butterworth 8阶低通滤波器
            sos = signal.butter(
                N=8,
                Wn=normalized_cutoff,
                btype='low',
                output='sos'
            )
            self.filter_coeffs = sos
            print(f"  抗混叠滤波器: IIR Butterworth 8阶, 截止频率={cutoff/1e6:.2f} MHz")
        
        self.filter_type = filter_config['filter_type']
    
    def downsample_signal(self, signal_data):
        """
        对信号进行降采样（包含抗混叠滤波）
        
        参数：
            signal_data: 输入信号（复数数组）
        
        返回：
            降采样后的信号
        """
        # 步骤1：应用抗混叠滤波器
        if self.filter_type == 'fir':
            # FIR滤波器：分别滤波实部和虚部
            real_filtered = signal.lfilter(self.filter_coeffs, 1.0, signal_data.real)
            imag_filtered = signal.lfilter(self.filter_coeffs, 1.0, signal_data.imag)
            filtered = real_filtered + 1j * imag_filtered
        else:
            # IIR滤波器（SOS格式）
            real_filtered = signal.sosfilt(self.filter_coeffs, signal_data.real)
            imag_filtered = signal.sosfilt(self.filter_coeffs, signal_data.imag)
            filtered = real_filtered + 1j * imag_filtered
        
        # 步骤2：抽取（每隔downsample_factor取一个样本）
        downsampled = filtered[::self.downsample_factor]
        
        return downsampled
    
    def process_iq_file(self, input_path, output_path=None, save_metadata=True):
        """
        处理IQ文件：读取、降采样、保存
        
        参数：
            input_path: 输入.cf32文件路径
            output_path: 输出文件路径（如果为None，自动生成）
            save_metadata: 是否保存元数据
        
        返回：
            (output_path, metadata)
        """
        input_path = Path(input_path)
        
        # 自动生成输出路径
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_ds{self.downsample_factor}.cf32"
        else:
            output_path = Path(output_path)
        
        print(f"\n处理IQ文件: {input_path.name}")
        
        # 读取原始信号
        print("  读取原始信号...")
        signal_data = np.fromfile(str(input_path), dtype=np.complex64)
        original_samples = len(signal_data)
        original_duration = original_samples / self.original_rate
        
        print(f"    原始样本数: {original_samples:,}")
        print(f"    原始时长: {original_duration:.2f} 秒")
        
        # 降采样
        print("  应用抗混叠滤波器并降采样...")
        downsampled = self.downsample_signal(signal_data)
        
        new_samples = len(downsampled)
        new_duration = new_samples / self.target_rate
        
        print(f"    降采样后样本数: {new_samples:,}")
        print(f"    降采样后时长: {new_duration:.2f} 秒")
        print(f"    数据压缩比: {original_samples/new_samples:.1f}x")
        
        # 保存
        print(f"  保存到: {output_path.name}")
        downsampled.tofile(str(output_path))
        
        # 保存元数据
        metadata = {
            "input_file": str(input_path),
            "output_file": str(output_path),
            "original_sample_rate": self.original_rate,
            "target_sample_rate": self.target_rate,
            "downsample_factor": self.downsample_factor,
            "original_samples": int(original_samples),
            "downsampled_samples": int(new_samples),
            "original_duration_sec": float(original_duration),
            "downsampled_duration_sec": float(new_duration),
            "filter_type": self.filter_type,
            "config": self.downsample_config['description']
        }
        
        if save_metadata:
            metadata_path = output_path.with_suffix('.json')
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            print(f"  元数据保存到: {metadata_path.name}")
        
        return output_path, metadata
    
    def extract_spectrogram(self, signal_data, nperseg=256, noverlap=None):
        """
        提取信号的时频谱图（用于特征提取）
        
        参数：
            signal_data: 输入信号
            nperseg: 每段的样本数
            noverlap: 重叠样本数
        
        返回：
            (frequencies, times, spectrogram)
        """
        if noverlap is None:
            noverlap = nperseg // 2
        
        f, t, Sxx = signal.spectrogram(
            signal_data,
            fs=self.target_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            return_onesided=False,
            mode='magnitude'
        )
        
        # 转换为dB
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        
        return f, t, Sxx_db
    
    def compute_power_profile(self, signal_data, window_size=1000):
        """
        计算信号的功率包络（用于时间对齐）
        
        参数：
            signal_data: 输入信号
            window_size: 滑动窗口大小
        
        返回：
            功率包络数组
        """
        power = np.abs(signal_data) ** 2
        
        # 滑动平均
        kernel = np.ones(window_size) / window_size
        power_envelope = np.convolve(power, kernel, mode='same')
        
        return power_envelope


class FeatureExtractor:
    """特征提取器：从信号中提取用于训练的特征"""
    
    def __init__(self, processor: SignalProcessor):
        """
        初始化特征提取器
        
        参数：
            processor: SignalProcessor实例
        """
        self.processor = processor
    
    def extract_raw_iq(self, signal_data, segment_length=1000, overlap=0.5):
        """
        提取原始IQ数据段（最简单的特征）
        
        参数：
            signal_data: 输入信号
            segment_length: 每段长度
            overlap: 重叠比例
        
        返回：
            特征数组 (N, segment_length, 2)，最后一维是[I, Q]
        """
        hop = int(segment_length * (1 - overlap))
        segments = []
        
        for i in range(0, len(signal_data) - segment_length, hop):
            segment = signal_data[i:i+segment_length]
            # 分离I和Q
            iq = np.stack([segment.real, segment.imag], axis=-1)
            segments.append(iq)
        
        return np.array(segments)
    
    def extract_magnitude_phase(self, signal_data, segment_length=1000, overlap=0.5):
        """
        提取幅度和相位特征
        
        参数：
            signal_data: 输入信号
            segment_length: 每段长度
            overlap: 重叠比例
        
        返回：
            特征数组 (N, segment_length, 2)，最后一维是[magnitude, phase]
        """
        hop = int(segment_length * (1 - overlap))
        segments = []
        
        for i in range(0, len(signal_data) - segment_length, hop):
            segment = signal_data[i:i+segment_length]
            mag = np.abs(segment)
            phase = np.angle(segment)
            features = np.stack([mag, phase], axis=-1)
            segments.append(features)
        
        return np.array(segments)
    
    def extract_spectrogram_features(self, signal_data, nperseg=256):
        """
        提取时频谱特征
        
        参数：
            signal_data: 输入信号
            nperseg: FFT窗口大小
        
        返回：
            时频谱数组 (频率bins, 时间帧)
        """
        f, t, Sxx = self.processor.extract_spectrogram(signal_data, nperseg=nperseg)
        return Sxx


def batch_process_iq_files(input_dir, config_name=None, pattern="*_rx888.cf32"):
    """
    批量处理IQ文件
    
    参数：
        input_dir: 输入目录
        config_name: 降采样配置名称
        pattern: 文件匹配模式
    
    返回：
        处理结果列表
    """
    input_dir = Path(input_dir)
    processor = SignalProcessor(config_name)
    
    input_files = sorted(input_dir.glob(pattern))
    
    if not input_files:
        print(f"未找到匹配的文件: {input_dir / pattern}")
        return []
    
    print(f"\n找到 {len(input_files)} 个文件待处理")
    print("=" * 80)
    
    results = []
    for i, input_file in enumerate(input_files, 1):
        print(f"\n[{i}/{len(input_files)}]")
        try:
            output_path, metadata = processor.process_iq_file(input_file)
            results.append({
                "status": "success",
                "input": str(input_file),
                "output": str(output_path),
                "metadata": metadata
            })
        except Exception as e:
            print(f"  错误: {e}")
            results.append({
                "status": "error",
                "input": str(input_file),
                "error": str(e)
            })
    
    print("\n" + "=" * 80)
    success_count = sum(1 for r in results if r['status'] == 'success')
    print(f"处理完成: {success_count}/{len(input_files)} 成功")
    
    return results


if __name__ == "__main__":
    import sys
    
    # 示例用法
    print("信号处理模块")
    print("=" * 80)
    
    if len(sys.argv) > 1:
        # 命令行模式：批量处理
        input_dir = sys.argv[1]
        config_name = sys.argv[2] if len(sys.argv) > 2 else None
        
        batch_process_iq_files(input_dir, config_name)
    else:
        # 演示模式：打印配置信息
        DownsampleConfig.print_all_configs()
        
        print("\n使用示例：")
        print("=" * 80)
        print("1. 处理单个文件：")
        print("   processor = SignalProcessor('balanced')")
        print("   processor.process_iq_file('path/to/file_rx888.cf32')")
        print()
        print("2. 批量处理：")
        print("   python signal_processing.py /path/to/IQ/dir balanced")
        print()
        print("3. 分析信号带宽（确定最佳降采样参数）：")
        print("   from config import analyze_signal_bandwidth")
        print("   analyze_signal_bandwidth('path/to/file_rx888.cf32')")
        print("=" * 80)
