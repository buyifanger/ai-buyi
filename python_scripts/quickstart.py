#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速开始脚本：一键完成信号分析、处理和训练

使用方法：
    python quickstart.py --help
"""

import argparse
import sys
from pathlib import Path

from config import (
    DownsampleConfig,
    TrainingConfig,
    analyze_signal_bandwidth,
    IQ_DIR
)


def print_banner():
    """打印欢迎信息"""
    print("=" * 80)
    print(" 打印机信号恢复训练系统 - 快速开始")
    print("=" * 80)
    print()


def step1_analyze_signal(data_dir):
    """步骤1：分析信号频谱"""
    print("[步骤1] 分析信号频谱")
    print("-" * 80)
    
    data_dir = Path(data_dir)
    
    # 查找第一个IQ文件
    iq_files = sorted(data_dir.glob("*_rx888.cf32"))
    if not iq_files:
        print(f"❌ 未找到IQ文件：{data_dir}/*_rx888.cf32")
        print("   请先运行采集脚本生成数据")
        return None
    
    sample_file = iq_files[0]
    print(f"📊 分析文件: {sample_file.name}")
    print()
    
    try:
        suggested_config = analyze_signal_bandwidth(
            str(sample_file),
            sample_rate=32e6,
            plot=True
        )
        print()
        print(f"✅ 分析完成！频谱图已保存")
        return suggested_config
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        print("   将使用默认配置: balanced")
        return "balanced"


def step2_process_signals(data_dir, config_name):
    """步骤2：批量处理信号"""
    print("\n[步骤2] 批量降采样处理")
    print("-" * 80)
    
    from signal_processing import batch_process_iq_files
    
    data_dir = Path(data_dir)
    
    # 检查是否已经处理过
    processed_files = list(data_dir.glob(f"*_ds*.cf32"))
    if processed_files:
        print(f"⚠️  发现 {len(processed_files)} 个已处理的文件")
        response = input("   是否重新处理？(y/N): ").strip().lower()
        if response != 'y':
            print("   跳过处理步骤")
            return True
    
    print(f"🔧 使用配置: {config_name}")
    print()
    
    try:
        results = batch_process_iq_files(
            str(data_dir),
            config_name=config_name
        )
        
        success_count = sum(1 for r in results if r['status'] == 'success')
        if success_count > 0:
            print(f"\n✅ 处理完成：{success_count} 个文件")
            return True
        else:
            print(f"\n❌ 处理失败")
            return False
    except Exception as e:
        print(f"❌ 批量处理失败: {e}")
        return False


def step3_train_model(data_dir, epochs, resume, downsample_config):
    """步骤3：训练模型"""
    print("\n[步骤3] 训练模型")
    print("-" * 80)
    
    # 导入训练模块（延迟导入以加快启动速度）
    try:
        from train import main as train_main
    except ImportError as e:
        print(f"❌ 导入训练模块失败: {e}")
        print("   请确保已安装所有依赖：pip install -r requirements.txt")
        return False
    
    # 构造训练参数
    print(f"🚀 开始训练")
    print(f"   数据目录: {data_dir}")
    print(f"   训练轮数: {epochs}")
    print(f"   恢复训练: {'是' if resume else '否'}")
    print(f"   降采样配置: {downsample_config}")
    print()
    
    # 修改sys.argv以传递参数给train.py的main函数
    original_argv = sys.argv.copy()
    sys.argv = [
        'train.py',
        '--data_dir', str(data_dir),
        '--epochs', str(epochs),
        '--downsample', downsample_config
    ]
    if resume:
        sys.argv.append('--resume')
    
    try:
        train_main()
        print("\n✅ 训练完成！")
        return True
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        print("   提示：下次可以使用 --resume 恢复训练")
        return False
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        sys.argv = original_argv


def interactive_mode():
    """交互式模式"""
    print_banner()
    
    print("📋 交互式配置")
    print("-" * 80)
    
    # 1. 数据目录
    default_data_dir = str(IQ_DIR)
    data_dir = input(f"数据目录 [{default_data_dir}]: ").strip()
    if not data_dir:
        data_dir = default_data_dir
    
    data_dir = Path(data_dir)
    if not data_dir.exists():
        print(f"❌ 目录不存在: {data_dir}")
        return
    
    # 2. 是否分析信号
    print()
    response = input("是否分析信号频谱？(Y/n): ").strip().lower()
    if response in ['', 'y', 'yes']:
        suggested_config = step1_analyze_signal(data_dir)
        if suggested_config is None:
            return
    else:
        suggested_config = DownsampleConfig.DEFAULT_CONFIG
    
    # 3. 选择降采样配置
    print()
    print("可用的降采样配置：")
    configs = list(DownsampleConfig.DOWNSAMPLE_CONFIGS.keys())
    for i, name in enumerate(configs, 1):
        config = DownsampleConfig.DOWNSAMPLE_CONFIGS[name]
        marker = " (推荐)" if name == suggested_config else ""
        print(f"  {i}. {name}{marker} - {config['description']}")
    
    config_choice = input(f"\n选择配置 [默认: {suggested_config}]: ").strip()
    if config_choice.isdigit():
        idx = int(config_choice) - 1
        if 0 <= idx < len(configs):
            downsample_config = configs[idx]
        else:
            downsample_config = suggested_config
    elif config_choice in configs:
        downsample_config = config_choice
    else:
        downsample_config = suggested_config
    
    # 4. 处理信号
    if not step2_process_signals(data_dir, downsample_config):
        return
    
    # 5. 训练参数
    print()
    epochs_str = input(f"训练轮数 [{TrainingConfig.NUM_EPOCHS}]: ").strip()
    epochs = int(epochs_str) if epochs_str.isdigit() else TrainingConfig.NUM_EPOCHS
    
    print()
    response = input("是否从checkpoint恢复训练？(y/N): ").strip().lower()
    resume = response == 'y'
    
    # 6. 开始训练
    step3_train_model(data_dir, epochs, resume, downsample_config)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='快速开始脚本：一键完成信号分析、处理和训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法：

  1. 交互式模式（推荐新手）：
     python quickstart.py

  2. 全自动模式（分析+处理+训练）：
     python quickstart.py --data_dir D:/project/Python/recover_tp_py/IQ --auto

  3. 只分析信号：
     python quickstart.py --data_dir D:/project/Python/recover_tp_py/IQ --analyze-only

  4. 只处理信号：
     python quickstart.py --data_dir D:/project/Python/recover_tp_py/IQ --process-only --config balanced

  5. 只训练模型：
     python quickstart.py --data_dir D:/project/Python/recover_tp_py/IQ --train-only --resume
        """
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default=str(IQ_DIR),
        help=f'数据目录 (默认: {IQ_DIR})'
    )
    
    parser.add_argument(
        '--auto',
        action='store_true',
        help='全自动模式：分析+处理+训练'
    )
    
    parser.add_argument(
        '--analyze-only',
        action='store_true',
        help='只分析信号频谱'
    )
    
    parser.add_argument(
        '--process-only',
        action='store_true',
        help='只处理信号（降采样）'
    )
    
    parser.add_argument(
        '--train-only',
        action='store_true',
        help='只训练模型'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        choices=['high_quality', 'balanced', 'fast', 'ultra_fast'],
        default='balanced',
        help='降采样配置 (默认: balanced)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=TrainingConfig.NUM_EPOCHS,
        help=f'训练轮数 (默认: {TrainingConfig.NUM_EPOCHS})'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='从checkpoint恢复训练'
    )
    
    parser.add_argument(
        '--skip-analysis',
        action='store_true',
        help='跳过信号分析步骤'
    )
    
    args = parser.parse_args()
    
    # 如果没有指定任何选项，进入交互式模式
    if not any([args.auto, args.analyze_only, args.process_only, args.train_only]):
        interactive_mode()
        return
    
    # 命令行模式
    print_banner()
    
    data_dir = Path(args.data_dir)
    
    # 只分析
    if args.analyze_only:
        step1_analyze_signal(data_dir)
        return
    
    # 只处理
    if args.process_only:
        step2_process_signals(data_dir, args.config)
        return
    
    # 只训练
    if args.train_only:
        step3_train_model(data_dir, args.epochs, args.resume, args.config)
        return
    
    # 全自动模式
    if args.auto:
        # 步骤1：分析（可选）
        if not args.skip_analysis:
            suggested_config = step1_analyze_signal(data_dir)
            if suggested_config is None:
                return
            downsample_config = suggested_config
        else:
            downsample_config = args.config
        
        # 步骤2：处理
        if not step2_process_signals(data_dir, downsample_config):
            return
        
        # 步骤3：训练
        step3_train_model(data_dir, args.epochs, args.resume, downsample_config)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  操作被用户取消")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
