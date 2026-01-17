import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import platform
import numpy as np

# 自动选择中文字体以增强兼容性
system = platform.system()
if system == "Windows":
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
elif system == "Darwin":  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'sans-serif']
else:  # Linux (Manus Sandbox)
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans', 'sans-serif']

plt.rcParams['axes.unicode_minus'] = False

def visualize():
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(current_dir, 'a320_full_simulation_results.csv')
    output_img_path = os.path.join(current_dir, 'a320_full_simulation_analysis.png')
    output_csv_path = os.path.join(current_dir, 'a320_fuel_summary.csv')
    
    if not os.path.exists(input_path):
        print(f"错误：未找到数据文件 {input_path}，请先运行仿真脚本。")
        return

    df = pd.read_csv(input_path)
    
    # 查看列名以调试
    print("CSV文件列名：", df.columns.tolist())
    
    # 创建图形
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 20), sharex=True)
    
    # 1. 高度
    sns.lineplot(data=df, x=df.index, y='Altitude_ft', hue='Phase', ax=ax1, linewidth=2)
    ax1.set_title('A320 全过程飞行高度剖面 (ft)', fontsize=18, fontweight='bold')
    ax1.set_ylabel('高度 (ft)', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.7)
    
    # 只标注每个阶段开始和结束的高度
    phases = df['Phase'].unique()
    for phase in phases:
        phase_data = df[df['Phase'] == phase]
        if len(phase_data) > 0:
            start_idx = phase_data.index[0]
            end_idx = phase_data.index[-1]
            
            # 标注起点
            if start_idx < len(df) - 5:  # 避免在边界标注
                ax1.annotate(f"{int(phase_data.iloc[0]['Altitude_ft'])} ft", 
                           (start_idx, phase_data.iloc[0]['Altitude_ft']), 
                           textcoords="offset points", xytext=(10,5), 
                           ha='left', fontsize=10, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
            
            # 标注终点
            if end_idx > start_idx + 5:  # 避免在边界标注
                ax1.annotate(f"{int(phase_data.iloc[-1]['Altitude_ft'])} ft", 
                           (end_idx, phase_data.iloc[-1]['Altitude_ft']), 
                           textcoords="offset points", xytext=(-10,5), 
                           ha='right', fontsize=10, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))

    # 2. 燃油流量
    sns.lineplot(data=df, x=df.index, y='FuelFlow_kg_h', hue='Phase', ax=ax2, linewidth=2)
    ax2.set_title('A320 全过程燃油流量变化 (kg/h)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('燃油流量 (kg/h)', fontsize=14)
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    # 标注每个阶段的燃油流量最大值（如果明显）
    for phase in phases:
        phase_data = df[df['Phase'] == phase]
        if len(phase_data) > 10:  # 只在足够长的阶段标注
            max_ff_idx = phase_data['FuelFlow_kg_h'].idxmax()
            max_ff = phase_data['FuelFlow_kg_h'].max()
            min_ff = phase_data['FuelFlow_kg_h'].min()
            
            # 只在最大值明显大于最小值时才标注
            if max_ff > min_ff * 1.2:
                ax2.annotate(f"峰值: {int(max_ff)}", 
                           (max_ff_idx, max_ff), 
                           textcoords="offset points", xytext=(0,15), 
                           ha='center', fontsize=10, fontweight='bold',
                           arrowprops=dict(arrowstyle="->", color='darkred'),
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="pink", alpha=0.7))

    # 3. 累计油耗
    ax3.plot(df.index, df['TotalFuel_kg'], color='red', linewidth=3)
    ax3.set_title('A320 全过程累计燃油消耗 (kg)', fontsize=18, fontweight='bold')
    ax3.set_ylabel('累计油耗 (kg)', fontsize=14)
    ax3.set_xlabel('仿真步长 (min)', fontsize=14)
    ax3.grid(True, linestyle='--', alpha=0.7)
    
    # 标注每个阶段结束时的累计油耗
    prev_end_idx = 0
    for i, phase in enumerate(phases):
        phase_data = df[df['Phase'] == phase]
        if len(phase_data) > 0:
            end_idx = phase_data.index[-1]
            total_fuel = phase_data.iloc[-1]['TotalFuel_kg']
            
            # 只在阶段变化明显时标注
            if i == 0 or (total_fuel - df.iloc[prev_end_idx]['TotalFuel_kg']) > 100:
                # 计算偏移量，避免重叠
                offset_y = 15 if i % 2 == 0 else -25
                
                ax3.annotate(f"{phase}\n{int(total_fuel)} kg", 
                           (end_idx, total_fuel), 
                           textcoords="offset points", xytext=(10, offset_y), 
                           ha='left', fontsize=11, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
                           arrowprops=dict(arrowstyle="->", color='blue'))
                prev_end_idx = end_idx

    plt.tight_layout()
    plt.savefig(output_img_path, dpi=300, bbox_inches='tight')
    
    # 修正汇总逻辑：总油耗应为各阶段结束时的累计油耗差值
    summary_list = []
    prev_total = 0
    for phase in phases:
        phase_total = df[df['Phase'] == phase].iloc[-1]['TotalFuel_kg']
        fuel_used = phase_total - prev_total
        summary_list.append({
            '阶段': phase,
            '起始累计油耗 (kg)': prev_total,
            '结束累计油耗 (kg)': phase_total,
            '阶段油耗 (kg)': fuel_used,
            '百分比 (%)': round(fuel_used / df['TotalFuel_kg'].iloc[-1] * 100, 1)
        })
        prev_total = phase_total
    
    # 添加总计行
    summary_list.append({
        '阶段': '总计',
        '起始累计油耗 (kg)': 0,
        '结束累计油耗 (kg)': df['TotalFuel_kg'].iloc[-1],
        '阶段油耗 (kg)': df['TotalFuel_kg'].iloc[-1],
        '百分比 (%)': 100.0
    })
    
    summary = pd.DataFrame(summary_list)
    summary.to_csv(output_csv_path, index=False)
    
    # 打印汇总信息
    print("\n" + "="*60)
    print("燃油消耗汇总:")
    print("="*60)
    for _, row in summary.iterrows():
        if row['阶段'] != '总计':
            print(f"{row['阶段']:10} | 油耗: {row['阶段油耗 (kg)']:8.1f} kg | 占比: {row['百分比 (%)']:5.1f}%")
    print(f"{'总计':10} | 油耗: {summary.iloc[-1]['阶段油耗 (kg)']:8.1f} kg | 占比: 100.0%")
    print("="*60)
    
    print(f"\n可视化完成。")
    print(f"图表已保存至: {output_img_path}")
    print(f"汇总数据已保存至: {output_csv_path}")

if __name__ == "__main__":
    visualize()