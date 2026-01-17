import pandas as pd
import matplotlib.pyplot as plt
import os
import platform

# 设置 Matplotlib 支持中文显示 (增强兼容性)
system = platform.system()
if system == "Windows":
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
elif system == "Darwin":  # macOS
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'sans-serif']
else:  # Linux (Manus Sandbox)
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans', 'sans-serif']

plt.rcParams["axes.unicode_minus"] = False

# --- 绘图函数 ---

def plot_altitude_vs_fuel(data_path):
    """绘制高度 vs 油耗图"""
    df = pd.read_csv(data_path)
    plt.figure(figsize=(10, 6))
    plt.plot(df["H_ft"], df["f_nom_kg_hour"], "-o", linewidth=2, markersize=8)
    plt.title("A320 巡航油耗随高度变化 (M 0.78, 64000 kg)", fontsize=14, fontweight='bold')
    plt.xlabel("飞行高度 (ft)", fontsize=12)
    plt.ylabel("燃油消耗率 (kg/h)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(df["H_ft"])
    
    # 添加数值标注
    for x, y in zip(df["H_ft"], df["f_nom_kg_hour"]):
        plt.annotate(f"{int(y)}", (x, y), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold')
        
    plt.savefig(os.path.join("analysis_results", "altitude_vs_fuel_consumption.png"), dpi=300)
    print("高度 vs 油耗图已保存。")

def plot_mach_vs_fuel(data_path):
    """绘制马赫数 vs 油耗图"""
    df = pd.read_csv(data_path)
    plt.figure(figsize=(10, 6))
    plt.plot(df["M"], df["f_nom_kg_hour"], "-o", linewidth=2, color="r", markersize=8)
    plt.title("A320 巡航油耗随马赫数变化 (35000 ft, 64000 kg)", fontsize=14, fontweight='bold')
    plt.xlabel("马赫数 (M)", fontsize=12)
    plt.ylabel("燃油消耗率 (kg/h)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(df["M"])
    
    # 添加数值标注
    for x, y in zip(df["M"], df["f_nom_kg_hour"]):
        plt.annotate(f"{int(y)}", (x, y), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold', color='darkred')
        
    plt.savefig(os.path.join("analysis_results", "mach_vs_fuel_consumption.png"), dpi=300)
    print("马赫数 vs 油耗图已保存。")

def plot_mass_vs_fuel(data_path):
    """绘制质量 vs 油耗图"""
    df = pd.read_csv(data_path)
    plt.figure(figsize=(10, 6))
    plt.plot(df["m_kg"] / 1000, df["f_nom_kg_hour"], "-o", linewidth=2, color="g", markersize=8)
    plt.title("A320 巡航油耗随质量变化 (35000 ft, M 0.78)", fontsize=14, fontweight='bold')
    plt.xlabel("飞机质量 (吨)", fontsize=12)
    plt.ylabel("燃油消耗率 (kg/h)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(df["m_kg"] / 1000)
    
    # 添加数值标注
    for x, y in zip(df["m_kg"] / 1000, df["f_nom_kg_hour"]):
        plt.annotate(f"{int(y)}", (x, y), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold', color='darkgreen')
        
    plt.savefig(os.path.join("analysis_results", "mass_vs_fuel_consumption.png"), dpi=300)
    print("质量 vs 油耗图已保存。")

# --- 分析主程序 ---
if __name__ == "__main__":
    print("正在运行 analysis_updated.py 生成图表...")

    output_dir = "analysis_results"
    altitude_data_path = os.path.join(output_dir, "cruise_fuel_consumption_by_altitude.csv")
    mach_data_path = os.path.join(output_dir, "mach_effect_simulation.csv")
    mass_data_path = os.path.join(output_dir, "mass_effect_simulation.csv")

    if not os.path.exists(altitude_data_path) or \
       not os.path.exists(mach_data_path) or \
       not os.path.exists(mass_data_path):
        print("错误：一个或多个数据文件不存在。请先运行 bada_simulator_updated.py 生成数据文件。")
    else:
        plot_altitude_vs_fuel(altitude_data_path)
        plot_mach_vs_fuel(mach_data_path)
        plot_mass_vs_fuel(mass_data_path)
        print("所有图表已生成并保存。")
