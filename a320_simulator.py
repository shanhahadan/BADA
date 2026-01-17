import numpy as np
import pandas as pd
import os

# --- BADA 模型核心函数 (采用用户逻辑) ---

def isa_model(H_ft):
    """国际标准大气 (ISA) 模型，计算给定高度下的温度、压力、密度和音速。"""
    g = 9.80665       # 重力加速度 (m/s^2)
    R = 287.0528      # 干空气气体常数 (J/(kg*K))
    T0 = 288.15       # 海平面标准温度 (K)
    P0 = 101325.0     # 海平面标准压力 (Pa)
    rho0 = 1.225      # 海平面标准密度 (kg/m^3)
    lambda_val = 0.0065 # 对流层温度梯度 (K/m)
    H_trop = 11000.0  # 对流层顶高度 (m)
    gamma = 1.4       # 绝热指数
    
    FT_TO_M = 0.3048
    H = H_ft * FT_TO_M
    
    if H <= H_trop:
        T_amb = T0 - lambda_val * H
        P = P0 * (T_amb / T0)**(g / (R * lambda_val))
        rho = rho0 * (T_amb / T0)**(g / (R * lambda_val) - 1)
    else:
        T_trop = T0 - lambda_val * H_trop
        P_trop = P0 * (T_trop / T0)**(g / (R * lambda_val))
        rho_trop = rho0 * (T_trop / T0)**(g / (R * lambda_val) - 1)
        
        T_amb = T_trop
        P = P_trop * np.exp(-g / (R * T_amb) * (H - H_trop))
        rho = rho_trop * np.exp(-g / (R * T_amb) * (H - H_trop))
        
    a = np.sqrt(gamma * R * T_amb) # 音速 (m/s)
    
    return {
        'T_amb': T_amb,
        'P': P,
        'rho': rho,
        'a': a
    }

def bada_cruise_performance(H_ft, M, m, A320_PARAMS):
    """BADA 模型巡航性能计算 (整合校准参数和修正系数)"""
    g = 9.80665       # 重力加速度 (m/s^2)
    M_PER_S_TO_KTS = 1.94384
    N_TO_KN = 0.001
    
    isa_data = isa_model(H_ft)
    rho = isa_data['rho']
    a = isa_data['a']
    
    V_TAS_mps = M * a  # 真空速 (m/s)
    V_TAS_kts = V_TAS_mps * M_PER_S_TO_KTS # 真空速 (knots)
    
    C_L = (2 * m * g) / (rho * V_TAS_mps**2 * A320_PARAMS['S'])
    
    # 使用校准后的阻力系数
    C_D = A320_PARAMS['C_D0_cr'] + A320_PARAMS['C_D2_cr'] * C_L**2
    
    D_N = 0.5 * rho * V_TAS_mps**2 * A320_PARAMS['S'] * C_D
    
    T_N = D_N
    T_KN = T_N * N_TO_KN # 推力 (kN)
    
    # 使用校准后的燃油系数和巡航修正系数
    eta = A320_PARAMS['C_f1'] * (1 + V_TAS_kts / A320_PARAMS['C_f2'])
    
    f_nom_kg_min = eta * T_KN * A320_PARAMS['C_fcr'] # 引入巡航修正系数
    f_nom_kg_hour = f_nom_kg_min * 60
    
    return {
        'H_ft': H_ft,
        'M': M,
        'm_kg': m,
        'rho_kg_m3': rho,
        'a_mps': a,
        'V_TAS_kts': V_TAS_kts,
        'C_L': C_L,
        'C_D': C_D,
        'D_N': D_N,
        'T_KN': T_KN,
        'eta_kg_min_kN': eta,
        'f_nom_kg_min': f_nom_kg_min,
        'f_nom_kg_hour': f_nom_kg_hour
    }

# --- 仿真主程序 ---
if __name__ == "__main__":
    print("正在运行 bada_simulator_updated.py 生成校准后的仿真数据...")

    # 1. 定义 A320 飞机参数 (整合 BADA 3.7 精确校准值)
    A320_PARAMS = {
        'S': 122.6,         # 机翼参考面积 (m^2)
        'm_ref': 64000.0,   # 参考质量 (kg)
        'C_D0_cr': 0.0210,  # 校准后的巡航零升力阻力系数
        'C_D2_cr': 0.0375,  # 校准后的巡航诱导阻力系数
        'C_f1': 0.6333,     # 校准后的第一燃油流量系数 (kg/(min*kN))
        'C_f2': 441.923,    # 校准后的第二燃油流量系数 (knots)
        'C_fcr': 0.95423,   # 巡航修正系数
        'M_cr': 0.78        # 典型巡航马赫数
    }

    # 2. 设置输出目录
    output_dir = 'analysis_results'
    os.makedirs(output_dir, exist_ok=True)

    # --- 场景 1: 不同高度层对油耗的影响 ---
    altitudes_ft = [10000, 20000, 30000, 35000, 40000]
    M_fixed = A320_PARAMS['M_cr']
    m_fixed = A320_PARAMS['m_ref']

    results_altitude = []
    for H_ft in altitudes_ft:
        data = bada_cruise_performance(H_ft, M_fixed, m_fixed, A320_PARAMS)
        results_altitude.append(data)
    df_altitude = pd.DataFrame(results_altitude)
    df_altitude.to_csv(os.path.join(output_dir, 'cruise_fuel_consumption_by_altitude.csv'), index=False)
    print(f"场景 1 模拟完成，结果已保存到 {output_dir}/cruise_fuel_consumption_by_altitude.csv")

    # --- 场景 2: 不同马赫数对油耗的影响 ---
    H_fixed_mach = 35000  # 固定高度 35000 ft
    m_fixed_mach = A320_PARAMS['m_ref']  # 固定质量 64000 kg
    mach_numbers = np.arange(0.70, 0.82 + 0.001, 0.03) # 马赫数范围

    results_mach = []
    for M in mach_numbers:
        data = bada_cruise_performance(H_fixed_mach, M, m_fixed_mach, A320_PARAMS)
        results_mach.append(data)
    df_mach = pd.DataFrame(results_mach)
    df_mach.to_csv(os.path.join(output_dir, 'mach_effect_simulation.csv'), index=False)
    print(f"场景 2 模拟完成，结果已保存到 {output_dir}/mach_effect_simulation.csv")

    # --- 场景 3: 不同质量对油耗的影响 ---
    H_fixed_mass = 35000  # 固定高度 35000 ft
    M_fixed_mass = A320_PARAMS['M_cr']  # 固定马赫数 0.78
    mass_numbers = np.arange(50000, 75000 + 1, 5000) # 质量范围 (kg)

    results_mass = []
    for m in mass_numbers:
        data = bada_cruise_performance(H_fixed_mass, M_fixed_mass, m, A320_PARAMS)
        results_mass.append(data)
    df_mass = pd.DataFrame(results_mass)
    df_mass.to_csv(os.path.join(output_dir, 'mass_effect_simulation.csv'), index=False)
    print(f"场景 3 模拟完成，结果已保存到 {output_dir}/mass_effect_simulation.csv")

    print("\n所有校准后的仿真数据已生成。")
