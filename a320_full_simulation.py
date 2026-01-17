import numpy as np
import pandas as pd
import os

class A320Simulator:
    def __init__(self):
        # BADA 3.7 A320 (CFM56-5B4) 精确参数
        self.S = 122.6              # 机翼参考面积 (m²)
        self.m = 64000              # 初始质量 (kg)
        self.g = 9.80665            # 重力加速度 (m/s²)
        self.M_PER_S_TO_KTS = 1.94384  # m/s转节转换系数
        
        # 阻力系数
        self.cd0_cr = 0.0210        # 巡航零升力阻力系数
        self.cd2_cr = 0.0375        # 巡航诱导阻力系数
        self.cd0_ap = 0.045         # 进近零升力阻力系数
        self.cd2_ap = 0.045         # 进近诱导阻力系数
        self.cd0_ld = 0.085         # 着陆零升力阻力系数
        self.cd2_ld = 0.055         # 着陆诱导阻力系数
        
        # 燃油系数
        self.cf1 = 0.6333           # 推力特定燃油消耗系数 (kg/(min·kN))
        self.cf2 = 441.923          # 速度修正系数 (knots)
        self.cfcr = 0.95423         # 巡航修正系数
        
        # 怠速燃油系数
        self.cf3 = 9.134            # 怠速燃油流量基础值 (kg/min)
        self.cf4 = 79668            # 高度修正系数 (ft)
        
        # 推力系数 (公式3.7-1: T_max_climb = C_Tc,1 × (1 - h/C_Tc,2 + C_Tc,3 × h²))
        self.ctc1 = 304000          # 最大爬升推力系数 (N)
        self.ctc2 = 44800           # 高度修正系数1 (ft)
        self.ctc3 = 1.16e-09        # 高度修正系数2 (1/ft²)
        self.ctc4 = 6.75            # 温度修正系数1 (°C)
        self.ctc5 = 1.00e-04        # 温度修正系数2 (1/°C)
        
        # 下降推力系数 (公式3.7-9, 3.7-10)
        self.ctdes_low = 0.073      # 低高度下降推力系数
        self.ctdes_high = 0.206     # 高高度下降推力系数
        self.h_des = 8000           # 下降高度分界点 (ft)
        
        # 能量分配系数 (ESF) 常数
        self.R = 287.05287          # 空气气体常数 (m²/K·s²)
        self.k_T = -0.0065          # 对流层温度梯度 (K/m)
        self.gamma = 1.4            # 绝热指数
        
        # 标准大气常数
        self.T0 = 288.15            # 海平面标准温度 (K)
        self.P0 = 101325.0          # 海平面标准压力 (Pa)
        self.rho0 = 1.225           # 海平面标准密度 (kg/m³)
        self.H_trop = 11000.0       # 对流层顶高度 (m)
        self.FT_TO_M = 0.3048       # 英尺转米转换系数
        
        # 燃油密度 (用于质量更新)
        self.fuel_density = 0.8     # 航空燃油密度 (kg/L)
        
        # 仿真状态
        self.current_mass = self.m  # 当前质量 (kg)
        self.total_fuel_burned = 0  # 总耗油量 (kg)

    def isa_model(self, H_ft):
        """国际标准大气模型 (公式3.2-1到3.2-11)
        
        参数:
            H_ft: 高度 (ft)
            
        返回:
            dict: 包含温度、压力、密度和音速的字典
        """
        H = H_ft * self.FT_TO_M  # 转换为米
        
        if H <= self.H_trop:  # 对流层
            # 公式3.2-5: T = T0 - 6.5 * h / 1000
            T_amb = self.T0 - 0.0065 * H
            
            # 公式3.2-6: ρ = ρ0 * (T/T0)^(-g/(k_T*R) - 1)
            exponent = -self.g / (self.k_T * self.R) - 1
            P = self.P0 * (T_amb / self.T0)**(self.g / (self.k_T * self.R))
            rho = self.rho0 * (T_amb / self.T0)**exponent
        else:  # 平流层
            T_trop = self.T0 - 0.0065 * self.H_trop
            
            # 计算对流层顶的参数
            exponent_trop = -self.g / (self.k_T * self.R) - 1
            P_trop = self.P0 * (T_trop / self.T0)**(self.g / (self.k_T * self.R))
            rho_trop = self.rho0 * (T_trop / self.T0)**exponent_trop
            
            T_amb = T_trop  # 平流层温度恒定
            
            # 公式3.2-9: ρ = ρ_trop * exp(-g/(R*T_trop)*(h - h_trop))
            P = P_trop * np.exp(-self.g / (self.R * T_trop) * (H - self.H_trop))
            rho = rho_trop * np.exp(-self.g / (self.R * T_trop) * (H - self.H_trop))
        
        # 公式3.2-11: a = 340.29 * sqrt(T/T0_ISA)
        a = np.sqrt(self.gamma * self.R * T_amb)
        
        return {
            'T': T_amb,      # 温度 (K)
            'P': P,          # 压力 (Pa)
            'rho': rho,      # 密度 (kg/m³)
            'a': a,          # 音速 (m/s)
            'H_m': H         # 高度 (m)
        }

    def calculate_max_climb_thrust(self, h_ft, delta_t_isa=0):
        """计算最大爬升推力 (公式3.7-1, 3.7-4, 3.7-5)
        
        公式3.7-1: (T_max_climb)_ISA = C_Tc,1 × (1 - h/C_Tc,2 + C_Tc,3 × h²)
        公式3.7-4: T_max_climb = (T_max_climb)_ISA × (1 - C_Tc,5 × (ΔT_ISA)_eff)
        公式3.7-5: (ΔT_ISA)_eff = ΔT_ISA - C_Tc,4
        """
        # 公式3.7-1
        thrust_isa = self.ctc1 * (1 - h_ft/self.ctc2 + self.ctc3 * h_ft**2)
        
        # 公式3.7-5
        delta_t_eff = delta_t_isa - self.ctc4
        
        # 公式3.7-4 (应用限制条件)
        if delta_t_eff < 0:
            delta_t_eff = 0
        
        temp_correction = 1 - self.ctc5 * delta_t_eff
        temp_correction = max(0.6, min(1.0, temp_correction))  # 公式3.7-6限制
        
        thrust = thrust_isa * temp_correction
        
        # 最小推力限制
        return max(thrust, 20000)

    def calculate_descent_thrust(self, h_ft, config='CR'):
        """计算下降推力 (公式3.7-9, 3.7-10)
        
        公式3.7-9: T_des,high = C_Tdes,high × T_max_climb (h > h_des)
        公式3.7-10: T_des,low = C_Tdes,low × T_max_climb (h ≤ h_des)
        """
        max_climb_thrust = self.calculate_max_climb_thrust(h_ft)
        
        if h_ft > self.h_des:
            # 公式3.7-9: 高高度下降推力
            return max_climb_thrust * self.ctdes_high
        else:
            # 公式3.7-10: 低高度下降推力
            if config == 'AP':
                return max_climb_thrust * 0.12  # C_Tdes,app
            elif config == 'LD':
                return max_climb_thrust * 0.03  # C_Tdes,ld
            else:
                return max_climb_thrust * self.ctdes_low

    def calculate_drag(self, h_ft, v_tas_kts, config='CR'):
        """计算阻力 (公式3.6-1, 3.6-2, 3.6-3, 3.6-5)
        
        公式3.6-1: C_L = (2·m·g) / (ρ·V_TAS²·S)
        公式3.6-2: C_D = C_D0,CR + C_D2,CR × C_L² (巡航)
        公式3.6-3: C_D = C_D0,AP + C_D2,AP × C_L² (进近)
        公式3.6-5: D = 0.5 × C_D × ρ × V_TAS² × S
        """
        isa_data = self.isa_model(h_ft)
        rho = isa_data['rho']
        v_tas_ms = v_tas_kts / self.M_PER_S_TO_KTS
        
        # 公式3.6-1 (假设坡度角φ=0, cosφ=1)
        cl = (2 * self.current_mass * self.g) / (rho * v_tas_ms**2 * self.S)
        
        # 根据配置选择阻力系数
        if config == 'CR':
            cd0, cd2 = self.cd0_cr, self.cd2_cr
        elif config == 'AP':
            cd0, cd2 = self.cd0_ap, self.cd2_ap
        elif config == 'LD':
            cd0, cd2 = self.cd0_ld, self.cd2_ld
        else:
            cd0, cd2 = self.cd0_cr, self.cd2_cr
        
        # 公式3.6-2, 3.6-3
        cd = cd0 + cd2 * cl**2
        
        # 公式3.6-5
        drag = 0.5 * cd * rho * v_tas_ms**2 * self.S
        
        return drag

    def calculate_energy_share_factor(self, h_ft, v_tas_kts, is_climb=True):
        """计算能量分配系数 f(M) (公式3.1-5到3.1-8)
        
        公式3.1-5: f(M) = 1.0 (平流层恒定马赫数)
        公式3.1-6: f(M) = [1 + (γ·R·k_T/(2g))·M²]⁻¹ (对流层恒定马赫数)
        简化实现：根据高度和速度模式选择合适的f(M)
        """
        isa_data = self.isa_model(h_ft)
        v_tas_ms = v_tas_kts / self.M_PER_S_TO_KTS
        M = v_tas_ms / isa_data['a']  # 马赫数
        
        # 简化的能量分配系数
        if h_ft * self.FT_TO_M > self.H_trop:  # 平流层
            if is_climb:
                return 1.0  # 公式3.1-5
            else:
                return 1.0
        else:  # 对流层
            if is_climb:
                # 公式3.1-6的简化版本
                return 1.0 / (1 + 0.2 * M**2)
            else:
                # 下降阶段
                return 0.85

    def calculate_rocd(self, thrust, drag, v_tas_kts, is_climb=True):
        """计算爬升/下降率 (公式3.1-4)
        
        公式3.1-4: dh/dt = [(T - D) × V_TAS / (m·g)] × f(M)
        """
        v_tas_ms = v_tas_kts / self.M_PER_S_TO_KTS
        
        # 计算能量分配系数
        esf = self.calculate_energy_share_factor(
            self.current_altitude, 
            v_tas_kts, 
            is_climb
        )
        
        # 公式3.1-4
        rocd_ms = ((thrust - drag) * v_tas_ms) / (self.current_mass * self.g) * esf
        
        # 转换为英尺/分钟
        rocd_fpm = rocd_ms * 196.85
        
        return rocd_fpm

    def calculate_fuel_flow(self, thrust_n, v_tas_kts, phase='climb'):
        """计算燃油流量 (公式3.9-1, 3.9-4, 3.9-5)
        
        公式3.9-1: η = C_f1 × (1 + V_TAS/C_f2)
        公式3.9-3: f_nom = η × T
        公式3.9-4: f_min = C_f3 × (1 - h/C_f4) (下降)
        公式3.9-5: f_cr = η × T × C_fcr (巡航)
        """
        if phase == 'descent':
            # 公式3.9-4: 下降怠速燃油流量
            ff_min = self.cf3 * (1 - self.current_altitude / self.cf4)
            return max(ff_min, 0.5)  # 最小燃油流量限制
        else:
            thrust_kn = thrust_n / 1000.0
            
            # 公式3.9-1
            eta = self.cf1 * (1 + v_tas_kts / self.cf2)
            
            # 公式3.9-3
            ff = eta * thrust_kn
            
            if phase == 'cruise':
                # 公式3.9-5: 巡航修正
                ff *= self.cfcr
            
            return ff

    def update_mass(self, fuel_flow_kg_min, dt_min):
        """更新飞机质量"""
        fuel_burned = fuel_flow_kg_min * dt_min
        self.current_mass -= fuel_burned
        self.total_fuel_burned += fuel_burned
        return self.current_mass

    def run_full_simulation(self):
        """运行完整飞行仿真"""
        # 设置输出路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(current_dir, 'a320_full_simulation_results.csv')
        
        results = []
        
        # 仿真参数
        dt = 1.0  # 时间步长 (分钟)
        time_total = 0  # 总时间 (分钟)
        
        # ========== 1. 爬升阶段 (0 -> 35000 ft) ==========
        print("阶段 1: 爬升 (0 -> 35000 ft)")
        self.current_altitude = 0  # 起始高度 (ft)
        v_climb = 250  # 爬升速度 (knots)
        
        while self.current_altitude < 35000:
            # 计算推力和阻力
            thrust = self.calculate_max_climb_thrust(self.current_altitude)
            drag = self.calculate_drag(self.current_altitude, v_climb, 'CR')
            
            # 计算爬升率
            rocd_fpm = self.calculate_rocd(thrust, drag, v_climb, is_climb=True)
            
            # 计算燃油流量
            ff_min = self.calculate_fuel_flow(thrust, v_climb, 'climb')
            ff_h = ff_min * 60
            
            # 更新状态
            self.current_altitude += rocd_fpm * dt
            self.update_mass(ff_min, dt)
            time_total += dt
            
            # 记录结果
            results.append({
                'Time': time_total,
                'Phase': 'Climb',
                'Altitude_ft': self.current_altitude,
                'Speed_kts': v_climb,
                'Thrust_N': thrust,
                'Drag_N': drag,
                'ROCD_fpm': rocd_fpm,
                'FuelFlow_kg_h': ff_h,
                'Mass_kg': self.current_mass,
                'TotalFuel_kg': self.total_fuel_burned
            })
            
            if self.current_altitude > 35000:
                self.current_altitude = 35000
                break
        
        # ========== 2. 巡航阶段 (35000 ft, 120分钟) ==========
        print("阶段 2: 巡航 (35000 ft, 120分钟)")
        v_cruise = 450  # 巡航速度 (knots)
        
        for step in range(120):
            # 巡航状态: 推力 = 阻力
            drag = self.calculate_drag(35000, v_cruise, 'CR')
            thrust = drag
            
            # 计算燃油流量
            ff_min = self.calculate_fuel_flow(thrust, v_cruise, 'cruise')
            ff_h = ff_min * 60
            
            # 更新状态
            self.update_mass(ff_min, dt)
            time_total += dt
            
            # 记录结果
            results.append({
                'Time': time_total,
                'Phase': 'Cruise',
                'Altitude_ft': 35000,
                'Speed_kts': v_cruise,
                'Thrust_N': thrust,
                'Drag_N': drag,
                'ROCD_fpm': 0,
                'FuelFlow_kg_h': ff_h,
                'Mass_kg': self.current_mass,
                'TotalFuel_kg': self.total_fuel_burned
            })
        
        # ========== 3. 下降阶段 (35000 -> 3000 ft) ==========
        print("阶段 3: 下降 (35000 -> 3000 ft)")
        v_descent = 280  # 下降速度 (knots)
        
        while self.current_altitude > 3000:
            # 计算下降推力和阻力
            thrust = self.calculate_descent_thrust(self.current_altitude, 'CR')
            drag = self.calculate_drag(self.current_altitude, v_descent, 'CR')
            
            # 计算下降率 (负的爬升率)
            rocd_fpm = self.calculate_rocd(thrust, drag, v_descent, is_climb=False)
            
            # 确保下降率为负值
            if rocd_fpm > 0:
                rocd_fpm = -abs(rocd_fpm)
            
            # 计算燃油流量
            ff_min = self.calculate_fuel_flow(thrust, v_descent, 'descent')
            ff_h = ff_min * 60
            
            # 更新状态
            self.current_altitude += rocd_fpm * dt
            self.update_mass(ff_min, dt)
            time_total += dt
            
            # 记录结果
            results.append({
                'Time': time_total,
                'Phase': 'Descent',
                'Altitude_ft': self.current_altitude,
                'Speed_kts': v_descent,
                'Thrust_N': thrust,
                'Drag_N': drag,
                'ROCD_fpm': rocd_fpm,
                'FuelFlow_kg_h': ff_h,
                'Mass_kg': self.current_mass,
                'TotalFuel_kg': self.total_fuel_burned
            })
            
            if self.current_altitude < 3000:
                self.current_altitude = 3000
                break
        
        # ========== 4. 进近阶段 (3000 -> 1000 ft) ==========
        print("阶段 4: 进近 (3000 -> 1000 ft)")
        v_approach = 220  # 进近速度 (knots)
        
        while self.current_altitude > 1000:
            # 计算进近推力和阻力
            thrust = self.calculate_descent_thrust(self.current_altitude, 'AP')
            drag = self.calculate_drag(self.current_altitude, v_approach, 'AP')
            
            # 计算下降率
            rocd_fpm = self.calculate_rocd(thrust, drag, v_approach, is_climb=False)
            if rocd_fpm > 0:
                rocd_fpm = -abs(rocd_fpm)
            
            # 计算燃油流量
            ff_min = self.calculate_fuel_flow(thrust, v_approach, 'descent')
            ff_h = ff_min * 60
            
            # 更新状态
            self.current_altitude += rocd_fpm * dt
            self.update_mass(ff_min, dt)
            time_total += dt
            
            # 记录结果
            results.append({
                'Time': time_total,
                'Phase': 'Approach',
                'Altitude_ft': self.current_altitude,
                'Speed_kts': v_approach,
                'Thrust_N': thrust,
                'Drag_N': drag,
                'ROCD_fpm': rocd_fpm,
                'FuelFlow_kg_h': ff_h,
                'Mass_kg': self.current_mass,
                'TotalFuel_kg': self.total_fuel_burned
            })
            
            if self.current_altitude < 1000:
                self.current_altitude = 1000
                break
        
        # ========== 5. 着陆阶段 (1000 -> 0 ft) ==========
        print("阶段 5: 着陆 (1000 -> 0 ft)")
        v_landing = 145  # 着陆速度 (knots)
        
        while self.current_altitude > 0:
            # 计算着陆推力和阻力
            thrust = self.calculate_descent_thrust(self.current_altitude, 'LD')
            drag = self.calculate_drag(self.current_altitude, v_landing, 'LD')
            
            # 计算下降率
            rocd_fpm = self.calculate_rocd(thrust, drag, v_landing, is_climb=False)
            if rocd_fpm > 0:
                rocd_fpm = -abs(rocd_fpm)
            
            # 计算燃油流量
            ff_min = self.calculate_fuel_flow(thrust, v_landing, 'descent')
            ff_h = ff_min * 60
            
            # 更新状态
            self.current_altitude += rocd_fpm * dt
            self.update_mass(ff_min, dt)
            time_total += dt
            
            # 记录结果
            results.append({
                'Time': time_total,
                'Phase': 'Landing',
                'Altitude_ft': max(0, self.current_altitude),
                'Speed_kts': v_landing,
                'Thrust_N': thrust,
                'Drag_N': drag,
                'ROCD_fpm': rocd_fpm,
                'FuelFlow_kg_h': ff_h,
                'Mass_kg': self.current_mass,
                'TotalFuel_kg': self.total_fuel_burned
            })
            
            if self.current_altitude <= 0:
                break
        
        # 保存结果
        df = pd.DataFrame(results)
        df.to_csv(output_path, index=False)
        
        print(f"\n仿真完成!")
        print(f"总飞行时间: {time_total:.1f} 分钟")
        print(f"总燃油消耗: {self.total_fuel_burned:.1f} kg")
        print(f"最终质量: {self.current_mass:.1f} kg")
        print(f"结果保存至: {output_path}")
        
        return df

# 运行仿真
if __name__ == "__main__":
    simulator = A320Simulator()
    results_df = simulator.run_full_simulation()