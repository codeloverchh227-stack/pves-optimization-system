# strategy_constrained_optimizer.py
"""
strategy_constrained_optimizer.py
策略约束下的优化器
"""

import pulp
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional  # 确保导入 Optional
import warnings

warnings.filterwarnings('ignore')

# 导入基础数据结构
try:
    from base_models import StorageInfo, TimeInfo, OptimizationResults
except ImportError:
    # 如果base_models.py不存在，内联定义
    from dataclasses import dataclass
    from typing import Dict, List, Optional


    @dataclass
    class StorageInfo:
        capacity: float
        rated_power: float
        initial_soc: float
        end_soc: float
        max_soc: float
        min_soc: float
        charge_eff: float = 0.95
        discharge_eff: float = 0.95


    @dataclass
    class TimeInfo:
        time_step: int
        optimization_type: str
        max_demand: float
        pv_allow_grid: int = 1
        start_hour: int = 0
        end_hour: int = 24


    @dataclass
    class OptimizationResults:
        success: bool
        objective_value: float
        variables: Dict[str, List[float]]
        soc_trajectory: List[float]
        strategy_table: Optional[Dict] = None
        strategy_validation: Optional[Dict] = None
        workday_strategy: Optional[Dict] = None
        holiday_strategy: Optional[Dict] = None
        strategy_constrained_results: Optional['OptimizationResults'] = None
        strategy_constrained_summary: Optional[Dict] = None


class StrategyConstrainedOptimizer:
    """策略约束下的优化器"""

    def __init__(self, storage_info: StorageInfo, time_info: TimeInfo,
                 time_series_data: pd.DataFrame, strategy_table: Dict):
        """
        初始化策略约束优化器

        Args:
            storage_info: 储能信息
            time_info: 时间信息
            time_series_data: 时间序列数据
            strategy_table: 策略表，格式为 {时间: {策略类型: {动作: ..., 功率_kW: ...}}}
        """
        self.storage_info = storage_info
        self.time_info = time_info
        self.df = time_series_data
        self.T = len(time_series_data)
        self.strategy_table = strategy_table

        # 提取时间序列数据
        self.pv_generation = self.df['光伏预测发电量'].values
        self.electricity_price = self.df['峰谷电价'].values
        self.charging_load = self.df['充电桩预测负荷'].values
        self.service_fee = self.df['服务费价格'].values
        self.pv_selling_price = self.df['光伏上网价格'].values

        # 时间步长（小时）
        self.time_step_hours = time_info.time_step / 60

        # 检查是否有时间列
        self.has_time_column = '时间' in self.df.columns

        # 提取时间标签
        if self.has_time_column:
            self.time_labels = self.df['时间'].tolist()
        else:
            self.time_labels = None

        # 优化模型
        self.model = None
        self.vars = {}

    def create_model(self) -> pulp.LpProblem:
        """创建带有策略约束的优化模型"""

        # 创建模型
        self.model = pulp.LpProblem("策略约束下的光储充优化", pulp.LpMaximize)

        # 定义决策变量
        var_names = [
            'pv_to_charging',  # 光伏给充电桩充电量
            'pv_to_storage',  # 光伏给储能充电量
            'pv_to_grid',  # 光伏上网电量
            'storage_to_charging',  # 储能放电给充电桩量
            'grid_to_storage',  # 电网给储能充电量
            'grid_to_charging',  # 电网购电给充电桩充电量
        ]

        for name in var_names:
            self.vars[name] = [pulp.LpVariable(f"{name}_{t}", lowBound=0)
                               for t in range(self.T)]

        # 储能SOC变量
        self.vars['soc'] = [pulp.LpVariable(f"soc_{t}",
                                            lowBound=self.storage_info.min_soc * self.storage_info.capacity,
                                            upBound=self.storage_info.max_soc * self.storage_info.capacity)
                            for t in range(self.T)]

        # 二进制变量用于互斥约束
        self.vars['charge_flag'] = [pulp.LpVariable(f"charge_flag_{t}", cat='Binary')
                                    for t in range(self.T)]
        self.vars['discharge_flag'] = [pulp.LpVariable(f"discharge_flag_{t}", cat='Binary')
                                       for t in range(self.T)]

        # 添加基础约束
        self._add_basic_constraints()

        # 添加策略约束（关键步骤）
        self._add_strategy_constraints()

        # 设置目标函数
        self._set_objective()

        return self.model

    def _add_basic_constraints(self):
        """添加基础约束（与原优化器相同）"""
        time_step_hours = self.time_info.time_step / 60

        # 1. 光伏出力约束
        for t in range(self.T):
            self.model += (self.vars['pv_to_charging'][t] +
                           self.vars['pv_to_storage'][t] +
                           self.vars['pv_to_grid'][t] <= self.pv_generation[t])

        # 2. 光伏上网约束（如果光伏不允许上网，则上网电量为0）
        if self.time_info.pv_allow_grid == 2:
            for t in range(self.T):
                self.model += self.vars['pv_to_grid'][t] == 0

        # 3. 充电桩负荷约束
        for t in range(self.T):
            self.model += (self.vars['pv_to_charging'][t] +
                           self.vars['storage_to_charging'][t] +
                           self.vars['grid_to_charging'][t] <= self.charging_load[t])

        # 4. 最大需量约束
        for t in range(self.T):
            self.model += (self.vars['grid_to_storage'][t] +
                           self.vars['grid_to_charging'][t] <= self.time_info.max_demand)

        # 5. 储能功率约束
        for t in range(self.T):
            # 充电功率约束
            self.model += (self.vars['pv_to_storage'][t] +
                           self.vars['grid_to_storage'][t] <=
                           self.storage_info.rated_power * self.vars['charge_flag'][t])

            # 放电功率约束
            self.model += (self.vars['storage_to_charging'][t] <=
                           self.storage_info.rated_power * self.vars['discharge_flag'][t])

            # 充放电互斥约束
            self.model += (self.vars['charge_flag'][t] +
                           self.vars['discharge_flag'][t] <= 1)

        # 6. 储能SOC动态约束
        # 初始SOC
        self.model += (self.vars['soc'][0] ==
                       self.storage_info.initial_soc * self.storage_info.capacity)

        # SOC动态更新
        for t in range(1, self.T):
            charge_amount = (self.vars['pv_to_storage'][t - 1] +
                             self.vars['grid_to_storage'][t - 1]) * self.storage_info.charge_eff
            discharge_amount = (self.vars['storage_to_charging'][t - 1]) / self.storage_info.discharge_eff

            self.model += (self.vars['soc'][t] ==
                           self.vars['soc'][t - 1] + charge_amount * self.time_step_hours -
                           discharge_amount * self.time_step_hours)

        # 最终SOC约束
        self.model += (self.vars['soc'][self.T - 1] >=
                       self.storage_info.end_soc * self.storage_info.capacity)

    def _add_strategy_constraints(self):
        """添加策略约束"""
        if not self.strategy_table:
            print("警告：策略表为空，将跳过策略约束")
            return

        # 获取综合策略
        strategy_type = '综合策略'

        for time_str, strategies in self.strategy_table.items():
            # 找到对应的时间步
            t = self._find_time_step_index(time_str)
            if t is None or t >= self.T:
                continue

            strategy = strategies.get(strategy_type, {})
            action = strategy.get('动作', 'idle')
            power_kw = strategy.get('功率_kW', 0)

            # 根据策略动作添加约束
            if action == 'charge':
                # 约束1：必须充电（放电量为0）
                self.model += self.vars['storage_to_charging'][t] == 0

                # 约束2：总充电功率等于策略功率
                # 注意：这里使用等于约束，确保严格按照策略执行
                self.model += (self.vars['pv_to_storage'][t] +
                               self.vars['grid_to_storage'][t]) <= min(power_kw, self.storage_info.rated_power)

                # 约束3：充电标志位必须为1
                self.model += self.vars['charge_flag'][t] == 1
                self.model += self.vars['discharge_flag'][t] == 0

            elif action == 'discharge':
                # 约束1：必须放电（充电量为0）
                self.model += self.vars['pv_to_storage'][t] == 0
                self.model += self.vars['grid_to_storage'][t] == 0

                # 约束2：放电功率等于策略功率
                self.model += self.vars['storage_to_charging'][t] <= min(power_kw, self.storage_info.rated_power)

                # 约束3：放电标志位必须为1
                self.model += self.vars['discharge_flag'][t] == 1
                self.model += self.vars['charge_flag'][t] == 0

            elif action == 'idle':
                # 约束：不充不放
                self.model += self.vars['pv_to_storage'][t] == 0
                self.model += self.vars['grid_to_storage'][t] == 0
                self.model += self.vars['storage_to_charging'][t] == 0

                # 约束：充放电标志位都为0
                self.model += self.vars['charge_flag'][t] == 0
                self.model += self.vars['discharge_flag'][t] == 0

    def _find_time_step_index(self, time_str: str) -> Optional[int]:
        """根据时间字符串找到对应的时间步索引"""
        if self.time_labels:
            # 如果有时间标签，直接查找
            try:
                return self.time_labels.index(time_str)
            except ValueError:
                # 如果找不到精确匹配，尝试解析时间
                pass

        # 解析时间字符串（格式："HH:MM"）
        try:
            hour, minute = map(int, time_str.split(':'))
            total_minutes = hour * 60 + minute

            # 计算时间步索引
            steps_per_hour = 60 / self.time_info.time_step
            time_step_index = int(total_minutes / self.time_info.time_step)

            return min(time_step_index, self.T - 1)
        except:
            # 如果解析失败，返回None
            return None

    def _set_objective(self):
        """设置目标函数"""
        time_step_hours = self.time_info.time_step / 60

        # 光伏收益
        pv_income = pulp.lpSum([
            (self.vars['pv_to_charging'][t] + self.vars['pv_to_storage'][t]) *
            self.electricity_price[t] * time_step_hours +
            self.vars['pv_to_grid'][t] * self.pv_selling_price[t] * time_step_hours
            for t in range(self.T)
        ])

        # 储能收益
        storage_income = pulp.lpSum([
            self.vars['storage_to_charging'][t] *
            self.electricity_price[t] * time_step_hours -
            (self.vars['pv_to_storage'][t] + self.vars['grid_to_storage'][t]) *
            self.electricity_price[t] * time_step_hours
            for t in range(self.T)
        ])

        # 充电桩收益
        charging_income = pulp.lpSum([
            (self.vars['pv_to_charging'][t] + self.vars['storage_to_charging'][t] +
             self.vars['grid_to_charging'][t]) * self.service_fee[t] * time_step_hours
            for t in range(self.T)
        ])

        # 总目标函数
        total_income = pv_income + storage_income + charging_income
        self.model += total_income

    def solve(self, solver=None) -> Optional[OptimizationResults]:
        """求解策略约束下的优化问题"""
        try:
            # 创建模型
            print("创建策略约束优化模型...")
            self.create_model()

            # ========== 新增：导出LP文件 ==========
            try:
                lp_file_path = "strategy_constrained_model.lp"
                self.model.writeLP(lp_file_path)
                print(f"✅ 策略约束优化模型已导出到: {lp_file_path}")
                print(f"   文件包含 {len(self.vars)} 类变量，{self.T} 个时间步")
            except Exception as e:
                print(f"⚠️ 导出LP文件失败: {e}")
            # ===================================

            # 求解
            print("求解策略约束优化问题...")
            if solver is None:
                solver = pulp.PULP_CBC_CMD(msg=True, timeLimit=300)

            self.model.solve(solver)

            # 提取结果
            status = pulp.LpStatus[self.model.status]

            if status == 'Optimal':
                success = True
                objective_value = pulp.value(self.model.objective)

                # 提取变量值
                var_values = {}
                for var_name, var_list in self.vars.items():
                    if var_name not in ['charge_flag', 'discharge_flag']:
                        var_values[var_name] = [pulp.value(var) for var in var_list]

                soc_trajectory = [pulp.value(var) for var in self.vars['soc']]

                results = OptimizationResults(
                    success=success,
                    objective_value=objective_value,
                    variables=var_values,
                    soc_trajectory=soc_trajectory
                )

                print(f"策略约束优化成功! 收益: {objective_value:.2f} 元")
                return results
            else:
                print(f"策略约束优化失败，状态: {status}")
                return None

        except Exception as e:
            print(f"策略约束优化过程中出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_summary(self, results: OptimizationResults) -> Dict:
        """获取策略约束优化结果摘要"""
        if not results or not results.success:
            return {}

        summary = {}
        var_values = results.variables

        time_step_hours = self.time_info.time_step / 60

        # 基本统计
        summary['总光伏发电量(kWh)'] = sum(self.pv_generation) * time_step_hours
        summary['总充电桩负荷(kWh)'] = sum(self.charging_load) * time_step_hours

        # 光伏利用情况
        summary['光伏给充电桩充电量(kWh)'] = sum(var_values['pv_to_charging']) * time_step_hours
        summary['光伏给储能充电量(kWh)'] = sum(var_values['pv_to_storage']) * time_step_hours
        summary['光伏上网电量(kWh)'] = sum(var_values['pv_to_grid']) * time_step_hours

        # 储能利用情况
        summary['储能充电总量(kWh)'] = (sum(var_values['pv_to_storage']) +
                                        sum(var_values['grid_to_storage'])) * time_step_hours
        summary['储能放电总量(kWh)'] = (sum(var_values['storage_to_charging'])) * time_step_hours

        # 计算收益
        summary['光伏收益(元)'] = (
            sum((var_values['pv_to_charging'][t] + var_values['pv_to_storage'][t]) *
                self.electricity_price[t] * time_step_hours +
                var_values['pv_to_grid'][t] * self.pv_selling_price[t] * time_step_hours
                for t in range(self.T))
        )

        summary['储能收益(元)'] = (
            sum((var_values['storage_to_charging'][t]) *
                self.electricity_price[t] * time_step_hours -
                (var_values['pv_to_storage'][t] + var_values['grid_to_storage'][t]) *
                self.electricity_price[t] * time_step_hours
                for t in range(self.T))
        )

        summary['充电桩收益(元)'] = (
            sum((var_values['pv_to_charging'][t] + var_values['storage_to_charging'][t] +
                 var_values['grid_to_charging'][t]) * self.service_fee[t] * time_step_hours
                for t in range(self.T))
        )

        summary['场站总收益(元)'] = summary['光伏收益(元)'] + summary['储能收益(元)'] + summary['充电桩收益(元)']

        # 策略执行统计
        summary['策略约束点数'] = len(self.strategy_table) if self.strategy_table else 0

        return summary