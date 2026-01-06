"""
optimizer.py
光储充优化项目优化模块
使用线性规划进行多时段优化，支持整体优化和按日优化
"""
# 在optimizer.py开头添加导入
try:
    from strategy_extractor import StrategyExtractor
except ImportError:
    StrategyExtractor = None
    print("警告: 无法导入StrategyExtractor，策略提取功能将不可用")

import pulp
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')

# 导入基础数据结构
try:
    from base_models import StorageInfo, TimeInfo, OptimizationResults
except ImportError:
    # 如果base_models.py不存在，内联定义
    from dataclasses import dataclass
    from typing import Dict, List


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
        optimization_type: str  # 'total' 或 'daily'
        max_demand: float
        start_hour: int = 0
        end_hour: int = 24


    @dataclass
    class OptimizationResults:
        success: bool
        objective_value: float
        variables: Dict[str, List[float]]
        soc_trajectory: List[float]


class Optimizer:
    def __init__(self, storage_info: StorageInfo, time_info: TimeInfo,
                 time_series_data: pd.DataFrame):
        self.storage_info = storage_info
        self.time_info = time_info
        self.df = time_series_data
        self.T = len(time_series_data)  # 时间步数

        # 检查是否有时间列
        self.has_time_column = '时间' in self.df.columns

        # 提取时间序列数据
        self.pv_generation = self.df['光伏预测发电量'].values  # kW
        self.electricity_price = self.df['峰谷电价'].values  # 元/kWh
        self.charging_load = self.df['充电桩预测负荷'].values  # kW
        self.service_fee = self.df['服务费价格'].values  # 元/kWh
        self.pv_selling_price = self.df['光伏上网价格'].values  # 元/kWh

        # 如果有时间列，提取时间信息
        if self.has_time_column:
            self.time_labels = self.df['时间'].tolist()
            # 解析时间，提取日期信息
            self._extract_daily_info()
        else:
            self.time_labels = None
            self.daily_boundaries = None
            self.daily_indices = None

        # 优化模型
        self.model = None
        self.results = None
        self.vars = {}
        self.all_results = []  # 存储所有天的结果

    def _extract_daily_info(self):
        """从时间列提取每天的分界点"""
        # 假设时间格式为 "HH:MM" 或 "YYYY-MM-DD HH:MM"
        times = self.df['时间'].tolist()

        # 尝试判断时间格式
        if ' ' in times[0]:  # 有日期信息
            # 提取日期部分
            dates = [t.split(' ')[0] for t in times]
            # 找到日期变化的位置
            changes = []
            current_date = dates[0]
            for i, date in enumerate(dates):
                if date != current_date:
                    changes.append(i)
                    current_date = date
            changes.append(len(times))  # 添加最后一天结束位置

            self.daily_boundaries = changes
            self.num_days = len(changes)

            # 计算每天的开始和结束索引
            self.daily_indices = []
            start_idx = 0
            for end_idx in changes:
                self.daily_indices.append((start_idx, end_idx))
                start_idx = end_idx
        else:
            # 只有时间信息，按固定步长分割
            steps_per_day = 24 * 60 // self.time_info.time_step
            self.num_days = len(times) // steps_per_day

            self.daily_indices = []
            for day in range(self.num_days):
                start_idx = day * steps_per_day
                end_idx = min((day + 1) * steps_per_day, len(times))
                self.daily_indices.append((start_idx, end_idx))

            # 如果有剩余数据，添加到最后一天
            if len(times) % steps_per_day != 0 and self.num_days > 0:
                self.daily_indices[-1] = (self.daily_indices[-1][0], len(times))

    def create_model_for_period(self, start_idx: int, end_idx: int, initial_soc: float):
        """为指定时间段创建优化模型"""
        T_period = end_idx - start_idx

        # 创建模型
        model = pulp.LpProblem(f"光储充优化_时段_{start_idx}_{end_idx}", pulp.LpMaximize)
        vars = {}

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
            vars[name] = [pulp.LpVariable(f"{name}_{t}", lowBound=0)
                          for t in range(T_period)]

        # 储能SOC变量
        vars['soc'] = [pulp.LpVariable(f"soc_{t}",
                                       lowBound=self.storage_info.min_soc * self.storage_info.capacity,
                                       upBound=self.storage_info.max_soc * self.storage_info.capacity)
                       for t in range(T_period)]

        # 二进制变量用于互斥约束
        vars['charge_flag'] = [pulp.LpVariable(f"charge_flag_{t}", cat='Binary')
                               for t in range(T_period)]
        vars['discharge_flag'] = [pulp.LpVariable(f"discharge_flag_{t}", cat='Binary')
                                  for t in range(T_period)]

        time_step_hours = self.time_info.time_step / 60  # 转换为小时

        # 1. 光伏出力约束
        for t in range(T_period):
            model += (vars['pv_to_charging'][t] +
                      vars['pv_to_storage'][t] +
                      vars['pv_to_grid'][t] <= self.pv_generation[start_idx + t])

        # 2. 充电桩负荷约束
        for t in range(T_period):
            model += (vars['pv_to_charging'][t] +
                      vars['storage_to_charging'][t] +
                      vars['grid_to_charging'][t] <= self.charging_load[start_idx + t])

        # 3. 最大需量约束
        for t in range(T_period):
            model += (vars['grid_to_storage'][t] +
                      vars['grid_to_charging'][t] <= self.time_info.max_demand)

        # 4. 储能功率约束
        for t in range(T_period):
            # 充电功率约束
            model += (vars['pv_to_storage'][t] +
                      vars['grid_to_storage'][t] <=
                      self.storage_info.rated_power * vars['charge_flag'][t])

            # 放电功率约束
            model += (vars['storage_to_charging'][t] <=
                      self.storage_info.rated_power * vars['discharge_flag'][t])

            # 充放电互斥约束
            model += (vars['charge_flag'][t] +
                      vars['discharge_flag'][t] <= 1)

        # 5. 储能SOC动态约束
        # 初始SOC
        model += (vars['soc'][0] == initial_soc * self.storage_info.capacity)

        # SOC动态更新
        for t in range(1, T_period):
            charge_amount = (vars['pv_to_storage'][t - 1] +
                             vars['grid_to_storage'][t - 1]) * self.storage_info.charge_eff
            discharge_amount = (vars['storage_to_charging'][t - 1]) / self.storage_info.discharge_eff

            model += (vars['soc'][t] ==
                      vars['soc'][t - 1] + charge_amount * time_step_hours -
                      discharge_amount * time_step_hours)

        # 如果是最后一天，设置最终SOC约束
        if end_idx == self.T:
            model += (vars['soc'][T_period - 1] >=
                      self.storage_info.end_soc * self.storage_info.capacity)

        # 6. 光伏上网约束（如果光伏不允许上网，则上网电量为0）
        if self.time_info.pv_allow_grid == 2:  # 2表示不允许上网
            for t in range(T_period):
                model += vars['pv_to_grid'][t] == 0

        # 设置目标函数
        # 光伏收益
        pv_income = pulp.lpSum([
            (vars['pv_to_charging'][t] + vars['pv_to_storage'][t]) *
            self.electricity_price[start_idx + t] * time_step_hours +
            vars['pv_to_grid'][t] * self.pv_selling_price[start_idx + t] * time_step_hours
            for t in range(T_period)
        ])

        # 储能收益
        storage_income = pulp.lpSum([
            vars['storage_to_charging'][t] *
            self.electricity_price[start_idx + t] * time_step_hours -
            (vars['pv_to_storage'][t] + vars['grid_to_storage'][t]) *
            self.electricity_price[start_idx + t] * time_step_hours
            for t in range(T_period)
        ])

        # 充电桩收益
        charging_income = pulp.lpSum([
            (vars['pv_to_charging'][t] + vars['storage_to_charging'][t] +
             vars['grid_to_charging'][t]) * self.service_fee[start_idx + t] * time_step_hours
            for t in range(T_period)
        ])

        # 总目标函数
        total_income = pv_income + storage_income + charging_income
        model += total_income

        return model, vars, time_step_hours, T_period

    def solve_daily_optimization(self):
        """按日进行优化"""
        print(f"开始按日优化，共检测到 {len(self.daily_indices)} 天")

        all_results = []
        current_soc = self.storage_info.initial_soc
        total_objective = 0

        for day_idx, (start_idx, end_idx) in enumerate(self.daily_indices):
            print(f"正在优化第 {day_idx + 1} 天 (时间步 {start_idx} 到 {end_idx - 1})...")

            # 创建并求解当天的优化问题
            model, vars, time_step_hours, T_period = self.create_model_for_period(
                start_idx, end_idx, current_soc
            )

            # 求解
            solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=30)
            model.solve(solver)

            status = pulp.LpStatus[model.status]

            if status == 'Optimal':
                # 提取结果
                var_values = {}
                for var_name, var_list in vars.items():
                    if var_name not in ['charge_flag', 'discharge_flag']:
                        var_values[var_name] = [pulp.value(var) for var in var_list]

                soc_trajectory = [pulp.value(var) for var in vars['soc']]
                day_objective = pulp.value(model.objective)
                total_objective += day_objective

                # 更新SOC为当天结束时的SOC（用于下一天的初始SOC）
                current_soc = soc_trajectory[-1] / self.storage_info.capacity

                # 保存当天的结果
                day_result = {
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'objective': day_objective,
                    'variables': var_values,
                    'soc_trajectory': soc_trajectory
                }
                all_results.append(day_result)

                print(f"  第 {day_idx + 1} 天优化完成，收益: {day_objective:.2f} 元")
            else:
                print(f"  第 {day_idx + 1} 天优化失败，状态: {status}")
                return OptimizationResults(
                    success=False,
                    objective_value=0,
                    variables={},
                    soc_trajectory=[]
                )

        # 合并所有天的结果
        merged_variables = {}
        merged_soc = []

        # 初始化变量列表
        var_names = ['pv_to_charging', 'pv_to_storage', 'pv_to_grid',
                     'storage_to_charging', 'grid_to_storage', 'grid_to_charging']

        for name in var_names:
            merged_variables[name] = []

        # 按顺序合并每天的结果
        for day_result in all_results:
            for name in var_names:
                merged_variables[name].extend(day_result['variables'][name])
            merged_soc.extend(day_result['soc_trajectory'])

        # 添加soc到variables中
        merged_variables['soc'] = merged_soc

        self.all_results = all_results
        self.results = OptimizationResults(
            success=True,
            objective_value=total_objective,
            variables=merged_variables,
            soc_trajectory=merged_soc
        )

        return self.results

    ##使用热启动进行全局优化
    def solve_total_optimization(self):
        """使用按日求解结果作为热启动的整体优化"""
        print("开始使用热启动的整体优化...")

        # 1. 首先进行按日求解，获取初始解
        print("第一步：进行按日求解获取初始解...")
        if not hasattr(self, 'all_results') or not self.all_results:
            if self.has_time_column:
                self.solve_daily_optimization()
            # else:
            # 如果没有时间列，使用随机初始解
            # print("警告：没有时间列，无法使用按日求解作为热启动")
            # return self.solve_total_optimization()

        # 2. 创建整体优化模型
        self.model = pulp.LpProblem("光储充整体优化_热启动", pulp.LpMaximize)

        # 定义决策变量（与之前相同）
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

        # 二进制变量
        self.vars['charge_flag'] = [pulp.LpVariable(f"charge_flag_{t}", cat='Binary')
                                    for t in range(self.T)]
        self.vars['discharge_flag'] = [pulp.LpVariable(f"discharge_flag_{t}", cat='Binary')
                                       for t in range(self.T)]

        # 3. 设置初始解（热启动）
        print("第二步：设置初始解...")
        initial_solution = {}

        # 从按日求解结果中提取初始值
        if self.all_results:
            # 合并每天的变量值
            for name in var_names:
                initial_values = []
                for day_result in self.all_results:
                    initial_values.extend(
                        day_result['variables'].get(name, [0] * len(day_result['variables']['pv_to_charging'])))
                initial_solution[name] = initial_values[:self.T]

            # SOC初始值
            soc_initial = []
            for day_result in self.all_results:
                soc_initial.extend(day_result['soc_trajectory'])
            initial_solution['soc'] = soc_initial[:self.T]

            # 根据充放电功率设置二进制变量初始值
            charge_flag_initial = []
            discharge_flag_initial = []
            for t in range(self.T):
                # 如果有充电功率，charge_flag=1
                charge_power = 0
                if 'pv_to_storage' in initial_solution:
                    charge_power += initial_solution['pv_to_storage'][t]
                if 'grid_to_storage' in initial_solution:
                    charge_power += initial_solution['grid_to_storage'][t]

                # 如果有放电功率，discharge_flag=1
                discharge_power = 0
                if 'storage_to_charging' in initial_solution:
                    discharge_power += initial_solution['storage_to_charging'][t]

                charge_flag_initial.append(1 if charge_power > 1e-3 else 0)
                discharge_flag_initial.append(1 if discharge_power > 1e-3 else 0)

            initial_solution['charge_flag'] = charge_flag_initial
            initial_solution['discharge_flag'] = discharge_flag_initial

            # 应用初始解
            for var_name, var_list in self.vars.items():
                if var_name in initial_solution:
                    for t, var in enumerate(var_list):
                        if t < len(initial_solution[var_name]):
                            var.setInitialValue(initial_solution[var_name][t])

        # 4. 添加约束和目标函数
        self.add_constraints()
        self.set_objective()

        # 5. 使用更激进的求解器设置
        solver = pulp.PULP_CBC_CMD(
            msg=True,
            timeLimit=600,  # 增加到10分钟
            gapRel=0.005,  # 更小的间隙0.5%
            gapAbs=5,  # 更小的绝对间隙
            threads=4,
            maxNodes=50000,  # 更多的节点
            presolve=True,
            cuts=True,
            strong=True,
            warmStart=True,  # 启用热启动
        )

        # 6. 求解
        self.model.solve(solver)

        # 7. 提取结果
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

            self.results = OptimizationResults(
                success=success,
                objective_value=objective_value,
                variables=var_values,
                soc_trajectory=soc_trajectory
            )

            print(f"热启动优化成功! 总收益: {objective_value:.2f} 元")
            print(f"相比按日求解改进: {objective_value - sum([r['objective'] for r in self.all_results]):.2f} 元")
        else:
            print(f"热启动优化失败，状态: {status}")
            # 如果失败，返回按日求解的结果
            if self.all_results:
                print("使用按日求解的结果作为最终结果")
                return self.results  # 之前按日求解的结果
            else:
                self.results = OptimizationResults(
                    success=False,
                    objective_value=0,
                    variables={},
                    soc_trajectory=[]
                )

        return self.results

    # def solve_total_optimization(self):
    #     """整体优化"""
    #     print("开始整体优化...")
    #
    #     # 创建模型
    #     self.model = pulp.LpProblem("光储充整体优化", pulp.LpMaximize)
    #
    #     # 定义决策变量
    #     var_names = [
    #         'pv_to_charging',    # 光伏给充电桩充电量
    #         'pv_to_storage',     # 光伏给储能充电量
    #         'pv_to_grid',        # 光伏上网电量
    #         'storage_to_charging',  # 储能放电给充电桩量
    #         'grid_to_storage',   # 电网给储能充电量
    #         'grid_to_charging',  # 电网购电给充电桩充电量
    #     ]
    #
    #     for name in var_names:
    #         self.vars[name] = [pulp.LpVariable(f"{name}_{t}", lowBound=0)
    #                           for t in range(self.T)]
    #
    #     # 储能SOC变量
    #     self.vars['soc'] = [pulp.LpVariable(f"soc_{t}",
    #                                       lowBound=self.storage_info.min_soc * self.storage_info.capacity,
    #                                       upBound=self.storage_info.max_soc * self.storage_info.capacity)
    #                        for t in range(self.T)]
    #
    #     # 二进制变量用于互斥约束
    #     self.vars['charge_flag'] = [pulp.LpVariable(f"charge_flag_{t}", cat='Binary')
    #                                for t in range(self.T)]
    #     self.vars['discharge_flag'] = [pulp.LpVariable(f"discharge_flag_{t}", cat='Binary')
    #                                   for t in range(self.T)]
    #
    #     self.add_constraints()
    #     self.set_objective()
    #
    #     # 求解
    #     # 增强求解器设置
    #     solver = pulp.PULP_CBC_CMD(
    #         msg=True,  # 显示求解过程
    #         timeLimit=300,  # 增加到5分钟
    #         gapRel=0.01,  # 相对间隙1%（默认5%）
    #         gapAbs=10,  # 绝对间隙10元
    #         threads=4,  # 使用多线程
    #         maxNodes=20000,  # 增加节点限制
    #         presolve=True,  # 启用预处理
    #         cuts=True,  # 启用割平面
    #         strong=True,  # 强分支
    #     )
    #
    #     # solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=60)
    #     self.model.solve(solver)
    #
    #     # 提取结果
    #     status = pulp.LpStatus[self.model.status]
    #
    #     if status == 'Optimal':
    #         success = True
    #         objective_value = pulp.value(self.model.objective)
    #
    #         # 提取变量值
    #         var_values = {}
    #         for var_name, var_list in self.vars.items():
    #             if var_name not in ['charge_flag', 'discharge_flag']:
    #                 var_values[var_name] = [pulp.value(var) for var in var_list]
    #
    #         # 计算SOC轨迹
    #         soc_trajectory = [pulp.value(var) for var in self.vars['soc']]
    #
    #         self.results = OptimizationResults(
    #             success=success,
    #             objective_value=objective_value,
    #             variables=var_values,
    #             soc_trajectory=soc_trajectory
    #         )
    #
    #         print(f"整体优化成功! 总收益: {objective_value:.2f} 元")
    #     else:
    #         print(f"整体优化失败，状态: {status}")
    #         self.results = OptimizationResults(
    #             success=False,
    #             objective_value=0,
    #             variables={},
    #             soc_trajectory=[]
    #         )
    #
    #     return self.results

    def add_constraints(self):
        """添加约束条件（用于整体优化）"""
        time_step_hours = self.time_info.time_step / 60

        # 1. 光伏出力约束
        for t in range(self.T):
            self.model += (self.vars['pv_to_charging'][t] +
                           self.vars['pv_to_storage'][t] +
                           self.vars['pv_to_grid'][t] <= self.pv_generation[t])

        # 2. 光伏上网约束（如果光伏不允许上网，则上网电量为0）
        if self.time_info.pv_allow_grid == 2:  # 2表示不允许上网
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
                           self.vars['soc'][t - 1] + charge_amount * time_step_hours -
                           discharge_amount * time_step_hours)

        # 最终SOC约束
        self.model += (self.vars['soc'][self.T - 1] >=
                       self.storage_info.end_soc * self.storage_info.capacity)

    def set_objective(self):
        """设置目标函数（用于整体优化）"""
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

    def solve(self, solver=None) -> OptimizationResults:
        """求解优化问题，根据优化类型选择不同的优化方式"""
        try:
            if self.time_info.optimization_type == 'daily':
                # 按日优化
                if self.has_time_column:
                    results = self.solve_daily_optimization()
                else:
                    print("警告: 没有时间列，无法进行按日优化，将进行整体优化")
                    return self.solve_total_optimization()
            else:
                # 整体优化
                results = self.solve_total_optimization()

            # 新增：提取并验证策略（仅当按日优化且有多天数据时）
            if results.success and self.time_info.optimization_type == 'daily' and \
                    hasattr(self, 'all_results') and len(self.all_results) > 1:

                if StrategyExtractor is not None:
                    # 使用策略提取器
                    extractor = StrategyExtractor(
                        self.storage_info,
                        self.time_info,
                        self.df,
                        self.all_results
                    )

                    strategy_results = extractor.extract_strategy()

                    # 更新优化结果
                    results.strategy_table = strategy_results.get('strategy_table')
                    results.strategy_validation = strategy_results.get('validation')
                    results.workday_strategy = strategy_results.get('workday_strategy')
                    results.holiday_strategy = strategy_results.get('holiday_strategy')

                    # 显示摘要
                    summary = strategy_results.get('summary', {})
                    if summary:
                        print(f"\n策略提取完成:")
                        print(f"  充电时段: {summary.get('充电时段数', 0)}个")
                        print(f"  放电时段: {summary.get('放电时段数', 0)}个")
                        print(f"  收益达成率: {summary.get('收益达成率', 0):.1f}%")
                else:
                    print("策略提取器不可用，跳过策略提取")

            return results

        except Exception as e:
            print(f"求解过程中出错: {e}")
            import traceback
            traceback.print_exc()
            raise

    def get_summary(self) -> Dict:
        """获取优化结果摘要"""
        if not self.results or not self.results.success:
            return {}

        summary = {}
        var_values = self.results.variables

        # 计算各类总量
        time_step_hours = self.time_info.time_step / 60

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

        # 充电桩供电情况
        summary['充电桩总供电量(kWh)'] = (sum(var_values['pv_to_charging']) +
                                          sum(var_values['storage_to_charging']) +
                                          sum(var_values['grid_to_charging'])) * time_step_hours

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

        # 计算效率指标
        pv_total_used = summary['光伏给充电桩充电量(kWh)'] + summary['光伏给储能充电量(kWh)'] + summary[
            '光伏上网电量(kWh)']
        summary['光伏利用率(%)'] = pv_total_used / summary['总光伏发电量(kWh)'] * 100 if summary[
                                                                                             '总光伏发电量(kWh)'] > 0 else 0

        pv_local_usage = summary['光伏给充电桩充电量(kWh)'] + summary['光伏给储能充电量(kWh)']
        summary['光伏本地消纳率(%)'] = pv_local_usage / pv_total_used * 100 if pv_total_used > 0 else 0

        summary['负荷满足率(%)'] = summary['充电桩总供电量(kWh)'] / summary['总充电桩负荷(kWh)'] * 100 if summary[
                                                                                                              '总充电桩负荷(kWh)'] > 0 else 0

        # 计算等效循环次数
        total_energy_throughput = summary['储能充电总量(kWh)'] + summary['储能放电总量(kWh)']
        summary['储能等效循环次数'] = total_energy_throughput / (2 * self.storage_info.capacity)

        # 如果是按日优化，添加每天的收益信息
        if self.time_info.optimization_type == 'daily' and hasattr(self, 'all_results'):
            for day_idx, day_result in enumerate(self.all_results):
                summary[f'第{day_idx + 1}天收益(元)'] = day_result['objective']

        # 新增：光伏上网设置信息
        summary['光伏上网设置'] = '允许上网' if self.time_info.pv_allow_grid == 1 else '不允许上网'

        # 如果光伏不允许上网，计算因此减少的收益
        if self.time_info.pv_allow_grid == 2:
            # 计算每个时间段光伏的弃电量（因为不能上网而被浪费的光伏发电）
            time_step_hours = self.time_info.time_step / 60
            wasted_pv_generation = 0

            for t in range(self.T):
                # 实际被利用的光伏（给充电桩+给储能）
                pv_used = var_values['pv_to_charging'][t] + var_values['pv_to_storage'][t]
                # 剩余的可用光伏发电（如果允许上网的话）
                available_pv = max(0, self.pv_generation[t] - pv_used)
                # 这些剩余的光伏如果允许上网，可以获得的收益
                wasted_pv_generation += available_pv * self.pv_selling_price[t] * time_step_hours

            summary['光伏上网限制减少收益(元)'] = wasted_pv_generation

        return summary