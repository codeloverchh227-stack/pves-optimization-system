
"""
output_writer.py
光储充优化项目输出模块
将优化结果写入Excel文件，包含时间列
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
from typing import Dict, List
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
        optimization_type: str
        max_demand: float
        start_hour: int = 0
        end_hour: int = 24

    @dataclass
    class OptimizationResults:
        success: bool
        objective_value: float
        variables: Dict[str, List[float]]
        soc_trajectory: List[float]

class OutputWriter:
    def __init__(self, storage_info: StorageInfo, time_info: TimeInfo,
                 time_series_data: pd.DataFrame, results: OptimizationResults):
        self.storage_info = storage_info
        self.time_info = time_info
        self.df_input = time_series_data
        self.results = results
        self.T = len(time_series_data)

        # 检查是否有时间列
        self.has_time_column = '时间' in self.df_input.columns

    def create_detailed_output(self) -> pd.DataFrame:
        """创建详细输出页，包含时间列"""
        if not self.results.success:
            print("优化失败，无法生成详细输出")
            return pd.DataFrame()

        time_step_hours = self.time_info.time_step / 60
        var_values = self.results.variables

        # 创建详细输出DataFrame
        detailed_df = pd.DataFrame()

        # 添加时间列
        if self.has_time_column:
            detailed_df['时间'] = self.df_input['时间']
        else:
            # 生成时间序列
            times = []
            for i in range(self.T):
                hour = i * self.time_info.time_step / 60
                times.append(f"{int(hour):02d}:{int((hour % 1) * 60):02d}")
            detailed_df['时间'] = times

        # 添加输入数据（常量）
        detailed_df['光伏预测发电量(kW)'] = self.df_input['光伏预测发电量']
        detailed_df['峰谷电价(元/kWh)'] = self.df_input['峰谷电价']
        detailed_df['充电桩预测负荷(kW)'] = self.df_input['充电桩预测负荷']
        detailed_df['服务费价格(元/kWh)'] = self.df_input['服务费价格']
        detailed_df['光伏上网价格(元/kWh)'] = self.df_input['光伏上网价格']

        # 添加决策变量
        detailed_df['光伏给充电桩充电量(kW)'] = var_values['pv_to_charging']
        detailed_df['光伏给储能充电量(kW)'] = var_values['pv_to_storage']
        detailed_df['光伏上网电量(kW)'] = var_values['pv_to_grid']
        detailed_df['储能放电给充电桩量(kW)'] = var_values['storage_to_charging']
        detailed_df['电网给储能充电量(kW)'] = var_values['grid_to_storage']
        detailed_df['电网购电给充电桩充电量(kW)'] = var_values['grid_to_charging']

        # 添加SOC（转换为百分比）
        soc_percent = [soc / self.storage_info.capacity * 100
                      for soc in self.results.soc_trajectory]
        detailed_df['储能SOC(%)'] = soc_percent

        # 计算各类指标
        pv_total = detailed_df['光伏预测发电量(kW)'].replace(0, np.nan)
        pv_used = (detailed_df['光伏给充电桩充电量(kW)'] +
                   detailed_df['光伏给储能充电量(kW)'] +
                   detailed_df['光伏上网电量(kW)'])
        detailed_df['光伏利用率(%)'] = (pv_used / pv_total * 100).fillna(0)

        pv_total_used = pv_used.replace(0, np.nan)
        pv_local = (detailed_df['光伏给充电桩充电量(kW)'] +
                    detailed_df['光伏给储能充电量(kW)'])
        detailed_df['光伏本地消纳率(%)'] = (pv_local / pv_total_used * 100).fillna(0)

        detailed_df['储能充电量(kW)'] = (detailed_df['光伏给储能充电量(kW)'] +
                                      detailed_df['电网给储能充电量(kW)'])
        detailed_df['储能放电量(kW)'] = (detailed_df['储能放电给充电桩量(kW)'])

        detailed_df['充电桩电量(kW)'] = (detailed_df['光伏给充电桩充电量(kW)'] +
                                      detailed_df['储能放电给充电桩量(kW)'] +
                                      detailed_df['电网购电给充电桩充电量(kW)'])

        load_demand = detailed_df['充电桩预测负荷(kW)'].replace(0, np.nan)
        detailed_df['负荷满足率(%)'] = (detailed_df['充电桩电量(kW)'] / load_demand * 100).fillna(0)

        # 计算收益（每小时收益）
        detailed_df['光伏收益(元)'] = ((detailed_df['光伏给充电桩充电量(kW)'] +
                                     detailed_df['光伏给储能充电量(kW)']) *
                                     detailed_df['峰谷电价(元/kWh)'] +
                                     detailed_df['光伏上网电量(kW)'] *
                                     detailed_df['光伏上网价格(元/kWh)']) * time_step_hours

        detailed_df['储能收益(元)'] = ((detailed_df['储能放电给充电桩量(kW)']) *
                                     detailed_df['峰谷电价(元/kWh)'] -
                                     (detailed_df['光伏给储能充电量(kW)'] +
                                      detailed_df['电网给储能充电量(kW)']) *
                                     detailed_df['峰谷电价(元/kWh)']) * time_step_hours

        detailed_df['充电桩收益(元)'] = (detailed_df['充电桩电量(kW)'] *
                                      detailed_df['服务费价格(元/kWh)']) * time_step_hours

        detailed_df['场站总收益(元)'] = (detailed_df['光伏收益(元)'] +
                                      detailed_df['储能收益(元)'] +
                                      detailed_df['充电桩收益(元)'])

        return detailed_df

    def create_daily_output(self, detailed_df: pd.DataFrame) -> pd.DataFrame:
        """创建按日输出页"""
        if detailed_df.empty:
            return pd.DataFrame()

        # 获取时间步长小时数
        time_step_hours = self.time_info.time_step / 60

        # 如果有时间列且包含日期信息，按日期分组
        if self.has_time_column and ' ' in str(detailed_df['时间'].iloc[0]):
            # 提取日期部分
            detailed_df['日期'] = detailed_df['时间'].str.split(' ').str[0]

            # 按日期分组汇总
            daily_summary = []
            for date, group in detailed_df.groupby('日期'):
                daily_row = {'日期': date}

                # 汇总各个指标
                for col in group.columns:
                    if '(kW)' in col or '(元)' in col or '量(kW)' in col or 'SOC(%)' in col:
                        if 'SOC(%)' in col:
                            daily_row[f'平均{col}'] = group[col].mean()
                        else:
                            # 对于功率指标，需要乘以时间步长转换为能量
                            if '(kW)' in col:
                                daily_row[f'{col.replace("(kW)", "(kWh)")}'] = group[col].sum() * time_step_hours
                            else:
                                daily_row[f'{col}'] = group[col].sum()

                # 计算等效循环次数 - 修正：使用kWh而不是kW
                if '储能充电量(kWh)' in daily_row and '储能放电量(kWh)' in daily_row:
                    total_charge = daily_row['储能充电量(kWh)']
                    total_discharge = daily_row['储能放电量(kWh)']
                    daily_equivalent_cycles = (total_charge + total_discharge) / (2 * self.storage_info.capacity)
                    daily_row['储能等效循环次数'] = daily_equivalent_cycles

                daily_summary.append(daily_row)

            daily_df = pd.DataFrame(daily_summary)
        else:
            # 没有日期信息，创建一个汇总行
            daily_summary = {}

            # 计算每日总量 - 修正：乘以时间步长
            for col in detailed_df.columns:
                if '(kW)' in col or '(元)' in col or '量(kW)' in col:
                    if '(kW)' in col:
                        # 功率指标转换为能量
                        daily_summary[col.replace('(kW)', '(kWh)')] = [detailed_df[col].sum() * time_step_hours]
                    else:
                        daily_summary[col] = [detailed_df[col].sum()]

            # 计算等效循环次数 - 修正：使用kWh而不是kW
            if '储能充电量(kWh)' in daily_summary:
                total_charge_energy = daily_summary['储能充电量(kWh)'][0]
                total_discharge_energy = daily_summary['储能放电量(kWh)'][0]
                daily_equivalent_cycles = (total_charge_energy + total_discharge_energy) / (
                            2 * self.storage_info.capacity)

                daily_summary['储能等效循环次数'] = [daily_equivalent_cycles]
                daily_summary['日期'] = [datetime.now().strftime('%Y-%m-%d')]

            daily_df = pd.DataFrame(daily_summary)

        return daily_df

    def create_total_output(self, detailed_df: pd.DataFrame) -> pd.DataFrame:
        """创建总日常输出页"""
        if detailed_df.empty:
            return pd.DataFrame()

        # 获取时间步长小时数
        time_step_hours = self.time_info.time_step / 60

        # 计算总量
        total_summary = {}

        # 汇总所有指标 - 修正：乘以时间步长
        for col in detailed_df.columns:
            if '(kW)' in col or '(元)' in col or '量(kW)' in col:
                if '(kW)' in col:
                    # 功率指标转换为能量
                    total_summary[col.replace('(kW)', '(kWh)')] = [detailed_df[col].sum() * time_step_hours]
                else:
                    total_summary[col] = [detailed_df[col].sum()]

        # 计算总等效循环次数 - 修正：使用kWh而不是kW
        if '储能充电量(kWh)' in total_summary:
            total_charge_energy = total_summary['储能充电量(kWh)'][0]
            total_discharge_energy = total_summary['储能放电量(kWh)'][0]
            total_equivalent_cycles = (total_charge_energy + total_discharge_energy) / (2 * self.storage_info.capacity)

            total_summary['储能等效循环次数'] = [total_equivalent_cycles]

        # 如果有多天数据，计算日平均等效循环次数
        num_days = self.T * self.time_info.time_step / 60 / 24
        if '储能等效循环次数' in total_summary:
            total_summary['日等效循环次数'] = [total_summary['储能等效循环次数'][0] / max(num_days, 1)]

        total_df = pd.DataFrame(total_summary)
        total_df.insert(0, '优化周期', f"总天数: {num_days:.1f}")

        return total_df

    def _write_system_info(self, writer):
        """写入系统信息页"""
        system_info = {
            '参数名称': [
                '储能容量(kWh)', '额定功率(kW)', '初始SOC(%)',
                '结束时刻SOC(%)', '最大SOC(%)', '最小SOC(%)',
                '充电效率', '放电效率', '时间步长(分钟)',
                '优化类型', '最大需量(kW)', '光伏是否上网',
                '总时间步数'
            ],
            '参数值': [
                self.storage_info.capacity,
                self.storage_info.rated_power,
                self.storage_info.initial_soc * 100,
                self.storage_info.end_soc * 100,
                self.storage_info.max_soc * 100,
                self.storage_info.min_soc * 100,
                self.storage_info.charge_eff,
                self.storage_info.discharge_eff,
                self.time_info.time_step,
                self.time_info.optimization_type,
                self.time_info.max_demand,
                '允许上网' if self.time_info.pv_allow_grid == 1 else '不允许上网',
                self.T
            ]
        }

        system_df = pd.DataFrame(system_info)
        system_df.to_excel(writer, sheet_name='系统信息', index=False)

    def _write_optimization_summary(self, writer, detailed_df: pd.DataFrame):
        """写入优化结果摘要页"""
        if detailed_df.empty:
            return

        # 获取时间步长小时数
        time_step_hours = self.time_info.time_step / 60

        # 计算摘要统计
        summary_stats = {
            '指标': [
                '总光伏发电量(kWh)', '总充电桩负荷(kWh)',
                '光伏利用率(%)', '光伏本地消纳率(%)',
                '负荷满足率(%)', '储能等效循环次数',
                '总光伏收益(元)', '总储能收益(元)',
                '总充电桩收益(元)', '场站总收益(元)'
            ],
            '数值': [
                detailed_df['光伏预测发电量(kW)'].sum() * time_step_hours,  # 修正：乘以时间步长
                detailed_df['充电桩预测负荷(kW)'].sum() * time_step_hours,  # 修正：乘以时间步长
                detailed_df['光伏利用率(%)'].mean(),
                detailed_df['光伏本地消纳率(%)'].mean(),
                detailed_df['负荷满足率(%)'].mean(),
                (detailed_df['储能充电量(kW)'].sum() * time_step_hours +  # 修正：乘以时间步长
                 detailed_df['储能放电量(kW)'].sum() * time_step_hours) /  # 修正：乘以时间步长
                (2 * self.storage_info.capacity),
                detailed_df['光伏收益(元)'].sum(),
                detailed_df['储能收益(元)'].sum(),
                detailed_df['充电桩收益(元)'].sum(),
                detailed_df['场站总收益(元)'].sum()
            ]
        }

        summary_df = pd.DataFrame(summary_stats)
        summary_df.to_excel(writer, sheet_name='优化摘要', index=False)

    def write_to_excel(self, output_path: str):
        """将结果写入Excel文件"""
        try:
            # 创建输出目录
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # 写入详细输出
                detailed_df = self.create_detailed_output()
                if not detailed_df.empty:
                    detailed_df.to_excel(writer, sheet_name='详细输出', index=False)
                    print(f"详细输出: {len(detailed_df)} 行数据")

                # 写入按日输出
                daily_df = self.create_daily_output(detailed_df)
                if not daily_df.empty:
                    daily_df.to_excel(writer, sheet_name='按日输出', index=False)
                    print(f"按日输出: {len(daily_df)} 行数据")

                # 写入总日常输出
                total_df = self.create_total_output(detailed_df)
                if not total_df.empty:
                    total_df.to_excel(writer, sheet_name='总日常输出', index=False)
                    print(f"总日常输出: {len(total_df)} 行数据")

                # 添加系统信息页
                self._write_system_info(writer)

                # 添加优化结果摘要页
                self._write_optimization_summary(writer, detailed_df)

            print(f"结果已保存到: {output_path}")

        except Exception as e:
            print(f"写入Excel文件时出错: {e}")
            import traceback
            traceback.print_exc()
            raise
