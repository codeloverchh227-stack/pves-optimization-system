
"""
input_reader.py
光储充优化项目输入模块
读取Excel表格数据，支持时间列
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')

# 导入基础数据结构
try:
    from base_models import StorageInfo, TimeInfo
except ImportError:
    # 如果base_models.py不存在，内联定义
    from dataclasses import dataclass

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

class InputReader:
    def __init__(self, file_path: str = None):
        self.file_path = file_path
        self.storage_info = None
        self.time_info = None
        self.time_series_data = None

    def create_sample_data(self) -> Tuple[StorageInfo, TimeInfo, pd.DataFrame]:
        """创建示例数据，包含时间列"""
        print("正在创建示例数据...")

        # 储能信息
        self.storage_info = StorageInfo(
            capacity=1000,      # 1MWh
            rated_power=500,    # 500kW
            initial_soc=0.5,    # 50%
            end_soc=0.5,        # 50%
            max_soc=0.9,        # 90%
            min_soc=0.1,        # 10%
            charge_eff=0.95,
            discharge_eff=0.95
        )

        # 时间信息
        self.time_info = TimeInfo(
            time_step=15,           # 15分钟
            optimization_type='daily',  # 默认按日优化
            max_demand=800          # 800kW
        )

        # 创建时间序列数据（24小时，15分钟间隔，共96个时间点）
        time_steps = 96
        time_series = []

        for i in range(time_steps):
            hour = i / 4  # 转换为小时（每15分钟一个点）

            # 光伏发电量（白天高，夜晚为0）
            if 6 <= hour <= 18:
                # 白天光伏曲线：类似正弦波
                pv_gen = 300 + 200 * np.sin((hour - 6) / 12 * np.pi)
                pv_gen = max(pv_gen, 0)
            else:
                pv_gen = 0

            # 峰谷电价（峰：8-12, 17-21）
            if (8 <= hour <= 12) or (17 <= hour <= 21):
                price = 1.2  # 峰时电价
            else:
                price = 0.4  # 谷时电价

            # 充电桩负荷（早晚高峰）
            if (8 <= hour <= 10) or (18 <= hour <= 20):
                load = 400  # 高峰时段
            elif (22 <= hour <= 24) or (0 <= hour <= 6):
                load = 100  # 低谷时段
            else:
                load = 200  # 平时段

            # 服务费价格（固定）
            service_fee = 0.5

            # 光伏上网价格（固定）
            pv_sell_price = 0.3

            time_series.append({
                '时间': f"{int(hour):02d}:{int((hour % 1) * 60):02d}",
                '光伏预测发电量': round(pv_gen, 2),
                '峰谷电价': round(price, 2),
                '充电桩预测负荷': round(load, 2),
                '服务费价格': round(service_fee, 2),
                '光伏上网价格': round(pv_sell_price, 2)
            })

        self.time_series_data = pd.DataFrame(time_series)
        return self.storage_info, self.time_info, self.time_series_data

    def read_from_excel(self) -> Tuple[StorageInfo, TimeInfo, pd.DataFrame]:
        """从Excel读取数据，处理时间列"""
        try:
            if not os.path.exists(self.file_path):
                print(f"文件不存在: {self.file_path}")
                return self.create_sample_data()

            # 读取第一页 - 储能基本信息
            df_storage = pd.read_excel(self.file_path, sheet_name=0, header=None)

            # 解析储能信息
            storage_dict = {}
            for idx, row in df_storage.iterrows():
                if pd.notna(row[0]) and pd.notna(row[1]):
                    storage_dict[str(row[0]).strip()] = row[1]

            # 解析时间信息
            time_dict = {}
            for idx, row in df_storage.iterrows():
                if pd.notna(row[2]) and pd.notna(row[3]):
                    time_dict[str(row[2]).strip()] = row[3]

            # 创建StorageInfo对象
            self.storage_info = StorageInfo(
                capacity=float(storage_dict.get('储能容量', 1000)),
                rated_power=float(storage_dict.get('额定功率', 500)),
                initial_soc=float(storage_dict.get('初始容量', 50)) / 100,
                end_soc=float(storage_dict.get('优化结束容量', 50)) / 100,
                max_soc=float(storage_dict.get('最大SOC', 90)) / 100,
                min_soc=float(storage_dict.get('最小SOC', 10)) / 100,
                charge_eff=0.95,
                discharge_eff=0.95
            )

            # 创建TimeInfo对象
            self.time_info = TimeInfo(
                time_step=int(time_dict.get('测试步长', 15)),
                optimization_type=str(time_dict.get('单日优化还是全部优化', 'daily')).lower(),
                max_demand=float(time_dict.get('最大需量', 1000)),
                pv_allow_grid=int(time_dict.get('光伏是否上网', 1))
            )

            # 读取第二页 - 时间序列数据
            df_series = pd.read_excel(self.file_path, sheet_name=1)

            # 确保必要的列存在
            required_columns = ['时间', '光伏预测发电量', '峰谷电价', '充电桩预测负荷',
                              '服务费价格', '光伏上网价格']

            # 检查是否有时间列
            if '时间' not in df_series.columns:
                print("警告: 时间序列数据中没有找到'时间'列，将自动生成时间序列")

                # 自动生成时间序列
                time_step = self.time_info.time_step
                start_time = 0  # 从0点开始

                times = []
                for i in range(len(df_series)):
                    hour = start_time + i * time_step / 60
                    hour_int = int(hour)
                    minute_int = int((hour - hour_int) * 60)
                    times.append(f"{hour_int:02d}:{minute_int:02d}")

                df_series['时间'] = times
                print(f"已生成时间列，共{len(times)}个时间点")

            # 检查其他必需列
            for col in required_columns:
                if col != '时间' and col not in df_series.columns:
                    raise ValueError(f"缺少必要列: {col}")

            # 确保时间列为字符串类型
            df_series['时间'] = df_series['时间'].astype(str)

            self.time_series_data = df_series

            print(f"从Excel读取数据成功: {self.file_path}")
            print(f"时间范围: {df_series['时间'].iloc[0]} 到 {df_series['时间'].iloc[-1]}")
            print(f"数据点数: {len(df_series)}")
            print(f"光伏上网设置: {'允许上网' if self.time_info.pv_allow_grid == 1 else '不允许上网'}")

            return self.storage_info, self.time_info, self.time_series_data

        except Exception as e:
            print(f"从Excel读取数据时出错: {e}")
            print("将使用示例数据...")
            return self.create_sample_data()

    def get_all_data(self) -> Tuple[StorageInfo, TimeInfo, pd.DataFrame]:
        """获取所有输入数据"""
        if self.file_path and os.path.exists(self.file_path):
            return self.read_from_excel()
        else:
            return self.create_sample_data()
