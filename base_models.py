
"""
base_models.py
光储充优化项目基础数据结构
"""

from dataclasses import dataclass
from typing import Dict, List

@dataclass
class StorageInfo:
    """储能基本信息"""
    capacity: float          # 储能容量 (kWh)
    rated_power: float       # 额定功率 (kW)
    initial_soc: float       # 初始SOC (比例)
    end_soc: float           # 结束时刻SOC (比例)
    max_soc: float           # 最大SOC (比例)
    min_soc: float           # 最小SOC (比例)
    charge_eff: float        # 充电效率
    discharge_eff: float     # 放电效率

@dataclass
class TimeInfo:
    """时间基本信息"""
    time_step: int           # 时间步长 (分钟)
    optimization_type: str   # 优化类型: 'daily' 或 'total'
    max_demand: float        # 最大需量 (kW)
    pv_allow_grid: int = 1   # 光伏是否上网: 1允许，2不允许 (默认允许)
    start_hour: int = 0      # 起始小时
    end_hour: int = 24       # 结束小时

@dataclass
class OptimizationResults:
    """优化结果数据结构"""
    success: bool
    objective_value: float
    variables: Dict[str, List[float]]
    soc_trajectory: List[float]
