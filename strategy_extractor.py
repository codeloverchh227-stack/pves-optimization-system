"""
strategy_extractor.py
光储充优化项目策略提取模块
从优化结果中提取可执行的储能充放电策略
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import Counter, defaultdict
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
        pv_allow_grid: int = 1
        start_hour: int = 0
        end_hour: int = 24


class StrategyExtractor:
    """策略提取器：从优化结果中学习储能调度策略"""

    def __init__(self, storage_info: StorageInfo, time_info: TimeInfo,
                 time_series_data: pd.DataFrame, all_results: List[Dict]):
        """
        初始化策略提取器

        Args:
            storage_info: 储能信息
            time_info: 时间信息
            time_series_data: 时间序列数据
            all_results: 所有天的优化结果列表
        """
        self.storage_info = storage_info
        self.time_info = time_info
        self.time_series_data = time_series_data
        self.all_results = all_results

        # 提取时间序列数据
        self.pv_generation = time_series_data['光伏预测发电量'].values
        self.electricity_price = time_series_data['峰谷电价'].values
        self.charging_load = time_series_data['充电桩预测负荷'].values

        # 时间步长（小时）
        self.time_step_hours = time_info.time_step / 60

        # 每天的时间步数
        if all_results:
            self.time_steps_per_day = len(all_results[0]['variables']['pv_to_charging'])
        else:
            self.time_steps_per_day = 96  # 默认值

    def extract_strategy(self) -> Dict[str, Any]:
        """
        从优化结果中提取策略
        返回：包含策略表和验证结果的字典
        """
        if not self.all_results:
            return {
                'strategy_table': {},
                'validation': {'error': '无优化结果'},
                'workday_strategy': {},
                'holiday_strategy': {}
            }

        print("开始提取储能调度策略...")

        # 1. 提取基于时间的统计策略（改进版）
        time_based_strategy = self._extract_time_based_strategy_improved()

        # 2. 提取基于状态的规则策略
        rule_based_strategy = self._extract_rule_based_strategy()

        # 3. 合并策略
        combined_strategy = self._combine_strategies(time_based_strategy, rule_based_strategy)

        # 4. 区分工作日和节假日策略
        workday_strategy, holiday_strategy = self._create_day_type_strategies(combined_strategy)

        # 5. 验证策略效果
        validation_results = self._validate_strategy(combined_strategy)

        # 6. 生成最终策略表
        final_strategy_table = self._generate_final_strategy_table(
            combined_strategy, workday_strategy, holiday_strategy
        )

        return {
            'strategy_table': final_strategy_table,
            'validation': validation_results,
            'workday_strategy': workday_strategy,
            'holiday_strategy': holiday_strategy,
            'summary': self._generate_strategy_summary(final_strategy_table, validation_results)
        }

    def _extract_time_based_strategy_improved(self) -> Dict:
        """基于时间的策略（改进版）：实现两个改进点"""
        strategy = {}

        # 初始化统计数据结构
        stats_by_time = {}
        for t in range(self.time_steps_per_day):
            stats_by_time[t] = {
                'charge_days': 0,
                'discharge_days': 0,
                'idle_days': 0,
                'charge_power_sum': 0.0,
                'discharge_power_sum': 0.0,
                'charge_energy_sum': 0.0,  # 新增：充电总能量（kWh）
                'discharge_energy_sum': 0.0,  # 新增：放电总能量（kWh）
                'soc_values': [],
                'price_values': [],
                'pv_values': [],
                'load_values': []
            }

        # 收集统计数据
        for day_idx, day_result in enumerate(self.all_results):
            for t in range(self.time_steps_per_day):
                # 全局索引
                global_idx = day_idx * self.time_steps_per_day + t

                # 获取动作
                charge_power = (day_result['variables']['pv_to_storage'][t] +
                                day_result['variables']['grid_to_storage'][t])
                discharge_power = day_result['variables']['storage_to_charging'][t]

                # 计算能量（功率 × 时间步长小时数）
                charge_energy = charge_power * self.time_step_hours
                discharge_energy = discharge_power * self.time_step_hours

                # 更新统计
                if charge_power > 0.1:
                    stats_by_time[t]['charge_days'] += 1
                    stats_by_time[t]['charge_power_sum'] += charge_power
                    stats_by_time[t]['charge_energy_sum'] += charge_energy
                elif discharge_power > 0.1:
                    stats_by_time[t]['discharge_days'] += 1
                    stats_by_time[t]['discharge_power_sum'] += discharge_power
                    stats_by_time[t]['discharge_energy_sum'] += discharge_energy
                else:
                    stats_by_time[t]['idle_days'] += 1

                # 收集状态数据
                if global_idx < len(self.pv_generation):
                    stats_by_time[t]['price_values'].append(self.electricity_price[global_idx])
                    stats_by_time[t]['pv_values'].append(self.pv_generation[global_idx])
                    stats_by_time[t]['load_values'].append(self.charging_load[global_idx])

                # 收集SOC数据
                if t < len(day_result['soc_trajectory']):
                    soc_percent = day_result['soc_trajectory'][t] / self.storage_info.capacity * 100
                    stats_by_time[t]['soc_values'].append(soc_percent)

        # 生成策略（实现改进点）
        for t, stats in stats_by_time.items():
            total_days = stats['charge_days'] + stats['discharge_days'] + stats['idle_days']

            if total_days == 0:
                continue

            idle_ratio = stats['idle_days'] / total_days

            # 改进点1：超过四分之三的时间是空闲才使用空闲
            if idle_ratio > 0.75:
                most_common_action = 'idle'
                avg_power = 0
                probability = idle_ratio * 100
            else:
                # 改进点2：比较充放电总能量的大小（而不是次数）
                charge_total_energy = stats['charge_energy_sum']
                discharge_total_energy = stats['discharge_energy_sum']

                # 计算充放电总天数（用于概率计算）
                charge_days = stats['charge_days']
                discharge_days = stats['discharge_days']

                if charge_total_energy > discharge_total_energy:
                    most_common_action = 'charge'
                    avg_power = (stats['charge_power_sum'] / max(charge_days, 1)
                                 if charge_days > 0 else 0)
                    probability = (charge_days / (charge_days + discharge_days) * 100
                                   if (charge_days + discharge_days) > 0 else 0)
                elif discharge_total_energy > charge_total_energy:
                    most_common_action = 'discharge'
                    avg_power = (stats['discharge_power_sum'] / max(discharge_days, 1)
                                 if discharge_days > 0 else 0)
                    probability = (discharge_days / (charge_days + discharge_days) * 100
                                   if (charge_days + discharge_days) > 0 else 0)
                else:
                    # 如果能量相等，则选择次数多的
                    if charge_days >= discharge_days:
                        most_common_action = 'charge'
                        avg_power = (stats['charge_power_sum'] / max(charge_days, 1)
                                     if charge_days > 0 else 0)
                        probability = (charge_days / (charge_days + discharge_days) * 100
                                       if (charge_days + discharge_days) > 0 else 0)
                    else:
                        most_common_action = 'discharge'
                        avg_power = (stats['discharge_power_sum'] / max(discharge_days, 1)
                                     if discharge_days > 0 else 0)
                        probability = (discharge_days / (charge_days + discharge_days) * 100
                                       if (charge_days + discharge_days) > 0 else 0)

            # 提取典型条件
            conditions = self._extract_typical_conditions(stats, most_common_action)

            # 时间字符串
            hour = int(t * self.time_info.time_step / 60)
            minute = int((t * self.time_info.time_step) % 60)
            time_str = f"{hour:02d}:{minute:02d}"

            strategy[time_str] = {
                'action': most_common_action,
                'power_kw': round(avg_power, 2),
                'probability_percent': round(probability, 1),
                'conditions': conditions,
                'priority': self._determine_priority(probability, most_common_action),
                'idle_ratio': round(idle_ratio * 100, 1),  # 新增：空闲比例
                'charge_energy': round(stats['charge_energy_sum'], 2),  # 新增：充电总能量
                'discharge_energy': round(stats['discharge_energy_sum'], 2)  # 新增：放电总能量
            }

        return strategy

    def _extract_time_based_strategy(self) -> Dict:
        """原有的时间策略方法（保留作为参考）"""
        # 这里调用改进版，保持兼容性
        return self._extract_time_based_strategy_improved()

    def _extract_typical_conditions(self, stats: Dict, action: str) -> str:
        """提取典型触发条件"""
        if not stats['price_values'] or not stats['soc_values']:
            return "数据不足"

        # 计算平均值
        avg_price = np.mean(stats['price_values'])
        avg_soc = np.mean(stats['soc_values'])
        avg_pv = np.mean(stats['pv_values']) if stats['pv_values'] else 0
        avg_load = np.mean(stats['load_values']) if stats['load_values'] else 0

        # 根据动作生成条件描述
        if action == 'charge':
            if avg_price < 0.5:
                condition = f"电价低(<{avg_price:.2f}元) & SOC<{avg_soc * 1.1:.0f}%"
            elif avg_pv > avg_load:
                condition = f"光伏过剩({avg_pv:.0f}kW>{avg_load:.0f}kW) & SOC<{avg_soc * 1.1:.0f}%"
            else:
                condition = f"准备时段 & SOC<{avg_soc * 1.1:.0f}%"
        elif action == 'discharge':
            if avg_price > 1.0:
                condition = f"电价高(>{avg_price:.2f}元) & SOC>{avg_soc * 0.9:.0f}%"
            elif avg_load > avg_pv + 100:
                condition = f"负荷高峰({avg_load:.0f}kW) & SOC>{avg_soc * 0.9:.0f}%"
            else:
                condition = f"供电时段 & SOC>{avg_soc * 0.9:.0f}%"
        else:
            condition = "等待更好时机"

        return condition

    def _extract_rule_based_strategy(self) -> Dict:
        """基于规则的策略：学习状态-动作映射"""
        # 收集所有状态-动作对
        state_action_pairs = []

        for day_idx, day_result in enumerate(self.all_results):
            for t in range(self.time_steps_per_day):
                global_idx = day_idx * self.time_steps_per_day + t

                if global_idx >= len(self.pv_generation):
                    continue

                # 提取状态
                state = {
                    'hour': t * self.time_info.time_step / 60,
                    'price': self.electricity_price[global_idx],
                    'pv': self.pv_generation[global_idx],
                    'load': self.charging_load[global_idx],
                    'soc': (day_result['soc_trajectory'][t] / self.storage_info.capacity * 100
                            if t < len(day_result['soc_trajectory']) else 50)
                }

                # 提取动作
                charge_power = (day_result['variables']['pv_to_storage'][t] +
                                day_result['variables']['grid_to_storage'][t])
                discharge_power = day_result['variables']['storage_to_charging'][t]

                if charge_power > 0.1:
                    action = 'charge'
                    power = charge_power
                elif discharge_power > 0.1:
                    action = 'discharge'
                    power = discharge_power
                else:
                    action = 'idle'
                    power = 0

                state_action_pairs.append((state, action, power))

        # 简化规则学习：按状态特征分组
        rules = self._learn_rules_from_pairs(state_action_pairs)

        return rules

    def _learn_rules_from_pairs(self, state_action_pairs: List) -> Dict:
        """从状态-动作对中学习规则"""
        rules = {}

        # 按小时分组
        hour_groups = defaultdict(list)
        for state, action, power in state_action_pairs:
            hour = int(state['hour'])
            hour_groups[hour].append((state, action, power))

        # 为每个小时生成规则
        for hour, pairs in hour_groups.items():
            if not pairs:
                continue

            # 统计空闲比例
            idle_count = sum(1 for _, action, _ in pairs if action == 'idle')
            idle_ratio = idle_count / len(pairs)

            # 改进点1：超过四分之三的时间是空闲才使用空闲
            if idle_ratio > 0.75:
                most_common_action = 'idle'
                avg_power = 0
            else:
                # 改进点2：比较充放电总功率
                charge_powers = [power for _, action, power in pairs if action == 'charge']
                discharge_powers = [power for _, action, power in pairs if action == 'discharge']

                total_charge_power = sum(charge_powers)
                total_discharge_power = sum(discharge_powers)

                if total_charge_power > total_discharge_power:
                    most_common_action = 'charge'
                    avg_power = np.mean(charge_powers) if charge_powers else 0
                elif total_discharge_power > total_charge_power:
                    most_common_action = 'discharge'
                    avg_power = np.mean(discharge_powers) if discharge_powers else 0
                else:
                    # 如果总功率相等，则选择次数多的
                    charge_count = len(charge_powers)
                    discharge_count = len(discharge_powers)

                    if charge_count >= discharge_count:
                        most_common_action = 'charge'
                        avg_power = np.mean(charge_powers) if charge_powers else 0
                    else:
                        most_common_action = 'discharge'
                        avg_power = np.mean(discharge_powers) if discharge_powers else 0

            # 分析触发条件
            relevant_states = [state for state, action, _ in pairs if action == most_common_action]
            if relevant_states:
                avg_price = np.mean([s['price'] for s in relevant_states])
                avg_soc = np.mean([s['soc'] for s in relevant_states])
                avg_pv = np.mean([s['pv'] for s in relevant_states])
                avg_load = np.mean([s['load'] for s in relevant_states])

                # 生成条件描述
                if most_common_action == 'charge':
                    if avg_price < 0.5:
                        condition = f"电价<{avg_price * 1.2:.2f}元 & SOC<{avg_soc * 1.2:.0f}%"
                    else:
                        condition = f"光伏>{avg_pv * 0.8:.0f}kW & SOC<{avg_soc * 1.2:.0f}%"
                elif most_common_action == 'discharge':
                    if avg_price > 0.8:
                        condition = f"电价>{avg_price * 0.8:.2f}元 & SOC>{avg_soc * 0.8:.0f}%"
                    else:
                        condition = f"负荷>{avg_load * 0.8:.0f}kW & SOC>{avg_soc * 0.8:.0f}%"
                else:
                    condition = "其他情况"
            else:
                condition = "无数据"

            time_str = f"{hour:02d}:00"
            rules[time_str] = {
                'action': most_common_action,
                'power_kw': round(avg_power, 2),
                'conditions': condition,
                'source': 'rule_based',
                'idle_ratio': round(idle_ratio * 100, 1)
            }

        return rules

    def _combine_strategies(self, time_strategy: Dict, rule_strategy: Dict) -> Dict:
        """合并时间策略和规则策略"""
        combined = {}

        # 先以时间策略为基础
        for time_str, time_rule in time_strategy.items():
            combined[time_str] = time_rule.copy()
            combined[time_str]['source'] = 'time_based'

        # 用规则策略增强（覆盖冲突的规则）
        for time_str, rule_rule in rule_strategy.items():
            # 找到最接近的时间点
            closest_time = self._find_closest_time(time_str, list(combined.keys()))
            if closest_time:
                # 如果规则策略的置信度更高，则覆盖
                if rule_rule.get('source') == 'rule_based':
                    # 这里可以添加更复杂的冲突解决逻辑
                    # 但保持原逻辑：直接覆盖
                    combined[closest_time].update({
                        'action': rule_rule['action'],
                        'power_kw': rule_rule['power_kw'],
                        'conditions': rule_rule['conditions'],
                        'source': 'combined'
                    })

        return combined

    def _create_day_type_strategies(self, base_strategy: Dict) -> Tuple[Dict, Dict]:
        """根据基础策略创建工作日和节假日策略"""
        workday_strategy = {}
        holiday_strategy = {}

        for time_str, rule in base_strategy.items():
            hour = int(time_str.split(':')[0])

            # 工作日策略：侧重经济性
            workday_rule = rule.copy()
            if 8 <= hour <= 11 or 17 <= hour <= 21:  # 高峰时段
                if workday_rule['action'] == 'idle':
                    # 检查空闲比例是否超过75%
                    idle_ratio = rule.get('idle_ratio', 0) / 100
                    if idle_ratio <= 0.75:  # 只有不空闲时才调整
                        workday_rule['action'] = 'discharge'
                        workday_rule['conditions'] = f"工作日高峰 & {workday_rule['conditions']}"
                        workday_rule['power_kw'] = min(workday_rule.get('power_kw', 0),
                                                       self.storage_info.rated_power * 0.8)
            elif 0 <= hour <= 7:  # 低谷时段
                if workday_rule['action'] == 'idle':
                    # 检查空闲比例是否超过75%
                    idle_ratio = rule.get('idle_ratio', 0) / 100
                    if idle_ratio <= 0.75:  # 只有不空闲时才调整
                        workday_rule['action'] = 'charge'
                        workday_rule['conditions'] = f"工作日低谷 & {workday_rule['conditions']}"

            workday_strategy[time_str] = workday_rule

            # 节假日策略：侧重光伏消纳
            holiday_rule = rule.copy()
            if 9 <= hour <= 16:  # 光伏时段
                if holiday_rule['action'] == 'idle':
                    # 检查空闲比例是否超过75%
                    idle_ratio = rule.get('idle_ratio', 0) / 100
                    if idle_ratio <= 0.75:  # 只有不空闲时才调整
                        holiday_rule['action'] = 'charge'
                        holiday_rule['conditions'] = f"节假日光伏时段 & {holiday_rule['conditions']}"
                elif holiday_rule['action'] == 'discharge':
                    # 节假日减少放电
                    holiday_rule['power_kw'] = holiday_rule.get('power_kw', 0) * 0.5

            holiday_strategy[time_str] = holiday_rule

        return workday_strategy, holiday_strategy

    def _validate_strategy(self, strategy: Dict) -> Dict:
        """验证策略效果"""
        if not strategy or not self.all_results:
            return {'收益达成率': 0, '策略匹配率': 0}

        total_strategy_income = 0
        total_optimization_income = 0
        matched_slots = 0
        total_slots = 0

        for day_idx, day_result in enumerate(self.all_results):
            day_opt_income = day_result.get('objective', 0)
            total_optimization_income += day_opt_income

            day_strategy_income = 0

            for t in range(self.time_steps_per_day):
                total_slots += 1

                # 获取时间字符串
                hour = int(t * self.time_info.time_step / 60)
                minute = int((t * self.time_info.time_step) % 60)
                time_str = f"{hour:02d}:{minute:02d}"

                # 获取策略建议
                if time_str in strategy:
                    suggested_action = strategy[time_str]['action']

                    # 实际优化动作
                    charge_power = (day_result['variables']['pv_to_storage'][t] +
                                    day_result['variables']['grid_to_storage'][t])
                    discharge_power = day_result['variables']['storage_to_charging'][t]

                    if charge_power > 0.1:
                        actual_action = 'charge'
                    elif discharge_power > 0.1:
                        actual_action = 'discharge'
                    else:
                        actual_action = 'idle'

                    # 检查匹配
                    if suggested_action == actual_action:
                        matched_slots += 1

                    # 计算策略收益（简化）
                    global_idx = day_idx * self.time_steps_per_day + t
                    if global_idx < len(self.electricity_price):
                        if suggested_action == 'charge':
                            cost = charge_power * self.electricity_price[global_idx] * self.time_step_hours
                            day_strategy_income -= cost
                        elif suggested_action == 'discharge':
                            revenue = discharge_power * self.electricity_price[global_idx] * self.time_step_hours
                            day_strategy_income += revenue

            total_strategy_income += day_strategy_income

        # 计算指标
        income_ratio = (total_strategy_income / total_optimization_income * 100
                        if total_optimization_income != 0 else 0)
        match_ratio = (matched_slots / total_slots * 100 if total_slots != 0 else 0)

        return {
            '原始总收益': round(total_optimization_income, 2),
            '策略模拟收益': round(total_strategy_income, 2),
            '收益达成率': round(income_ratio, 1),
            '匹配时间点数': matched_slots,
            '总时间点数': total_slots,
            '策略匹配率': round(match_ratio, 1)
        }

    def _generate_final_strategy_table(self, combined_strategy: Dict,
                                       workday_strategy: Dict,
                                       holiday_strategy: Dict) -> Dict:
        """生成最终策略表"""
        final_table = {}

        for time_str in combined_strategy.keys():
            final_table[time_str] = {
                '综合策略': {
                    '动作': combined_strategy[time_str]['action'],
                    '功率_kW': combined_strategy[time_str].get('power_kw', 0),
                    '条件': combined_strategy[time_str].get('conditions', ''),
                    '优先级': combined_strategy[time_str].get('priority', '中'),
                    '空闲比例_%': combined_strategy[time_str].get('idle_ratio', 0)
                },
                '工作日策略': {
                    '动作': workday_strategy.get(time_str, {}).get('action', 'idle'),
                    '功率_kW': workday_strategy.get(time_str, {}).get('power_kw', 0),
                    '条件': workday_strategy.get(time_str, {}).get('conditions', '')
                },
                '节假日策略': {
                    '动作': holiday_strategy.get(time_str, {}).get('action', 'idle'),
                    '功率_kW': holiday_strategy.get(time_str, {}).get('power_kw', 0),
                    '条件': holiday_strategy.get(time_str, {}).get('conditions', '')
                }
            }

        return final_table

    def _generate_strategy_summary(self, strategy_table: Dict, validation: Dict) -> Dict:
        """生成策略摘要"""
        total_slots = len(strategy_table)
        if total_slots == 0:
            return {}

        # 统计动作分布
        actions = []
        idle_ratios = []
        for time_str, strategies in strategy_table.items():
            actions.append(strategies['综合策略']['动作'])
            idle_ratios.append(strategies['综合策略'].get('空闲比例_%', 0))

        action_counts = Counter(actions)
        avg_idle_ratio = np.mean(idle_ratios) if idle_ratios else 0

        return {
            '策略时间点数': total_slots,
            '充电时段数': action_counts.get('charge', 0),
            '放电时段数': action_counts.get('discharge', 0),
            '闲置时段数': action_counts.get('idle', 0),
            '平均空闲比例_%': round(avg_idle_ratio, 1),
            '收益达成率': validation.get('收益达成率', 0),
            '策略匹配率': validation.get('策略匹配率', 0)
        }

    def _find_closest_time(self, target_time: str, time_list: List[str]) -> Optional[str]:
        """找到最接近的时间点"""
        if not time_list:
            return None

        target_hour = int(target_time.split(':')[0])
        min_diff = 24
        closest_time = None

        for time_str in time_list:
            hour = int(time_str.split(':')[0])
            diff = min(abs(hour - target_hour), 24 - abs(hour - target_hour))

            if diff < min_diff:
                min_diff = diff
                closest_time = time_str

        return closest_time if min_diff <= 2 else None  # 只接受2小时内的匹配

    def _determine_priority(self, probability: float, action: str) -> str:
        """确定策略优先级"""
        if probability >= 80:
            return '极高'
        elif probability >= 70:
            return '高'
        elif probability >= 50:
            return '中'
        else:
            if action == 'idle':
                return '低'
            else:
                return '中'