"""
main.py
光储充优化项目主程序
协调输入、优化、输出三个模块
"""
# 在导入部分添加
try:
    from strategy_constrained_optimizer import StrategyConstrainedOptimizer
except ImportError:
    StrategyConstrainedOptimizer = None
    print("警告: 策略约束优化器导入失败")
import sys
import os


def check_requirements():
    """检查并安装所需包"""
    required_packages = {
        'pandas': 'pandas',
        'openpyxl': 'openpyxl',
        'pulp': 'pulp',
        'numpy': 'numpy'
    }

    missing_packages = []

    for package_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name} 已安装")
        except ImportError:
            missing_packages.append(package_name)
            print(f"✗ {package_name} 未安装")

    if missing_packages:
        print(f"\n需要安装以下包: {', '.join(missing_packages)}")
        print("请运行: pip install pandas openpyxl pulp numpy")
        return False
    else:
        return True


def main():
    """主程序"""
    print("=" * 60)
    print("光储充场景优化系统")
    print("=" * 60)

    try:
        # 1. 导入模块
        print("\n1. 导入模块...")
        try:
            from input_reader import InputReader
            from optimizer import Optimizer
            from output_writer import OutputWriter
        except ImportError as e:
            print(f"导入模块失败: {e}")
            print("请确保所有模块文件在同一目录下")
            return

        # 2. 读取输入数据
        print("\n2. 读取输入数据...")

        # 您可以指定输入文件路径，如果文件不存在会自动创建示例数据
        input_file = "测试.xlsx"  # 可以修改为您自己的文件路径

        reader = InputReader(input_file)
        storage_info, time_info, time_series_data = reader.get_all_data()

        print(f"  读取完成: {len(time_series_data)} 个时间步")
        print(f"  储能容量: {storage_info.capacity} kWh")
        print(f"  额定功率: {storage_info.rated_power} kW")
        print(f"  优化类型: {time_info.optimization_type}")
        print(f"  时间步长: {time_info.time_step} 分钟")

        # 3. 运行优化
        print("\n3. 运行优化...")
        optimizer = Optimizer(storage_info, time_info, time_series_data)
        results = optimizer.solve()

        if not results.success:
            print("  优化失败!")
            return

        # 4. 获取优化摘要
        print("\n4. 优化结果摘要:")
        summary = optimizer.get_summary()

        if summary:
            # 显示每天收益
            if time_info.optimization_type == 'daily':
                print("\n  每日收益:")
                day_keys = [key for key in summary.keys() if '天收益' in key]
                for key in sorted(day_keys):
                    value = summary[key]
                    print(f"    {key}: {value:.2f} 元")
                print()

            # 分组显示关键指标
            key_groups = [
                ['总光伏发电量(kWh)', '总充电桩负荷(kWh)'],
                ['光伏利用率(%)', '光伏本地消纳率(%)', '负荷满足率(%)'],
                ['光伏收益(元)', '储能收益(元)', '充电桩收益(元)', '场站总收益(元)'],
                ['储能等效循环次数']
            ]

            for group in key_groups:
                for key in group:
                    if key in summary:
                        value = summary[key]
                        if '%' in key:
                            print(f"  {key}: {value:.1f}")
                        elif '收益' in key:
                            print(f"  {key}: {value:.2f}")
                        else:
                            print(f"  {key}: {value:.2f}")
                print()

        # 新增：显示策略提取结果
        if hasattr(results, 'strategy_validation') and results.strategy_validation:
            print("\n5. 策略提取结果:")
            validation = results.strategy_validation
            print(f"   策略收益达成率: {validation.get('收益达成率', 0):.1f}%")
            print(f"   策略匹配率: {validation.get('策略匹配率', 0):.1f}%")
            print(f"   原始总收益: {validation.get('原始总收益', 0):.2f} 元")
            print(f"   策略模拟收益: {validation.get('策略模拟收益', 0):.2f} 元")

        # 新增：策略约束优化（如果提取了策略）
        if hasattr(results, 'strategy_table') and results.strategy_table and StrategyConstrainedOptimizer:
            print("\n5. 进行策略约束优化...")

            # 创建策略约束优化器
            constrained_optimizer = StrategyConstrainedOptimizer(
                storage_info, time_info, time_series_data, results.strategy_table
            )

            # 求解策略约束下的优化问题
            constrained_results = constrained_optimizer.solve()

            if constrained_results and constrained_results.success:
                # 获取策略约束优化的摘要
                constrained_summary = constrained_optimizer.get_summary(constrained_results)

                # 更新原始结果
                results.strategy_constrained_results = constrained_results
                results.strategy_constrained_summary = constrained_summary

                # 显示对比结果
                print("\n策略约束优化结果对比:")
                print("=" * 60)
                print(f"原始优化总收益: {results.objective_value:.2f} 元")
                print(f"策略约束优化总收益: {constrained_results.objective_value:.2f} 元")
                print(f"收益变化: {constrained_results.objective_value - results.objective_value:.2f} 元")
                if results.objective_value != 0:
                    print(f"收益达成率: {constrained_results.objective_value / results.objective_value * 100:.1f}%")
                print("=" * 60)

                # 显示策略约束摘要
                print("\n策略约束优化摘要:")
                if constrained_summary:
                    print(f"  策略约束点数: {constrained_summary.get('策略约束点数', 0)}")
                    print(f"  光伏收益: {constrained_summary.get('光伏收益(元)', 0):.2f} 元")
                    print(f"  储能收益: {constrained_summary.get('储能收益(元)', 0):.2f} 元")
                    print(f"  充电桩收益: {constrained_summary.get('充电桩收益(元)', 0):.2f} 元")
                    print(f"  场站总收益: {constrained_summary.get('场站总收益(元)', 0):.2f} 元")
            else:
                print("策略约束优化失败，将跳过此步骤")

        # 5. 输出结果
        print("\n6. 生成输出文件...")
        output_file = "data/output_results.xlsx"

        writer = OutputWriter(storage_info, time_info, time_series_data, results)
        writer.write_to_excel(output_file)

        print("\n" + "=" * 60)
        print("优化完成!")
        print("=" * 60)

        # 显示文件内容提示
        print(f"\n输出文件包含以下工作表:")
        print(f"  - 详细输出: 每个时间点的详细数据")
        print(f"  - 按日输出: 按天汇总的数据")
        print(f"  - 总日常输出: 总体统计数据")
        print(f"  - 系统信息: 储能和优化参数")
        print(f"  - 优化摘要: 关键性能指标")
        print(f"  - 策略总表: 储能充放电策略（新增）")
        print(f"  - 策略验证: 策略性能验证（新增）")
        print(f"  - 策略摘要: 策略统计摘要（新增）")

        # 5. 输出结果
        print("\n5. 生成输出文件...")
        output_file = "data/output_results.xlsx"

        writer = OutputWriter(storage_info, time_info, time_series_data, results)
        writer.write_to_excel(output_file)

        print("\n" + "=" * 60)
        print("优化完成!")
        print(f"输入文件: {input_file if os.path.exists(input_file) else '示例数据'}")
        print(f"输出文件: {output_file}")
        print(f"优化类型: {time_info.optimization_type}")
        print("=" * 60)

        # 显示关键结果
        if summary:
            print("\n关键结果预览:")
            print(f"- 场站总收益: {summary.get('场站总收益(元)', 0):.2f} 元")
            print(f"- 光伏利用率: {summary.get('光伏利用率(%)', 0):.1f}%")
            print(f"- 负荷满足率: {summary.get('负荷满足率(%)', 0):.1f}%")
            print(f"- 储能循环次数: {summary.get('储能等效循环次数', 0):.3f}")

            if time_info.optimization_type == 'daily':
                print(f"- 优化天数: {len(time_series_data) * time_info.time_step / 60 / 24:.1f} 天")

    except Exception as e:
        print(f"\n程序运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("正在检查系统环境...")

    if check_requirements():
        print("\n" + "=" * 60)
        print("开始运行光储充优化系统")
        print("=" * 60)

        # 运行主程序
        main()

        # 等待用户输入
        input("\n按Enter键退出...")
    else:
        print("请先安装所需依赖包再运行程序。")