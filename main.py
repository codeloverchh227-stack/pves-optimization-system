
"""
main.py
光储充优化项目主程序
协调输入、优化、输出三个模块
"""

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
