import time
from acquisition_module import AcquisitionModule
from digital_twin_module import DigitalTwinModule
from prediction_module import PredictionModule
from error_compensation_module import ErrorCompensationModule
from control_module import ControlModule

def main():
    """主函数：初始化并运行整个系统"""
    print("===== 基于物联网的数字孪生康复机器人状态监测与控制系统 =====")
    
    # 初始化各个模块
    acquisition_module = AcquisitionModule()
    digital_twin_module = DigitalTwinModule(acquisition_module)
    prediction_module = PredictionModule(digital_twin_module)
    error_compensation_module = ErrorCompensationModule(
        prediction_module, 
        acquisition_module, 
        digital_twin_module
    )
    control_module = ControlModule(
        digital_twin_module, 
        error_compensation_module
    )
    
    try:
        # 启动各个模块
        acquisition_module.start_acquisition()
        digital_twin_module.start_twin_updating()
        prediction_module.start_prediction()
        error_compensation_module.start_compensation()
        control_module.start_control()
        
        # 等待系统初始化
        time.sleep(2)
        
        # 设置目标轨迹
        control_module.set_target_trajectory(duration=30, period=8)
        
        # 运行系统30秒
        print("\n系统开始运行，将持续30秒...")
        for i in range(30):
            time.sleep(1)
            print(f"运行中... {i+1}秒")
            
            # 每5秒打印一次系统状态
            if (i+1) % 5 == 0:
                print("\n===== 系统状态 =====")
                latest_commands = control_module.get_latest_commands()
                print(f"最新控制指令 - 关节位置: {[round(x, 1) for x in latest_commands['joint_positions'][:3]]}...")
                
                compensation = error_compensation_module.get_compensation_vector()
                if compensation:
                    print(f"误差补偿 - 关节角度: {[round(x, 2) for x in compensation['joint_angles'][:3]]}...")
                
                twin_state = digital_twin_module.get_current_state()
                print(f"数字孪生状态 - 环境温度: {twin_state['low_freq_layer']['environment_temp']:.1f}°C")
                print("====================\n")
                
    except KeyboardInterrupt:
        print("\n用户中断，正在停止系统...")
    finally:
        # 停止各个模块
        control_module.stop_control()
        error_compensation_module.stop_compensation()
        prediction_module.stop_prediction()
        digital_twin_module.stop_twin_updating()
        acquisition_module.stop_acquisition()
        
        print("\n所有模块已停止，系统退出")

if __name__ == "__main__":
    main()
    