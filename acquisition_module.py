import time
import random
import threading
from typing import Dict, List

class AcquisitionModule:
    """获取模块：通过物联网传感器网络实时获取康复机器人物理系统的多维状态数据"""
    
    def __init__(self):
        self.sensor_data = {
            'joint_angles': [],  # 关节角度
            'torque_output': [],  # 力矩输出
            'emg_signals': [],    # 肌电信号
            'environment_temp': 0 # 环境温度
        }
        self.running = False
        self.lock = threading.Lock()
        
    def start_acquisition(self):
        """开始数据采集"""
        self.running = True
        self.thread = threading.Thread(target=self._simulate_sensor_data, daemon=True)
        self.thread.start()
        print("数据获取模块已启动")
        
    def stop_acquisition(self):
        """停止数据采集"""
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join()
        print("数据获取模块已停止")
        
    def _simulate_sensor_data(self):
        """模拟传感器数据采集（实际应用中应替换为真实传感器接口）"""
        while self.running:
            with self.lock:
                # 模拟6个关节的角度（-90到90度）
                self.sensor_data['joint_angles'] = [random.uniform(-90, 90) for _ in range(6)]
                # 模拟6个关节的力矩输出（0到50N·m）
                self.sensor_data['torque_output'] = [random.uniform(0, 50) for _ in range(6)]
                # 模拟4通道肌电信号（0到10mV）
                self.sensor_data['emg_signals'] = [random.uniform(0, 10) for _ in range(4)]
                # 模拟环境温度（20到30摄氏度）
                self.sensor_data['environment_temp'] = random.uniform(20, 30)
            
            # 模拟传感器采样频率（100ms一次）
            time.sleep(0.1)
            
    def get_latest_data(self) -> Dict[str, List[float] | float]:
        """获取最新的传感器数据"""
        with self.lock:
            # 返回数据的副本，避免多线程问题
            return {
                'joint_angles': self.sensor_data['joint_angles'].copy(),
                'torque_output': self.sensor_data['torque_output'].copy(),
                'emg_signals': self.sensor_data['emg_signals'].copy(),
                'environment_temp': self.sensor_data['environment_temp']
            }
    