import time
import threading
import numpy as np
from typing import Dict, List, Tuple
from acquisition_module import AcquisitionModule

class DigitalTwinModule:
    """数字孪生构建模块：构建康复机器人数字孪生模型并基于自适应更新频率调整机制进行分层更新"""
    
    def __init__(self, acquisition_module: AcquisitionModule):
        self.acquisition_module = acquisition_module
        self.digital_twin_model = self._initialize_model()
        self.high_freq_update_interval = 0.1  # 高频更新层间隔（100ms）
        self.low_freq_update_interval = 1.0   # 低频更新层间隔（1000ms）
        self.running = False
        self.lock = threading.Lock()
        
    def _initialize_model(self) -> Dict[str, any]:
        """初始化数字孪生模型"""
        return {
            # 高频更新层：关节角度和力矩输出
            'high_freq_layer': {
                'joint_angles': [0.0 for _ in range(6)],
                'torque_output': [0.0 for _ in range(6)],
                'last_updated': 0.0
            },
            # 低频更新层：肌电信号和环境温度
            'low_freq_layer': {
                'emg_signals': [0.0 for _ in range(4)],
                'environment_temp': 25.0,
                'last_updated': 0.0
            },
            # 模型参数
            'parameters': {
                'joint_stiffness': [500.0 for _ in range(6)],
                'damping_coefficient': [20.0 for _ in range(6)],
                'model_version': '1.0'
            }
        }
        
    def start_twin_updating(self):
        """开始数字孪生模型更新"""
        self.running = True
        self.high_freq_thread = threading.Thread(target=self._high_freq_update_loop, daemon=True)
        self.low_freq_thread = threading.Thread(target=self._low_freq_update_loop, daemon=True)
        self.high_freq_thread.start()
        self.low_freq_thread.start()
        print("数字孪生模块已启动")
        
    def stop_twin_updating(self):
        """停止数字孪生模型更新"""
        self.running = False
        if hasattr(self, 'high_freq_thread'):
            self.high_freq_thread.join()
        if hasattr(self, 'low_freq_thread'):
            self.low_freq_thread.join()
        print("数字孪生模块已停止")
        
    def _high_freq_update_loop(self):
        """高频更新层循环（关节角度和力矩输出）"""
        while self.running:
            start_time = time.time()
            sensor_data = self.acquisition_module.get_latest_data()
            
            with self.lock:
                # 更新高频层数据
                self.digital_twin_model['high_freq_layer']['joint_angles'] = sensor_data['joint_angles']
                self.digital_twin_model['high_freq_layer']['torque_output'] = sensor_data['torque_output']
                self.digital_twin_model['high_freq_layer']['last_updated'] = time.time()
            
            # 控制更新频率
            elapsed = time.time() - start_time
            sleep_time = max(0, self.high_freq_update_interval - elapsed)
            time.sleep(sleep_time)
            
    def _low_freq_update_loop(self):
        """低频更新层循环（肌电信号和环境温度）"""
        while self.running:
            start_time = time.time()
            sensor_data = self.acquisition_module.get_latest_data()
            
            with self.lock:
                # 更新低频层数据
                self.digital_twin_model['low_freq_layer']['emg_signals'] = sensor_data['emg_signals']
                self.digital_twin_model['low_freq_layer']['environment_temp'] = sensor_data['environment_temp']
                self.digital_twin_model['low_freq_layer']['last_updated'] = time.time()
            
            # 控制更新频率
            elapsed = time.time() - start_time
            sleep_time = max(0, self.low_freq_update_interval - elapsed)
            time.sleep(sleep_time)
    
    def get_current_state(self) -> Dict[str, any]:
        """获取当前数字孪生模型状态"""
        with self.lock:
            # 返回模型的深度拷贝，避免外部修改
            return {
                'high_freq_layer': {
                    'joint_angles': self.digital_twin_model['high_freq_layer']['joint_angles'].copy(),
                    'torque_output': self.digital_twin_model['high_freq_layer']['torque_output'].copy(),
                    'last_updated': self.digital_twin_model['high_freq_layer']['last_updated']
                },
                'low_freq_layer': {
                    'emg_signals': self.digital_twin_model['low_freq_layer']['emg_signals'].copy(),
                    'environment_temp': self.digital_twin_model['low_freq_layer']['environment_temp'],
                    'last_updated': self.digital_twin_model['low_freq_layer']['last_updated']
                },
                'parameters': {
                    'joint_stiffness': self.digital_twin_model['parameters']['joint_stiffness'].copy(),
                    'damping_coefficient': self.digital_twin_model['parameters']['damping_coefficient'].copy(),
                    'model_version': self.digital_twin_model['parameters']['model_version']
                }
            }
    
    def adjust_update_frequencies(self, high_freq_interval: float, low_freq_interval: float):
        """调整更新频率"""
        with self.lock:
            self.high_freq_update_interval = max(0.01, high_freq_interval)  # 最小0.01秒
            self.low_freq_update_interval = max(0.1, low_freq_interval)     # 最小0.1秒
        print(f"更新频率已调整 - 高频层: {self.high_freq_update_interval}s, 低频层: {self.low_freq_update_interval}s")
    