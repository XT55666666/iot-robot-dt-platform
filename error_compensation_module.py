import time
import threading
import numpy as np
from typing import Dict, List, Tuple
from prediction_module import PredictionModule
from acquisition_module import AcquisitionModule
from digital_twin_module import DigitalTwinModule

class ErrorCompensationModule:
    """误差补偿模块：根据预测响应向量与实时数据的动态误差生成误差补偿向量"""
    
    def __init__(self, 
                 prediction_module: PredictionModule,
                 acquisition_module: AcquisitionModule,
                 digital_twin_module: DigitalTwinModule):
        self.prediction_module = prediction_module
        self.acquisition_module = acquisition_module
        self.digital_twin_module = digital_twin_module
        self.error_history = []  # 存储误差历史
        self.compensation_vector = None
        self.running = False
        self.lock = threading.Lock()
        self.error_threshold = 5.0  # 误差阈值，超过此值将触发更频繁的更新
        
    def start_compensation(self):
        """开始误差补偿处理"""
        self.running = True
        self.thread = threading.Thread(target=self._compensation_loop, daemon=True)
        self.thread.start()
        print("误差补偿模块已启动")
        
    def stop_compensation(self):
        """停止误差补偿处理"""
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join()
        print("误差补偿模块已停止")
        
    def _compensation_loop(self):
        """误差补偿循环，定期计算误差并生成补偿向量"""
        while self.running:
            # 获取最新预测和实际数据
            prediction = self.prediction_module.get_prediction()
            real_data = self.acquisition_module.get_latest_data()
            
            if prediction and real_data:
                # 计算误差
                error = self._calculate_error(prediction['predicted_states'][0], real_data)
                
                # 存储误差历史
                with self.lock:
                    self.error_history.append({
                        'timestamp': time.time(),
                        'error': error
                    })
                    # 限制历史记录长度
                    if len(self.error_history) > 100:
                        self.error_history.pop(0)
                
                # 生成补偿向量
                compensation = self._generate_compensation_vector(error)
                with self.lock:
                    self.compensation_vector = compensation
                
                # 基于误差动态调整更新频率
                self._adjust_update_frequency_based_on_error(error)
            
            # 每200ms计算一次误差
            time.sleep(0.2)
            
    def _calculate_error(self, predicted_state: Dict[str, any], real_data: Dict[str, any]) -> Dict[str, List[float] | float]:
        """计算预测状态与实际数据之间的误差"""
        # 计算关节角度误差
        angle_error = np.subtract(
            predicted_state['high_freq_layer']['joint_angles'],
            real_data['joint_angles']
        ).tolist()
        
        # 计算力矩输出误差
        torque_error = np.subtract(
            predicted_state['high_freq_layer']['torque_output'],
            real_data['torque_output']
        ).tolist()
        
        # 计算肌电信号误差
        emg_error = np.subtract(
            predicted_state['low_freq_layer']['emg_signals'],
            real_data['emg_signals']
        ).tolist()
        
        # 计算环境温度误差
        temp_error = predicted_state['low_freq_layer']['environment_temp'] - real_data['environment_temp']
        
        # 计算平均误差用于频率调整
        avg_angle_error = np.mean(np.abs(angle_error))
        avg_torque_error = np.mean(np.abs(torque_error))
        overall_error = (avg_angle_error + avg_torque_error) / 2
        
        return {
            'joint_angles': angle_error,
            'torque_output': torque_error,
            'emg_signals': emg_error,
            'environment_temp': temp_error,
            'overall_error': overall_error
        }
        
    def _generate_compensation_vector(self, error: Dict[str, any]) -> Dict[str, List[float] | float]:
        """基于误差生成补偿向量"""
        # 对误差应用比例因子生成补偿值
        # 关节角度补偿 - 使用负反馈（误差越大，补偿越大）
        angle_compensation = np.multiply(error['joint_angles'], -0.8).tolist()
        
        # 力矩输出补偿
        torque_compensation = np.multiply(error['torque_output'], -0.7).tolist()
        
        # 肌电信号补偿
        emg_compensation = np.multiply(error['emg_signals'], -0.5).tolist()
        
        # 环境温度补偿（影响较小）
        temp_compensation = error['environment_temp'] * -0.2
        
        return {
            'joint_angles': angle_compensation,
            'torque_output': torque_compensation,
            'emg_signals': emg_compensation,
            'environment_temp': temp_compensation,
            'timestamp': time.time()
        }
        
    def _adjust_update_frequency_based_on_error(self, error: Dict[str, any]):
        """基于误差动态调整数字孪生模型的更新频率"""
        current_high_freq = self.digital_twin_module.high_freq_update_interval
        current_low_freq = self.digital_twin_module.low_freq_update_interval
        
        # 误差越大，更新频率越高（间隔越小）
        if error['overall_error'] > self.error_threshold * 2:
            # 误差很大，最高频率更新
            new_high_freq = 0.05  # 50ms
            new_low_freq = 0.2    # 200ms
        elif error['overall_error'] > self.error_threshold:
            # 误差较大，提高更新频率
            new_high_freq = max(0.05, current_high_freq * 0.7)
            new_low_freq = max(0.2, current_low_freq * 0.7)
        elif error['overall_error'] < self.error_threshold * 0.3:
            # 误差很小，可以降低更新频率
            new_high_freq = min(0.5, current_high_freq * 1.3)
            new_low_freq = min(2.0, current_low_freq * 1.3)
        else:
            # 误差在可接受范围，保持当前频率
            return
            
        # 应用新的更新频率
        self.digital_twin_module.adjust_update_frequencies(new_high_freq, new_low_freq)
        
    def get_compensation_vector(self) -> Dict[str, any] | None:
        """获取最新的误差补偿向量"""
        with self.lock:
            return self.compensation_vector.copy() if self.compensation_vector else None
            
    def set_error_threshold(self, threshold: float):
        """设置误差阈值"""
        with self.lock:
            self.error_threshold = max(0.1, threshold)
        print(f"误差阈值已设置为: {self.error_threshold}")
    