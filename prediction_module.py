import time
import threading
import numpy as np
from typing import List, Dict, Tuple
from digital_twin_module import DigitalTwinModule

class PredictionModule:
    """状态预测模块：根据数字孪生模型的当前状态和历史状态数据预测未来响应行为"""
    
    def __init__(self, digital_twin_module: DigitalTwinModule, history_window: int = 50):
        self.digital_twin_module = digital_twin_module
        self.history_window = history_window  # 历史数据窗口大小
        self.state_history = []  # 存储历史状态数据
        self.prediction_results = None
        self.prediction_horizon = 10  # 预测未来10个时间步
        self.running = False
        self.lock = threading.Lock()
        
    def start_prediction(self):
        """开始状态预测"""
        self.running = True
        self.thread = threading.Thread(target=self._prediction_loop, daemon=True)
        self.thread.start()
        print("状态预测模块已启动")
        
    def stop_prediction(self):
        """停止状态预测"""
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join()
        print("状态预测模块已停止")
        
    def _prediction_loop(self):
        """预测循环，定期生成预测结果"""
        while self.running:
            # 获取当前数字孪生状态
            current_state = self.digital_twin_module.get_current_state()
            
            # 更新历史状态
            with self.lock:
                self.state_history.append({
                    'timestamp': time.time(),
                    'state': current_state
                })
                # 保持历史窗口大小
                if len(self.state_history) > self.history_window:
                    self.state_history.pop(0)
            
            # 生成预测
            prediction = self._predict_future_behavior()
            
            # 存储预测结果
            with self.lock:
                self.prediction_results = {
                    'timestamp': time.time(),
                    'prediction_horizon': self.prediction_horizon,
                    'predicted_states': prediction
                }
            
            # 每500ms进行一次预测
            time.sleep(0.5)
            
    def _predict_future_behavior(self) -> List[Dict[str, any]]:
        """
        预测未来行为的核心算法
        实际应用中可替换为更复杂的预测模型（如LSTM、卡尔曼滤波等）
        """
        with self.lock:
            if len(self.state_history) < 2:
                # 如果历史数据不足，使用当前状态作为预测
                current_state = self.digital_twin_module.get_current_state()
                return [current_state.copy() for _ in range(self.prediction_horizon)]
            
            # 简单的线性趋势预测
            predicted_states = []
            last_state = self.state_history[-1]['state']
            prev_state = self.state_history[-2]['state']
            time_diff = self.state_history[-1]['timestamp'] - self.state_history[-2]['timestamp']
            
            # 计算变化率
            angle_change = np.subtract(
                last_state['high_freq_layer']['joint_angles'],
                prev_state['high_freq_layer']['joint_angles']
            ) / time_diff
            
            torque_change = np.subtract(
                last_state['high_freq_layer']['torque_output'],
                prev_state['high_freq_layer']['torque_output']
            ) / time_diff
            
            # 预测未来状态
            current_prediction = last_state.copy()
            for i in range(self.prediction_horizon):
                # 基于变化率预测下一个状态
                predicted_angles = np.add(
                    current_prediction['high_freq_layer']['joint_angles'],
                    angle_change * time_diff
                ).tolist()
                
                predicted_torque = np.add(
                    current_prediction['high_freq_layer']['torque_output'],
                    torque_change * time_diff
                ).tolist()
                
                # 限制关节角度范围
                predicted_angles = [max(-90, min(90, angle)) for angle in predicted_angles]
                
                # 更新预测状态
                current_prediction = {
                    'high_freq_layer': {
                        'joint_angles': predicted_angles,
                        'torque_output': predicted_torque,
                        'last_updated': time.time() + (i + 1) * time_diff
                    },
                    'low_freq_layer': current_prediction['low_freq_layer'].copy(),
                    'parameters': current_prediction['parameters'].copy()
                }
                
                predicted_states.append(current_prediction)
                
            return predicted_states
            
    def get_prediction(self) -> Dict[str, any] | None:
        """获取最新的预测结果"""
        with self.lock:
            return self.prediction_results.copy() if self.prediction_results else None
            
    def set_prediction_horizon(self, horizon: int):
        """设置预测时间步长"""
        with self.lock:
            self.prediction_horizon = max(1, min(100, horizon))  # 限制在1-100之间
        print(f"预测时间步长已设置为: {self.prediction_horizon}")
    