import time
import threading
import numpy as np
from typing import Dict, List, Tuple
from digital_twin_module import DigitalTwinModule
from error_compensation_module import ErrorCompensationModule

class ControlModule:
    """控制模块：根据调整后的数字孪生模型生成优化控制指令并下发"""
    
    def __init__(self, 
                 digital_twin_module: DigitalTwinModule,
                 error_compensation_module: ErrorCompensationModule):
        self.digital_twin_module = digital_twin_module
        self.error_compensation_module = error_compensation_module
        self.control_commands = {
            'joint_positions': [0.0 for _ in range(6)],
            'torque_limits': [30.0 for _ in range(6)],
            'gain_parameters': [5.0 for _ in range(6)],
            'timestamp': 0.0
        }
        self.target_trajectory = None  # 目标轨迹
        self.running = False
        self.lock = threading.Lock()
        
    def start_control(self):
        """开始控制系统"""
        self.running = True
        self.thread = threading.Thread(target=self._control_loop, daemon=True)
        self.thread.start()
        print("控制模块已启动")
        
    def stop_control(self):
        """停止控制系统"""
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join()
        print("控制模块已停止")
        
    def _control_loop(self):
        """控制循环，定期生成并发送控制指令"""
        while self.running:
            # 获取当前数字孪生状态和补偿向量
            current_state = self.digital_twin_module.get_current_state()
            compensation = self.error_compensation_module.get_compensation_vector()
            
            # 生成控制指令
            if self.target_trajectory:
                commands = self._generate_control_commands(current_state, compensation)
                
                # 存储控制指令
                with self.lock:
                    self.control_commands = {
                        'joint_positions': commands['joint_positions'],
                        'torque_limits': commands['torque_limits'],
                        'gain_parameters': commands['gain_parameters'],
                        'timestamp': time.time()
                    }
                
                # 发送控制指令到物理系统（实际应用中应替换为真实通信接口）
                self._send_commands_to_robot(self.control_commands)
            
            # 控制频率（100ms一次）
            time.sleep(0.1)
            
    def _generate_control_commands(self, 
                                  current_state: Dict[str, any], 
                                  compensation: Dict[str, any] | None) -> Dict[str, List[float]]:
        """生成控制指令，考虑当前状态和误差补偿"""
        if not self.target_trajectory:
            return {
                'joint_positions': current_state['high_freq_layer']['joint_angles'],
                'torque_limits': [30.0 for _ in range(6)],
                'gain_parameters': [5.0 for _ in range(6)]
            }
            
        # 获取当前目标位置（简化为轨迹中的下一个点）
        current_time = time.time()
        target_positions = self._get_current_target_position(current_time)
        
        # 计算位置误差
        position_error = np.subtract(target_positions, current_state['high_freq_layer']['joint_angles'])
        
        # 应用比例控制算法
        kp = 0.1  # 比例增益
        control_output = np.multiply(position_error, kp).tolist()
        
        # 应用误差补偿
        if compensation:
            compensated_output = np.add(control_output, compensation['joint_angles']).tolist()
        else:
            compensated_output = control_output
            
        # 计算新的关节位置指令
        new_joint_positions = np.add(current_state['high_freq_layer']['joint_angles'], compensated_output).tolist()
        
        # 限制关节角度范围
        new_joint_positions = [max(-90, min(90, angle)) for angle in new_joint_positions]
        
        # 根据力矩输出调整力矩限制
        torque_limits = []
        for torque in current_state['high_freq_layer']['torque_output']:
            if torque > 25:  # 如果当前力矩超过25N·m，降低限制
                torque_limits.append(min(30, torque * 1.1))
            else:
                torque_limits.append(30.0)  # 默认限制
                
        # 调整增益参数（基于误差大小）
        gain_parameters = []
        for error in position_error:
            if abs(error) > 10:  # 误差较大，提高增益
                gain_parameters.append(7.0)
            elif abs(error) < 2:  # 误差较小，降低增益
                gain_parameters.append(3.0)
            else:
                gain_parameters.append(5.0)  # 默认增益
                
        return {
            'joint_positions': new_joint_positions,
            'torque_limits': torque_limits,
            'gain_parameters': gain_parameters
        }
        
    def _send_commands_to_robot(self, commands: Dict[str, any]):
        """发送控制指令到物理机器人（模拟）"""
        # 在实际应用中，这里应该是与物理机器人通信的代码
        # 可能使用MQTT、WebSocket、TCP/IP等协议
        print(f"发送控制指令 - 时间戳: {commands['timestamp']:.3f}")
        # 仅打印前3个关节的指令以简化输出
        print(f"  关节位置: {[round(x, 2) for x in commands['joint_positions'][:3]]}...")
        
    def _get_current_target_position(self, current_time: float) -> List[float]:
        """获取当前时间点的目标位置"""
        # 简化实现：基于时间生成正弦轨迹
        elapsed = current_time - self.target_trajectory['start_time']
        cycle = elapsed / self.target_trajectory['period']
        
        # 为每个关节生成不同相位的正弦运动
        target_positions = []
        for i in range(6):
            angle = 30 * np.sin(2 * np.pi * cycle + i * np.pi/3)  # 振幅30度
            target_positions.append(angle)
            
        return target_positions
        
    def set_target_trajectory(self, duration: float = 10.0, period: float = 5.0):
        """设置目标运动轨迹"""
        with self.lock:
            self.target_trajectory = {
                'start_time': time.time(),
                'duration': duration,  # 轨迹持续时间
                'period': period       # 运动周期
            }
        print(f"已设置目标轨迹 - 持续时间: {duration}s, 周期: {period}s")
        
    def get_latest_commands(self) -> Dict[str, any]:
        """获取最新的控制指令"""
        with self.lock:
            return {
                'joint_positions': self.control_commands['joint_positions'].copy(),
                'torque_limits': self.control_commands['torque_limits'].copy(),
                'gain_parameters': self.control_commands['gain_parameters'].copy(),
                'timestamp': self.control_commands['timestamp']
            }
    