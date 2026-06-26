import tkinter as tk
from tkinter import ttk, font, messagebox
import threading
import time
import random
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from typing import Dict, Any

# 模拟数据采集模块
class MockAcquisitionModule:
    def __init__(self):
        # 机器人信号
        self.robot_joint_angles = [0.0 for _ in range(6)]
        self.robot_torque_output = [0.0 for _ in range(6)]
        
        # 人体信号
        self.human_emg_signals = [0.0 for _ in range(4)]
        self.human_joint_angles = [0.0 for _ in range(6)]
        
        # 环境数据
        self.environment_temp = 25.0
        
        # 系统控制
        self.running = True
        self.lock = threading.Lock()
        
        # 历史数据缓存 - 用于绘图
        self.history_length = 100
        self.history = {
            'robot_joint_angles': [[] for _ in range(6)],
            'robot_torque_output': [[] for _ in range(6)],
            'human_emg_signals': [[] for _ in range(4)],
            'human_joint_angles': [[] for _ in range(6)],
            'timestamps': []
        }
        
        # 启动模拟数据生成线程
        self.thread = threading.Thread(target=self._generate_data, daemon=True)
        self.thread.start()
    
    def _generate_data(self):
        """生成模拟传感器数据"""
        while self.running:
            with self.lock:
                # 模拟机器人关节角度变化（小范围波动）
                for i in range(6):
                    self.robot_joint_angles[i] += random.uniform(-0.8, 0.8)
                    self.robot_joint_angles[i] = max(-30, min(30, self.robot_joint_angles[i]))
                    
                # 模拟机器人力矩输出
                for i in range(6):
                    self.robot_torque_output[i] = abs(self.robot_joint_angles[i] * random.uniform(5, 15))
                    
                # 模拟人体肌电信号
                for i in range(4):
                    base = 0.5 + random.uniform(0, 0.3)
                    self.human_emg_signals[i] = base + abs(np.sin(time.time() * 2 + i) * random.uniform(0.3, 1.2))
                    
                # 模拟人体关节角度
                for i in range(6):
                    self.human_joint_angles[i] = self.robot_joint_angles[i] * random.uniform(0.8, 1.1) + \
                                                np.sin(time.time() + i) * 2
                    self.human_joint_angles[i] = max(-25, min(25, self.human_joint_angles[i]))
                    
                # 模拟环境温度
                self.environment_temp += random.uniform(-0.1, 0.1)
                self.environment_temp = max(20, min(30, self.environment_temp))
                
                # 更新历史数据
                timestamp = time.time()
                self.history['timestamps'].append(timestamp)
                
                for i in range(6):
                    self.history['robot_joint_angles'][i].append(self.robot_joint_angles[i])
                    self.history['human_joint_angles'][i].append(self.human_joint_angles[i])
                    self.history['robot_torque_output'][i].append(self.robot_torque_output[i])
                
                for i in range(4):
                    self.history['human_emg_signals'][i].append(self.human_emg_signals[i])
                
                # 保持历史数据长度
                if len(self.history['timestamps']) > self.history_length:
                    self.history['timestamps'].pop(0)
                    for i in range(6):
                        self.history['robot_joint_angles'][i].pop(0)
                        self.history['human_joint_angles'][i].pop(0)
                        self.history['robot_torque_output'][i].pop(0)
                    for i in range(4):
                        self.history['human_emg_signals'][i].pop(0)
            
            time.sleep(0.1)  # 100ms更新一次
    
    def get_latest_data(self) -> Dict[str, any]:
        """获取最新数据 - 修复历史数据复制方式"""
        with self.lock:
            # 修复：对于列表进行复制，对于其他类型直接使用（因为浮点数等不可变类型不需要复制）
            history_copy = {}
            for k, vals in self.history.items():
                if isinstance(vals, list):
                    # 如果是列表，检查里面的元素类型
                    if vals and isinstance(vals[0], list):
                        # 如果是列表的列表，复制每个子列表
                        history_copy[k] = [v.copy() for v in vals]
                    else:
                        # 否则直接复制列表
                        history_copy[k] = vals.copy()
                else:
                    # 对于非列表类型（如浮点数），直接赋值
                    history_copy[k] = vals
        
            return {
                'robot_joint_angles': self.robot_joint_angles.copy(),
                'robot_torque_output': self.robot_torque_output.copy(),
                'human_emg_signals': self.human_emg_signals.copy(),
                'human_joint_angles': self.human_joint_angles.copy(),
                'environment_temp': self.environment_temp,
                'timestamp': time.time(),
                'history': history_copy
            }
    
    def stop(self):
        """停止数据生成"""
        self.running = False
        self.thread.join()

# 数字孪生模块
class DigitalTwinModule:
    def __init__(self):
        self.acquisition = MockAcquisitionModule()
        self.high_freq_interval = 0.1  # 100ms
        self.low_freq_interval = 1.0   # 1000ms
        self.smoothing_factor = 0.5
        self.model_version = "1.0.0"
        self.prediction_accuracy = 92.5
        
        # 高频层数据
        self.high_freq_layer = {
            'robot_joint_angles': [0.0]*6,
            'twin_joint_angles': [0.0]*6,
            'robot_torque_output': [0.0]*6,
            'twin_torque_output': [0.0]*6,
            'last_updated': time.time()
        }
        
        # 低频层数据
        self.low_freq_layer = {
            'human_emg_signals': [0.0]*4,
            'twin_emg_signals': [0.0]*4,
            'environment_temp': 25.0,
            'last_updated': time.time()
        }
        
        # 历史数据
        self.history = self.acquisition.get_latest_data()['history']
        
        # 启动更新线程
        self.running = True
        self.high_freq_thread = threading.Thread(target=self._high_freq_update, daemon=True)
        self.low_freq_thread = threading.Thread(target=self._low_freq_update, daemon=True)
        self.high_freq_thread.start()
        self.low_freq_thread.start()
    
    def _high_freq_update(self):
        """高频更新线程"""
        while self.running:
            data = self.acquisition.get_latest_data()
            # 更新高频层数据
            with threading.Lock():
                self.high_freq_layer['robot_joint_angles'] = data['robot_joint_angles']
                self.high_freq_layer['robot_torque_output'] = data['robot_torque_output']
                
                # 生成孪生体关节角度（模拟）
                for i in range(6):
                    self.high_freq_layer['twin_joint_angles'][i] = (
                        data['robot_joint_angles'][i] * self.smoothing_factor +
                        self.high_freq_layer['twin_joint_angles'][i] * (1 - self.smoothing_factor)
                    )
                    self.high_freq_layer['twin_torque_output'][i] = (
                        data['robot_torque_output'][i] * self.smoothing_factor +
                        self.high_freq_layer['twin_torque_output'][i] * (1 - self.smoothing_factor)
                    )
                
                self.high_freq_layer['last_updated'] = time.time()
                self.history = data['history']
            
            time.sleep(self.high_freq_interval)
    
    def _low_freq_update(self):
        """低频更新线程"""
        while self.running:
            data = self.acquisition.get_latest_data()
            # 更新低频层数据
            with threading.Lock():
                self.low_freq_layer['human_emg_signals'] = data['human_emg_signals']
                self.low_freq_layer['environment_temp'] = data['environment_temp']
                
                # 生成孪生体肌电信号（模拟）
                for i in range(4):
                    self.low_freq_layer['twin_emg_signals'][i] = (
                        data['human_emg_signals'][i] * self.smoothing_factor +
                        self.low_freq_layer['twin_emg_signals'][i] * (1 - self.smoothing_factor)
                    )
                
                self.low_freq_layer['last_updated'] = time.time()
            
            time.sleep(self.low_freq_interval)
    
    def get_current_state(self) -> Dict[str, Any]:
        """获取当前状态"""
        with threading.Lock():
            return {
                'high_freq_layer': {k: v.copy() if isinstance(v, list) else v 
                                  for k, v in self.high_freq_layer.items()},
                'low_freq_layer': {k: v.copy() if isinstance(v, list) else v 
                                 for k, v in self.low_freq_layer.items()},
                'history': self.history,
                'update_frequencies': {
                    'high_freq_interval': self.high_freq_interval,
                    'low_freq_interval': self.low_freq_interval
                },
                'parameters': {
                    'smoothing_factor': self.smoothing_factor,
                    'prediction_accuracy': self.prediction_accuracy,
                    'model_version': self.model_version
                }
            }
    
    def adjust_update_frequencies(self, high_freq: float, low_freq: float):
        """调整更新频率"""
        self.high_freq_interval = max(0.01, high_freq)  # 最小0.01秒
        self.low_freq_interval = max(0.1, low_freq)     # 最小0.1秒
    
    def set_smoothing_factor(self, factor: float):
        """设置平滑因子"""
        self.smoothing_factor = max(0.01, min(0.99, factor))  # 限制在0.01-0.99之间
    
    def stop(self):
        """停止数字孪生模块"""
        self.running = False
        self.acquisition.stop()
        self.high_freq_thread.join()
        self.low_freq_thread.join()

# 数字孪生监控界面
class DigitalTwinMonitor:
    def __init__(self, root, digital_twin_module):
        self.root = root
        self.root.title("康复机器人数字孪生监控系统")
        self.root.geometry("1400x900")
        self.root.configure(bg="#f0f0f0")
        
        self.digital_twin = digital_twin_module
        self.running = True
        self.selected_joint = tk.IntVar(value=0)  # 默认选中第一个关节
        self.selected_emg = tk.IntVar(value=0)    # 默认选中第一个肌电通道
        self.current_port = 5000  # 默认端口号
        
        # 设置字体
        self.title_font = font.Font(family="SimHei", size=16, weight="bold")
        self.label_font = font.Font(family="SimHei", size=10)
        self.value_font = font.Font(family="SimHei", size=10, weight="bold")
        
        # 创建主框架
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建标题
        self.title_label = ttk.Label(
            self.main_frame, 
            text="康复机器人数字孪生模型实时监控", 
            font=self.title_font
        )
        self.title_label.pack(pady=10)
        
        # 创建主网格布局
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # 创建各个标签页
        self.create_waveform_tab()      # 波形图标签页
        self.create_numeric_tab()       # 数值显示标签页
        self.create_parameters_tab()    # 参数设置标签页
        
        # 创建底部按钮
        self.button_frame = ttk.Frame(self.main_frame)
        self.button_frame.pack(fill=tk.X, pady=10)
        
        # 端口设置
        port_frame = ttk.Frame(self.button_frame)
        port_frame.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(port_frame, text="端口号:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.port_entry = ttk.Entry(port_frame, width=6)
        self.port_entry.insert(0, str(self.current_port))
        self.port_entry.pack(side=tk.LEFT, padx=5)
        
        self.set_port_button = ttk.Button(
            port_frame, 
            text="设置端口", 
            command=self.set_port
        )
        self.set_port_button.pack(side=tk.LEFT, padx=5)
        
        # 创建更新按钮
        self.update_button = ttk.Button(
            self.button_frame, 
            text="手动刷新", 
            command=self.update_display
        )
        self.update_button.pack(side=tk.LEFT, padx=10)
        
        # 创建关闭按钮
        self.close_button = ttk.Button(
            self.button_frame, 
            text="关闭", 
            command=self.close_application
        )
        self.close_button.pack(side=tk.RIGHT, padx=10)
        
        # 启动自动更新线程
        self.update_thread = threading.Thread(target=self.auto_update, daemon=True)
        self.update_thread.start()
        
        # 显示初始数据
        self.update_display()
    
    def set_port(self):
        """设置端口号"""
        try:
            port = int(self.port_entry.get())
            if 1 <= port <= 65535:
                self.current_port = port
                messagebox.showinfo("设置成功", f"端口已设置为: {port}")
            else:
                messagebox.showerror("输入错误", "端口号必须在1-65535之间")
        except ValueError:
            messagebox.showerror("输入错误", "请输入有效的整数")
    
    def create_waveform_tab(self):
        """创建波形图标签页"""
        self.waveform_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.waveform_tab, text="信号波形图")
        
        # 创建波形图容器
        waveform_container = ttk.Frame(self.waveform_tab)
        waveform_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 关节角度波形图
        self.joint_frame = ttk.LabelFrame(waveform_container, text="关节角度波形对比 (°)")
        self.joint_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 关节选择下拉框
        joint_selector_frame = ttk.Frame(self.joint_frame)
        joint_selector_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(joint_selector_frame, text="选择关节:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        
        self.joint_combobox = ttk.Combobox(
            joint_selector_frame, 
            values=[f"关节 {i+1}" for i in range(6)],
            state="readonly",
            width=10
        )
        self.joint_combobox.current(0)
        self.joint_combobox.pack(side=tk.LEFT, padx=5)
        self.joint_combobox.bind("<<ComboboxSelected>>", self.on_joint_changed)
        
        # 创建关节角度波形图
        self.joint_fig = Figure(figsize=(10, 4), dpi=100)
        self.joint_ax = self.joint_fig.add_subplot(111)
        self.joint_ax.set_title("机器人 vs 数字孪生体")
        self.joint_ax.set_xlabel("时间")
        self.joint_ax.set_ylabel("角度 (°)")
        self.joint_ax.grid(True)
        
        self.joint_canvas = FigureCanvasTkAgg(self.joint_fig, self.joint_frame)
        self.joint_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 肌电信号波形图
        self.emg_frame = ttk.LabelFrame(waveform_container, text="肌电信号波形对比 (mV)")
        self.emg_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 肌电通道选择下拉框
        emg_selector_frame = ttk.Frame(self.emg_frame)
        emg_selector_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(emg_selector_frame, text="选择肌电通道:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        
        self.emg_combobox = ttk.Combobox(
            emg_selector_frame, 
            values=[f"通道 {i+1}" for i in range(4)],
            state="readonly",
            width=10
        )
        self.emg_combobox.current(0)
        self.emg_combobox.pack(side=tk.LEFT, padx=5)
        self.emg_combobox.bind("<<ComboboxSelected>>", self.on_emg_changed)
        
        # 创建肌电信号波形图
        self.emg_fig = Figure(figsize=(10, 4), dpi=100)
        self.emg_ax = self.emg_fig.add_subplot(111)
        self.emg_ax.set_title("人体 vs 数字孪生体")
        self.emg_ax.set_xlabel("时间")
        self.emg_ax.set_ylabel("肌电信号 (mV)")
        self.emg_ax.grid(True)
        
        self.emg_canvas = FigureCanvasTkAgg(self.emg_fig, self.emg_frame)
        self.emg_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 初始化波形数据
        self.robot_joint_line, = self.joint_ax.plot([], [], 'b-', label='机器人关节')
        self.twin_joint_line, = self.joint_ax.plot([], [], 'r--', label='孪生体关节')
        self.joint_ax.legend()
        
        self.human_emg_line, = self.emg_ax.plot([], [], 'g-', label='人体肌电')
        self.twin_emg_line, = self.emg_ax.plot([], [], 'm--', label='孪生体肌电')
        self.emg_ax.legend()
    
    def create_numeric_tab(self):
        """创建数值显示标签页"""
        self.numeric_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.numeric_tab, text="数值数据")
        
        # 创建容器框架
        container = ttk.Frame(self.numeric_tab)
        container.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # 机器人与孪生体关节角度框架
        self.joint_angles_frame = ttk.LabelFrame(container, text="关节角度 (°)", padding="10")
        self.joint_angles_frame.grid(row=0, column=0, padx=10, pady=5, sticky="nsew")
        
        # 机器人与孪生体力矩框架
        self.torque_frame = ttk.LabelFrame(container, text="力矩输出 (N·m)", padding="10")
        self.torque_frame.grid(row=0, column=1, padx=10, pady=5, sticky="nsew")
        
        # 肌电信号框架
        self.emg_frame = ttk.LabelFrame(container, text="肌电信号 (mV)", padding="10")
        self.emg_frame.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")
        
        # 系统状态框架
        self.system_state_frame = ttk.LabelFrame(container, text="系统状态", padding="10")
        self.system_state_frame.grid(row=1, column=1, padx=10, pady=5, sticky="nsew")
        
        # 配置网格权重，使框架可伸缩
        container.grid_columnconfigure(0, weight=1)
        container.grid_columnconfigure(1, weight=1)
        container.grid_rowconfigure(0, weight=1)
        container.grid_rowconfigure(1, weight=1)
        
        # 创建关节角度显示（机器人和孪生体对比）
        self.robot_joint_labels = []
        self.twin_joint_labels = []
        
        ttk.Label(self.joint_angles_frame, text="机器人", font=self.label_font).pack(anchor="w", pady=2)
        robot_joint_frame = ttk.Frame(self.joint_angles_frame)
        robot_joint_frame.pack(fill=tk.X, pady=2)
        
        for i in range(6):
            frame = ttk.Frame(robot_joint_frame)
            frame.grid(row=i//3, column=i%3, padx=5, pady=2, sticky="ew")
            
            label = ttk.Label(frame, text=f"关节 {i+1}:", width=8, font=self.label_font)
            label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(frame, text="--", width=10, font=self.value_font, foreground="#0066cc")
            value_label.pack(side=tk.LEFT)
            
            self.robot_joint_labels.append(value_label)
        
        robot_joint_frame.grid_columnconfigure(0, weight=1)
        robot_joint_frame.grid_columnconfigure(1, weight=1)
        robot_joint_frame.grid_columnconfigure(2, weight=1)
        
        ttk.Label(self.joint_angles_frame, text="数字孪生体", font=self.label_font).pack(anchor="w", pady=2)
        twin_joint_frame = ttk.Frame(self.joint_angles_frame)
        twin_joint_frame.pack(fill=tk.X, pady=2)
        
        for i in range(6):
            frame = ttk.Frame(twin_joint_frame)
            frame.grid(row=i//3, column=i%3, padx=5, pady=2, sticky="ew")
            
            label = ttk.Label(frame, text=f"关节 {i+1}:", width=8, font=self.label_font)
            label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(frame, text="--", width=10, font=self.value_font, foreground="#cc0000")
            value_label.pack(side=tk.LEFT)
            
            self.twin_joint_labels.append(value_label)
        
        twin_joint_frame.grid_columnconfigure(0, weight=1)
        twin_joint_frame.grid_columnconfigure(1, weight=1)
        twin_joint_frame.grid_columnconfigure(2, weight=1)
        
        # 创建力矩输出显示
        self.robot_torque_labels = []
        self.twin_torque_labels = []
        
        ttk.Label(self.torque_frame, text="机器人", font=self.label_font).pack(anchor="w", pady=2)
        robot_torque_frame = ttk.Frame(self.torque_frame)
        robot_torque_frame.pack(fill=tk.X, pady=2)
        
        for i in range(6):
            frame = ttk.Frame(robot_torque_frame)
            frame.grid(row=i//3, column=i%3, padx=5, pady=2, sticky="ew")
            
            label = ttk.Label(frame, text=f"力矩 {i+1}:", width=8, font=self.label_font)
            label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(frame, text="--", width=10, font=self.value_font, foreground="#0066cc")
            value_label.pack(side=tk.LEFT)
            
            self.robot_torque_labels.append(value_label)
        
        robot_torque_frame.grid_columnconfigure(0, weight=1)
        robot_torque_frame.grid_columnconfigure(1, weight=1)
        robot_torque_frame.grid_columnconfigure(2, weight=1)
        
        ttk.Label(self.torque_frame, text="数字孪生体", font=self.label_font).pack(anchor="w", pady=2)
        twin_torque_frame = ttk.Frame(self.torque_frame)
        twin_torque_frame.pack(fill=tk.X, pady=2)
        
        for i in range(6):
            frame = ttk.Frame(twin_torque_frame)
            frame.grid(row=i//3, column=i%3, padx=5, pady=2, sticky="ew")
            
            label = ttk.Label(frame, text=f"力矩 {i+1}:", width=8, font=self.label_font)
            label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(frame, text="--", width=10, font=self.value_font, foreground="#cc0000")
            value_label.pack(side=tk.LEFT)
            
            self.twin_torque_labels.append(value_label)
        
        twin_torque_frame.grid_columnconfigure(0, weight=1)
        twin_torque_frame.grid_columnconfigure(1, weight=1)
        twin_torque_frame.grid_columnconfigure(2, weight=1)
        
        # 创建肌电信号显示
        self.human_emg_labels = []
        self.twin_emg_labels = []
        
        ttk.Label(self.emg_frame, text="人体", font=self.label_font).pack(anchor="w", pady=2)
        human_emg_frame = ttk.Frame(self.emg_frame)
        human_emg_frame.pack(fill=tk.X, pady=2)
        
        for i in range(4):
            frame = ttk.Frame(human_emg_frame)
            frame.grid(row=i//2, column=i%2, padx=5, pady=2, sticky="ew")
            
            label = ttk.Label(frame, text=f"通道 {i+1}:", width=8, font=self.label_font)
            label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(frame, text="--", width=10, font=self.value_font, foreground="#009933")
            value_label.pack(side=tk.LEFT)
            
            self.human_emg_labels.append(value_label)
        
        human_emg_frame.grid_columnconfigure(0, weight=1)
        human_emg_frame.grid_columnconfigure(1, weight=1)
        
        ttk.Label(self.emg_frame, text="数字孪生体", font=self.label_font).pack(anchor="w", pady=2)
        twin_emg_frame = ttk.Frame(self.emg_frame)
        twin_emg_frame.pack(fill=tk.X, pady=2)
        
        for i in range(4):
            frame = ttk.Frame(twin_emg_frame)
            frame.grid(row=i//2, column=i%2, padx=5, pady=2, sticky="ew")
            
            label = ttk.Label(frame, text=f"通道 {i+1}:", width=8, font=self.label_font)
            label.pack(side=tk.LEFT)
            
            value_label = ttk.Label(frame, text="--", width=10, font=self.value_font, foreground="#cc66cc")
            value_label.pack(side=tk.LEFT)
            
            self.twin_emg_labels.append(value_label)
        
        twin_emg_frame.grid_columnconfigure(0, weight=1)
        twin_emg_frame.grid_columnconfigure(1, weight=1)
        
        # 创建系统状态显示
        # 环境温度
        temp_frame = ttk.Frame(self.system_state_frame)
        temp_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(temp_frame, text="环境温度:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.temp_label = ttk.Label(temp_frame, text="-- °C", font=self.value_font, foreground="#cc0000")
        self.temp_label.pack(side=tk.LEFT)
        
        # 更新频率
        freq_frame = ttk.Frame(self.system_state_frame)
        freq_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(freq_frame, text="高频更新间隔:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.high_freq_label = ttk.Label(freq_frame, text="-- ms", font=self.value_font)
        self.high_freq_label.pack(side=tk.LEFT, padx=20)
        
        ttk.Label(freq_frame, text="低频更新间隔:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.low_freq_label = ttk.Label(freq_frame, text="-- ms", font=self.value_font)
        self.low_freq_label.pack(side=tk.LEFT)
        
        # 最后更新时间
        time_frame = ttk.Frame(self.system_state_frame)
        time_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(time_frame, text="高频层最后更新:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.high_time_label = ttk.Label(time_frame, text="--", font=self.value_font)
        self.high_time_label.pack(side=tk.LEFT)
        
        # 模型精度
        accuracy_frame = ttk.Frame(self.system_state_frame)
        accuracy_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(accuracy_frame, text="预测准确率:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.accuracy_label = ttk.Label(accuracy_frame, text="-- %", font=self.value_font)
        self.accuracy_label.pack(side=tk.LEFT)
        
        # 模型版本
        version_frame = ttk.Frame(self.system_state_frame)
        version_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(version_frame, text="模型版本:", font=self.label_font).pack(side=tk.LEFT, padx=5)
        self.version_label = ttk.Label(version_frame, text="--", font=self.value_font)
        self.version_label.pack(side=tk.LEFT)
    
    def create_parameters_tab(self):
        """创建参数设置标签页"""
        self.parameters_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.parameters_tab, text="参数设置")
        
        # 创建参数设置容器
        params_container = ttk.Frame(self.parameters_tab)
        params_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # 更新频率设置
        freq_frame = ttk.LabelFrame(params_container, text="更新频率设置 (秒)", padding="10")
        freq_frame.pack(fill=tk.X, padx=5, pady=10)
        
        # 高频更新间隔
        high_freq_frame = ttk.Frame(freq_frame)
        high_freq_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(high_freq_frame, text="高频更新间隔:", font=self.label_font, width=15).pack(side=tk.LEFT, padx=5)
        self.high_freq_entry = ttk.Entry(high_freq_frame, width=10)
        self.high_freq_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(high_freq_frame, text="秒 (最小0.01)", font=self.label_font).pack(side=tk.LEFT, padx=5)
        
        # 低频更新间隔
        low_freq_frame = ttk.Frame(freq_frame)
        low_freq_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(low_freq_frame, text="低频更新间隔:", font=self.label_font, width=15).pack(side=tk.LEFT, padx=5)
        self.low_freq_entry = ttk.Entry(low_freq_frame, width=10)
        self.low_freq_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(low_freq_frame, text="秒 (最小0.1)", font=self.label_font).pack(side=tk.LEFT, padx=5)
        
        # 孪生体参数设置
        twin_params_frame = ttk.LabelFrame(params_container, text="孪生体参数设置", padding="10")
        twin_params_frame.pack(fill=tk.X, padx=5, pady=10)
        
        # 平滑因子
        smooth_frame = ttk.Frame(twin_params_frame)
        smooth_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(smooth_frame, text="数据平滑因子:", font=self.label_font, width=15).pack(side=tk.LEFT, padx=5)
        self.smooth_entry = ttk.Entry(smooth_frame, width=10)
        self.smooth_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(smooth_frame, text="(0.01-0.99)", font=self.label_font).pack(side=tk.LEFT, padx=5)
        
        # 应用按钮
        apply_frame = ttk.Frame(params_container)
        apply_frame.pack(fill=tk.X, pady=20)
        
        self.apply_button = ttk.Button(
            apply_frame, 
            text="应用设置", 
            command=self.apply_parameters
        )
        # 修复：将side="center"改为side="top"，并使用anchor="center"实现居中效果
        self.apply_button.pack(side=tk.TOP, anchor="center", padx=10)
    
    def on_joint_changed(self, event):
        """关节选择变化时更新波形图"""
        self.update_joint_waveform()
    
    def on_emg_changed(self, event):
        """肌电通道选择变化时更新波形图"""
        self.update_emg_waveform()
    
    def update_joint_waveform(self):
        """更新关节角度波形图"""
        state = self.digital_twin.get_current_state()
        selected = self.joint_combobox.current()
        history = state['history']
        
        # 更新数据
        self.robot_joint_line.set_data(range(len(history['timestamps'])), 
                                      history['robot_joint_angles'][selected])
        self.twin_joint_line.set_data(range(len(history['timestamps'])), 
                                     state['high_freq_layer']['twin_joint_angles'][-len(history['timestamps']):] 
                                     if len(state['high_freq_layer']['twin_joint_angles']) >= len(history['timestamps']) 
                                     else state['high_freq_layer']['twin_joint_angles'])
        
        # 调整坐标轴范围
        self.joint_ax.relim()
        self.joint_ax.autoscale_view()
        
        # 刷新画布
        self.joint_fig.canvas.draw()
    
    def update_emg_waveform(self):
        """更新肌电信号波形图"""
        state = self.digital_twin.get_current_state()
        selected = self.emg_combobox.current()
        history = state['history']
        
        # 更新数据
        self.human_emg_line.set_data(range(len(history['timestamps'])), 
                                    history['human_emg_signals'][selected])
        self.twin_emg_line.set_data(range(len(history['timestamps'])), 
                                   state['low_freq_layer']['twin_emg_signals'][-len(history['timestamps']):] 
                                   if len(state['low_freq_layer']['twin_emg_signals']) >= len(history['timestamps']) 
                                   else state['low_freq_layer']['twin_emg_signals'])
        
        # 调整坐标轴范围
        self.emg_ax.relim()
        self.emg_ax.autoscale_view()
        
        # 刷新画布
        self.emg_fig.canvas.draw()
    
    def update_display(self):
        """更新界面显示的数据"""
        # 获取当前数字孪生状态
        state = self.digital_twin.get_current_state()
        
        # 更新关节角度
        for i in range(6):
            self.robot_joint_labels[i]['text'] = f"{state['high_freq_layer']['robot_joint_angles'][i]:.2f} °"
            self.twin_joint_labels[i]['text'] = f"{state['high_freq_layer']['twin_joint_angles'][i]:.2f} °"
        
        # 更新力矩输出
        for i in range(6):
            self.robot_torque_labels[i]['text'] = f"{state['high_freq_layer']['robot_torque_output'][i]:.2f} N·m"
            self.twin_torque_labels[i]['text'] = f"{state['high_freq_layer']['twin_torque_output'][i]:.2f} N·m"
        
        # 更新肌电信号
        for i in range(4):
            self.human_emg_labels[i]['text'] = f"{state['low_freq_layer']['human_emg_signals'][i]:.3f} mV"
            self.twin_emg_labels[i]['text'] = f"{state['low_freq_layer']['twin_emg_signals'][i]:.3f} mV"
        
        # 更新环境温度
        self.temp_label['text'] = f"{state['low_freq_layer']['environment_temp']:.1f} °C"
        
        # 更新更新频率
        self.high_freq_label['text'] = f"{state['update_frequencies']['high_freq_interval']*1000:.0f} ms"
        self.low_freq_label['text'] = f"{state['update_frequencies']['low_freq_interval']*1000:.0f} ms"
        
        # 更新最后更新时间
        high_time = time.strftime('%H:%M:%S', time.localtime(state['high_freq_layer']['last_updated']))
        self.high_time_label['text'] = high_time
        
        # 更新模型精度和版本
        self.accuracy_label['text'] = f"{state['parameters']['prediction_accuracy']:.1f} %"
        self.version_label['text'] = state['parameters']['model_version']
        
        # 更新参数输入框（显示当前值）
        self.high_freq_entry.delete(0, tk.END)
        self.high_freq_entry.insert(0, f"{state['update_frequencies']['high_freq_interval']:.2f}")
        
        self.low_freq_entry.delete(0, tk.END)
        self.low_freq_entry.insert(0, f"{state['update_frequencies']['low_freq_interval']:.1f}")
        
        self.smooth_entry.delete(0, tk.END)
        self.smooth_entry.insert(0, f"{state['parameters']['smoothing_factor']:.2f}")
        
        # 更新波形图
        self.update_joint_waveform()
        self.update_emg_waveform()
    
    def apply_parameters(self):
        """应用参数设置"""
        try:
            # 获取输入值
            high_freq = float(self.high_freq_entry.get())
            low_freq = float(self.low_freq_entry.get())
            smooth_factor = float(self.smooth_entry.get())
            
            # 应用设置
            self.digital_twin.adjust_update_frequencies(high_freq, low_freq)
            self.digital_twin.set_smoothing_factor(smooth_factor)
            
            messagebox.showinfo("设置成功", "参数已更新")
            self.update_display()
            
        except ValueError:
            messagebox.showerror("输入错误", "请输入有效的数字")
    
    def auto_update(self):
        """自动更新数据"""
        while self.running:
            # 在主线程中更新UI
            self.root.after(100, self.update_display)
            time.sleep(0.1)  # 100ms更新一次
    
    def close_application(self):
        """关闭应用程序"""
        self.running = False
        self.digital_twin.stop()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    # 确保中文显示正常
    root.option_add("*Font", "SimHei 10")
    digital_twin = DigitalTwinModule()
    app = DigitalTwinMonitor(root, digital_twin)
    root.mainloop()
