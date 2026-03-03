# sim2sim Structure

`sim2sim/` 按功能拆分为以下模块，便于长期维护：

- `models/`: 模型资产文件（如 `policy.onnx`）
- `vision/`: 视觉相关处理（深度图可视化、归一化等）
- `terrain/`: 地形构建与地形资源生成
- `control/`: 策略推理与控制逻辑（ONNX + PD）
- `demo.py`: 主入口与运行流程编排
- `config.py`: 统一配置
- `motion.py`: 动作数据读取与回放工具

## 兼容层

为减少迁移成本，保留了以下兼容导入入口：

- `sim2sim/depth_viewer.py` -> `sim2sim/vision/depth_viewer.py`
- `sim2sim/terrains.py` -> `sim2sim/terrain/terrains.py`
- `sim2sim/policy.py` -> `sim2sim/control/policy_runner.py`

新代码建议直接使用新目录下的模块导入。
