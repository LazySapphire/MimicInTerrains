# 本项目深度视觉实现方案（对照 instinctlab + instinct_rl，已进入落地阶段）

> 进展说明：本方案中的 MVP 已实现，并升级为**头/背双相机**版本。  
> 详细实现与接口说明请查看：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/guide/DEPTH_VISION_GUIDE.md`。

## 0. 结论先行

可以实现，且当前项目已经具备 80% 的基础条件：

- 有 IsaacLab ManagerBased 环境与可扩展 scene/observation 架构（当前落地为固定双相机方案）；
- 已有“视觉分支 + CNN 编码 + actor 融合 + ONNX 导出”的完整先例（heightmap）；
- 缺的是“深度相机传感器 + 深度观测项 + 深度编码器分支”。

建议先走 **MVP 路线**：在本项目保留 rsl_rl，新增深度相机与 depth-CNN 分支，不先引入 instinct_rl。

---

## 1. 来自 instinctlab / instinct_rl 的关键做法（提炼）

1) instinctlab（环境侧）  
- 用 raycast 深度（`distance_to_image_plane`），不是 RGB 渲染；  
- 深度会做归一化/裁剪/噪声，并可叠历史帧；  
- 观测以独立项给策略（如 `depth_image`）。

2) instinct_rl（策略侧）  
- 环境输出扁平化观测；  
- 按组件切片并 reshape 回 `[B, C, H, W]`；  
- `Conv2dHead` 编码后与本体状态拼接，再进 actor/critic MLP。

这两部分本质是“**传感器侧生成深度 + 策略侧视觉编码融合**”的解耦设计。

---

## 2. 本项目现状与可复用能力

可直接复用：

- 场景配置入口：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`
- 视觉分组与策略拼接机制：`source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py`
- CNN 编码 actor：`source/whole_body_tracking/whole_body_tracking/utils/heightmap_actor_critic.py`
- ONNX 导出包装：`source/whole_body_tracking/whole_body_tracking/utils/exporter.py`

当前短板：

- 没有深度相机 sensor（只有 terrain heightmap 采样）；
- 没有 depth observation term；
- actor 仅支持 `heightmap` 分支，不支持 `depth_image` 分支；
- 训练脚本默认不会因为深度任务自动打开 camera 渲染（若使用渲染相机需要处理）。

---

## 3. 建议实施方案（MVP -> 增强）

## 3.1 MVP（建议先做）

目标：快速在本项目跑通“深度图参与策略训练”。

### A. 传感器层（Scene）

在 `MySceneCfg` 新增深度相机（优先 raycast depth）：

- 挂载到 `torso_link`（或 head link）；
- 输出 `distance_to_image_plane`；
- 分辨率建议 `18x32`（raycast 直接输出）；
- 深度范围按当前实现：头部 `[1.2, 2.0]`，背部 `[0.8, 1.6]`；
- update_period 与控制周期对齐（`sim.dt * decimation`）。

### B. 观测层（MDP）

在 `mdp/observations.py` 新增函数（建议自定义，不依赖外部 helper）：

- 读取 sensor 输出；
- 深度裁剪、归一化；
- 变为固定尺寸（`18x32`）；
- 最终 flatten 为 `(N, 576)`，作为独立组 `depth`。

在 `tracking_env_cfg.py` 新增 `DepthCfg(ObsGroup)`，并在 `obs_groups["policy"]` 里可开关接入。

### C. 策略层（ActorCritic）

在 `heightmap_actor_critic.py` 基础上扩展为通用视觉版（当前实现为 `DepthVisionActorCritic`，固定双相机）：

- 保留 `heightmap` 分支兼容；
- 新增 `depth_head` / `depth_back` 分支（Conv2d encoder，权重独立）；
- 输入 reshape：`(N, 18*32) -> (N,1,18,32)`；
- depth embedding（如 64 维）与 proprio 拼接送入 actor MLP；
- critic 可先不接 depth（先对齐 instinctlab 的 policy-only 视觉路线）。

### D. runner 与配置层

- 在 `my_on_policy_runner.py` 增加 depth 模式同步逻辑（off/on）；
- 在 `rsl_rl_ppo_cfg.py` 增加 depth encoder 参数；
- 在 `terrain_env_cfg.py` 增加 `visual_depth_mode`。

### E. 导出层

- 扩展 `exporter.py`：ONNX wrapper 支持 depth 分组切分与 encoder 前向。

---

## 3.2 增强版（第二阶段）

1) 加历史帧：`k x 18 x 32`（如 4~8 帧）  
2) 加延迟采样（仿真时延鲁棒性）  
3) 加深度噪声链（高斯、近距离失真、空洞伪影）  
4) 再考虑移植 instinctlab 的 `NoisyGroupedRayCasterCamera`（这一步成本最高）。

---

## 4. 最小改动清单（按文件）

- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`  
  新增 depth camera + `ObservationsCfg.DepthCfg`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/terrain_env_cfg.py`  
  新增 `visual_depth_mode`
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/observations.py`  
  新增深度图读取/预处理/flatten 函数
- `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py`  
  新增 depth encoder 配置项
- `source/whole_body_tracking/whole_body_tracking/utils/depth_vision_actor_critic.py`  
  新增 `DepthVisionActorCritic`
- `source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py`  
  增加 depth 开关与维度对齐逻辑
- `source/whole_body_tracking/whole_body_tracking/utils/exporter.py`  
  ONNX 导出支持 depth encoder

---

## 5. 参数起步建议

- depth 输入：`2 x (1 x 18 x 32)`（头/背）
- depth encoder：`channels=[16,32,32]`, `kernels=[5,3,3]`, `strides=[2,2,1]`, `latent=64`
- 深度范围：头部 `[1.2, 2.0]` / 背部 `[0.8, 1.6]`，归一化到 `[0,1]`
- 先不开历史帧（单帧先跑通）
- 训练初期将 `num_envs` 从 4096 降到 1024~2048 做稳定性验证

---

## 6. 风险与注意点

1) 如果使用渲染相机（非 raycast），训练启动需确保 camera 渲染已启用；  
2) depth 分辨率和历史帧会显著增加显存与吞吐压力；  
3) ONNX 导出必须和训练侧完全一致（分组顺序、reshape 规则）；  
4) 若要精确复刻 instinctlab 的“机器人自遮挡 + mesh 名映射”，需额外移植 grouped raycaster 相关模块。

---

## 7. 推荐落地顺序

1. 先做单帧 depth + policy-only depth encoder（MVP）；  
2. 跑通训练/回放/导出；  
3. 再加历史帧与噪声；  
4. 最后评估是否值得迁移 instinctlab 的 grouped/noisy 相机全套实现。
