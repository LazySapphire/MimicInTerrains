# NaN 历史问题日志

本文档用于记录训练/推理过程中出现过的 NaN/Inf 问题、定位线索与解决方案。

## 记录模板
- 日期：
- 任务/配置：
- 触发场景：
- 日志摘要：
- 非法值位置：
- 根因分析：
- 修复方案：
- 结果验证：
- 备注：

## 历史记录
- 日期：2026-02-28
- 任务/配置：G1 Rough（DepthVisionActorCritic）
- 触发场景：训练中同一 env 连续触发 NaN/Inf
- 日志摘要：`obs.critic` 存在非有限值，`nonfinite_idx=[58,59,60]`
- 非法值位置：`obs.critic[58:60]`，对应 `motion_anchor_pos_b`
- 根因分析：`motion_anchor_pos_b` 计算输入之一出现 NaN/Inf（`robot_anchor_pos_w` / `robot_anchor_quat_w` / `anchor_pos_w` / `anchor_quat_w`）
- 修复方案：新增 NaN 日志索引输出；对地形 heightmap 输出增加 `nan_to_num`；调整 NaNGuard 策略（输入 NaN 置零继续，动作 NaN reset）
- 结果验证：待复测
- 备注：同一 env 重复触发，倾向输入状态异常

- 日期：2026-02-28
- 任务/配置：play.sh / Tracking-Play-G1-Wo-State-Estimation-v0
- 触发场景：play 推理阶段第 1 步 actions 全量 NaN
- 日志摘要：actions 全量非有限（env_id=0,1），连续触发至阈值中断
- 非法值位置：`actions[0:28]`（全部）
- 根因分析：推理前观测可能未初始化或包含 NaN（`env.get_observations()` 未走 reset 流程），导致 policy 直接输出 NaN；也需排查 checkpoint/normalizer 不匹配
- 修复方案：推理前调用 `env.reset()` 并检查 obs 有限性；必要时对 `get_observations` 做 NaN 兜底；核对 load_run/vision_type 与训练配置一致
- 结果验证：待复测
- 备注：该问题在 step=1 即出现，倾向初始化/输入侧问题

- 日期：2026-03-01
- 任务/配置：play.sh / Tracking-Play-G1-Wo-State-Estimation-v0
- 触发场景：play 推理阶段第 1 步 actions 全量 NaN
- 日志摘要：policy 参数与 heightmap embedding/actor/critic 权重含 NaN；actor_obs 非有限区间集中在 heightmap embedding 输出
- 非法值位置：policy 参数（std/heightmap_embedding/actor/critic 多个权重），actor_obs 非有限索引从 154 开始
- 根因分析：checkpoint 已含非有限权重（训练过程数值发散或保存时已污染），输入 obs 本身是有限的
- 修复方案：更换较早的稳定 checkpoint 或重新训练；建议训练保存前增加参数非有限检查
- 结果验证：待复测
- 备注：obs 全有限，normalizer 也未引入 NaN，问题集中在模型权重

- 日期：2026-03-03
- 任务/配置：G1 Rough（terrain reset + adapt_ref_height）
- 触发场景：环境重置到新地形后，机器人初始高度沿用旧地形高度，快速触发高度跟踪终止
- 日志摘要：大量 env 在 reset 后短时间内连续 termination，训练快速崩溃
- 非法值位置：高度初始化链路（`MotionCommand.reset` / `_resample_command` / `_ground_height_current`）
- 根因分析：
  - `MotionCommand.reset()` 中先调用 `super().reset()`，导致 `_resample_command()` 可能使用上个 episode 残留的 `_height_residual_filtered`；
  - 随后又用 `robot_anchor_pos_w` 估算 reset 高度，而该时刻可能尚未 `sim.forward()`，读取到旧状态，覆盖了新地形高度。
- 修复方案：
  - 在 `super().reset()` 前先清空 residual/valid，防止残留残差参与重采样；
  - reset 初始化 `z_terr_ref` 改为使用本次 `_resample_command()` 已写入的 `_ground_height_current`；
  - `adapt_ref_height` 下对 `valid=False` 环境补充按当前地形查询高度回退逻辑（`_resample_command` 与 `_update_ground_heights`）。
- 结果验证：待复测
- 备注：该问题属于 reset 时序与数据来源冲突，不是单纯 raycast 精度问题
