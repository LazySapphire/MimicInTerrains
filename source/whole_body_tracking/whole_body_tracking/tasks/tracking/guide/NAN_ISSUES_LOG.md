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
