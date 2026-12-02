# 复现指南

环境安装和项目介绍见 [README](../README.md)。以下命令均在仓库根目录执行。

## 运行流程

默认独立训练任务 6、0、4。任务编号、物理 GPU 编号、采样预算和价值网络参数见 [configs/reproduce.yaml](../configs/reproduce.yaml)，PPO 参数见 [configs/ppo.yaml](../configs/ppo.yaml)。所有命令均在仓库根目录执行。

```bash
# 检查配置，无需加载模型或启动训练。
python -m smolvla_rl.reproduce --output runs/reproduce --check

# 依次执行全部阶段。
python -m smolvla_rl.reproduce --output runs/reproduce
```

入口自动生成清单与随机种子，完成以下阶段：

| 阶段 | 操作 |
| --- | --- |
| `prepare` | 固定配置、源码摘要、运行依赖和初始状态清单 |
| `train` | 各任务从 SFT 独立训练 20 轮 PPO |
| `select` | 在验证初始状态上评测第 18、19、20 轮，选出 PPO checkpoint |
| `collect` | 固定 PPO，采集母轨迹和同状态候选续跑 |
| `value` | 训练并选择成功概率价值网络 |
| `evaluate` | 在同一测试清单上评测 SFT、PPO、PPO + K=4，并生成配对比较 |

可按顺序分阶段执行，例如：

```bash
python -m smolvla_rl.reproduce --output runs/reproduce --stage prepare
python -m smolvla_rl.reproduce --output runs/reproduce --stage train
python -m smolvla_rl.reproduce --output runs/reproduce --stage select
python -m smolvla_rl.reproduce --output runs/reproduce --stage collect
python -m smolvla_rl.reproduce --output runs/reproduce --stage value
python -m smolvla_rl.reproduce --output runs/reproduce --stage evaluate
```

重复执行时，已完成的阶段会复用已有输出；PPO 从最近的完整 checkpoint 续训，候选续跑按母轨迹组恢复。未完成的评测目录和价值训练目录需先移走，再重跑对应阶段。修改配置或源码后应使用新的输出目录。

若只运行一个任务，将 `tasks` 改为该任务列表。减少 `collection_shards` 或 `evaluation_shards` 可降低采样与评测的并发占用。修改 GPU 数量时，也应修改 PPO 的 `world_size` 并满足 batch 整除约束；这会改变训练的并行数和随机数使用方式。复现默认协议应保留四卡设置及原始预算。

## 默认协议

| 项目 | 配置 |
| --- | --- |
| PPO 预算 | 每任务 20 轮，每轮 64 个环境 × 4 次 rollout，共 5,120 条轨迹 |
| 动作与时限 | 每次执行 10 步动作，5 步去噪，每条轨迹最多 520 步 |
| PPO 更新 | 每轮 1 个 epoch，全局 batch 512，每卡 microbatch 64，梯度累积 2 次 |
| 优势与裁剪 | 各 rank 内标准化；PPO clip 0.1；actor、critic 分别裁剪梯度，阈值 1.0 |
| 学习率 | actor 1e-6、critic 1e-4，余弦衰减至初始值的 0.1 |
| 回报 | 动作块级折扣，γ=0.99，GAE λ=0.98，终止后不 bootstrap |
| PPO 选择 | 第 18、19、20 轮各评测 50 条；依次比较成功数、总执行步数、轮次 |
| 候选采样 | 每任务 1,024 条母轨迹，每条生成 4 个候选续跑 |
| 价值网络 | 3 个成员，隐藏层宽度 256；轨迹预训练最多 60 epoch，联合训练最多 40 epoch |
| 价值网络早停 | 轨迹验证 BCE 连续 8 轮不改善；候选选择指标连续 10 轮不改善 |
| 正式评测 | 每任务、每方法 50 条轨迹，K=4 使用平均预测概率的 argmax |

对于默认 LIBERO-10 的 50 个初始状态，测试使用编号 0–24，PPO 训练、checkpoint 选择和候选采样使用 25–49。价值网络按初始状态划分：34、40、41、44、45 用于验证，其余训练状态用于拟合。默认形成 819 个训练母轨迹组和 205 个验证组，每组包含母轨迹与 4 条候选续跑。价值网络验证集独立于其拟合数据，但来自 PPO 的训练状态池。

PPO 随机种子为 42；候选采样的模型种子为 1234，episode 种子为 `2100000 + task_id × 100000 + parent_index`。checkpoint 验证种子为 `800000 + task_id × 10000 + trial`，正式测试种子为 `1234 + task_id × 10000 + trial`。所有评测使用新建环境重置，并记录初始状态及实际重置后的状态摘要。

价值网络从随机初始化开始，动作范围由公开 SFT 模型的归一化参数计算。完整流程无需已有 PPO 权重、旧价值网络或历史实验目录。相同依赖和配置可以复现训练与评测流程；GPU 型号、驱动和数值误差可能使最终轨迹及指标存在差异。

## 输出与模型使用

运行目录按任务保存：

```text
runs/reproduce/
├── plan.json
└── task-<id>/
    ├── config.json
    ├── test-manifest.json
    ├── validation-manifest.json
    ├── ppo/checkpoints/
    ├── checkpoint-selection.json
    ├── collection-manifest.json
    ├── collection/groups/
    ├── outcome/best.pt
    ├── evaluation/{sft,ppo,ppo-value}/
    └── comparison/
```

`checkpoint-selection.json` 记录选中的 PPO 文件；`outcome/best.pt` 保存价值网络集成。评测目录包含逐 episode 记录，比较目录包含成功率、按初始状态聚类的置信区间和配对比较。分片并发评测的耗时用于记录该运行过程，单模型延迟应在独占 GPU 时单独测量。

可将训练 checkpoint 导出为 LeRobot 策略目录：

```bash
python scripts/export_policy.py \
  --checkpoint runs/reproduce/task-6/ppo/checkpoints/step_<实际步数>.pt \
  --output models/exported-policy
```

导出目录包含策略配置、权重和归一化处理器。K=4 规划还需使用对应的 `outcome/best.pt`。各模块参数可通过 `python -m smolvla_rl.<模块名> --help` 查看。
