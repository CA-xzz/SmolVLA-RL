# SmolVLA-RL

在 LIBERO-10 上使用 PPO 微调 SmolVLA，并训练成功概率价值网络，从 4 个候选动作块中选择预测成功率最高的动作。

仓库包含核心实现、最终配置、复现入口和安装工具。预训练模型从上游下载；训练得到的权重、轨迹、日志、评测结果和图表保存在本地。

## 方法

1. **PPO 微调**：从公开的 SmolVLA LIBERO SFT 模型开始，冻结视觉语言主干，训练动作专家和 critic。Flow-SDE 提供训练时的随机动作与概率，使用四卡同步 PPO 更新。
2. **同状态候选续跑**：固定选出的 PPO 策略，采集母轨迹，在其中一个决策状态生成 4 个候选动作块。重放相同前缀后分别执行候选动作，再由 PPO 完成任务，以最终是否成功作为标签。候选 0 对应原 PPO 动作，并检查其续跑是否与母轨迹一致。
3. **成功概率价值网络**：输入冻结的观测特征和候选动作，输出任务成功概率。3 个成员按母轨迹组进行 bootstrap 采样，先训练轨迹 BCE，再联合训练轨迹 BCE、候选 BCE 和成功/失败候选之间的排序损失。
4. **K=4 规划**：每次决策选择 3 个成员平均成功概率最高的候选动作。PPO 基准动作与额外候选使用独立随机数流。

## 环境与安装

运行环境为 Linux、Python 3.11、支持 CUDA 的 NVIDIA GPU 和可用的 EGL 无头渲染。默认配置使用 4 张 GPU，参考运行硬件为 4 × NVIDIA RTX A6000 48 GB。模型、仿真资源和每轮 checkpoint 需要本地存储空间；可按任务分别运行以控制占用。

```bash
git clone https://github.com/CA-xzz/SmolVLA-RL.git
cd SmolVLA-RL
bash scripts/setup.sh
source scripts/env.sh
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python scripts/download_models.py
```

`setup.sh` 创建 `.venv`，安装固定版本的依赖、LeRobot 和 LIBERO，下载仿真资源并生成运行路径配置。若 Python 命令不同，可使用 `PYTHON=/path/to/python3.11 bash scripts/setup.sh`。

主要依赖为 PyTorch 2.7.1、LeRobot 0.4.4、MuJoCo 3.3.7 和 robosuite 1.4.1。完整版本见 [requirements-runtime.txt](requirements-runtime.txt)。模型与 LIBERO 资源的上游版本固定在 [upstream.lock.json](upstream.lock.json)：

- [lerobot/smolvla_libero](https://huggingface.co/lerobot/smolvla_libero)：SFT 模型及归一化参数。
- [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)：主干配置与 tokenizer；策略权重由 SFT 模型提供。
- [RLinf/LIBERO-assets](https://huggingface.co/datasets/RLinf/LIBERO-assets)：仿真场景资源。

每个新终端先执行 `source scripts/env.sh`。训练和评测默认使用本地模型及离线日志。EGL 需由系统 NVIDIA 驱动提供；容器应开放 GPU 的计算与图形能力。

## 完整复现

默认独立训练任务 6、0、4。任务编号、物理 GPU 编号、采样预算和价值网络参数见 [configs/reproduce.yaml](configs/reproduce.yaml)，PPO 参数见 [configs/ppo.yaml](configs/ppo.yaml)。所有命令均在仓库根目录执行。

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

## 目录

```text
src/smolvla_rl/     PPO、仿真环境、候选续跑、成功概率价值网络、评测与复现入口
configs/           最终 PPO 配置与完整复现配置
scripts/           安装、资源下载、策略导出与分片评测工具
.github/workflows/ 安装、配置和入口检查
```

## 许可与引用

项目代码采用 [Apache-2.0](LICENSE) 许可证。算法实现参考 RLinf 的 Flow-SDE、PPO 和 value head；改编文件保留版权声明，详情见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。预训练模型和仿真资源遵循各自上游许可。

相关工作：[SmolVLA](https://arxiv.org/abs/2506.01844)、[LeRobot](https://github.com/huggingface/lerobot)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[RLinf](https://github.com/RLinf/RLinf)。问题反馈和贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
