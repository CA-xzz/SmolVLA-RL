# SmolVLA-RL

[项目展示](https://ca-xzz.github.io/embodied-ai-research/smolvla-rl/) · [执行视频](https://ca-xzz.github.io/embodied-ai-research/smolvla-rl/#single-videos) · [复现指南](docs/reproduction.md)

基于 SmolVLA 和 LIBERO-10 的在线 PPO 后训练与成功概率价值规划。项目从公开 SFT 模型开始，分别训练单任务策略，再通过价值网络选择候选动作。默认使用四张 GPU。

## 方法

- **PPO 后训练**：冻结视觉语言主干，使用 Flow-SDE、并行环境采样和同步 PPO 更新动作专家与 critic。
- **同状态候选续跑**：固定 PPO 策略，从相同状态执行 4 个候选动作块，并继续运行至任务结束，以最终成功与否作为标签。
- **成功概率价值网络**：训练 3 个轻量网络，结合轨迹分类、候选分类和候选排序目标，预测当前观测与候选动作对应的成功概率。
- **K=4 动作选择**：计算各成员的平均成功概率，执行评分最高的候选动作，获得新观测后继续决策。

## 结果

以下数据来自[项目展示页的单任务实验](https://ca-xzz.github.io/embodied-ai-research/smolvla-rl/#single-task)。三个任务分别训练独立 PPO 策略，每种方法在每个任务上评测 50 回合。

| 任务 | SFT | PPO | PPO＋价值规划（K=4） |
| --- | --- | --- | --- |
| 任务 6：白杯放盘，布丁放到盘子右侧 | 36%（18/50） | 44%（22/50） | 48%（24/50） |
| 任务 0：汤罐与番茄酱放入篮子 | 38%（19/50） | 48%（24/50） | 54%（27/50） |
| 任务 4：两只杯子分别放到盘子上 | 48%（24/50） | 60%（30/50） | 64%（32/50） |
| 合计 | 40.7%（61/150） | 50.7%（76/150） | 55.3%（83/150） |

展示页中，加入价值规划后比 PPO 多完成 7 个回合；任务 0 和任务 4 相对 SFT 均提高 16 个百分点。训练曲线和同场景执行视频见[项目展示页](https://ca-xzz.github.io/embodied-ai-research/smolvla-rl/)。

展示页的规划说明包含候选替换条件；本仓库公开成功概率最高分选择版本。表中数值对应展示页记录，运行本仓库所得结果由统一评测流程生成。十任务联合训练数据见[联合训练结果](https://ca-xzz.github.io/embodied-ai-research/smolvla-rl/#joint-training)。

## 安装

环境：Linux、Python 3.11、PyTorch 2.7.1、LeRobot 0.4.4、MuJoCo 3.3.7、robosuite 1.4.1 和 EGL。参考硬件为 4 × NVIDIA RTX A6000 48 GB。

```bash
git clone https://github.com/CA-xzz/SmolVLA-RL.git
cd SmolVLA-RL
bash scripts/setup.sh
source scripts/env.sh
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python scripts/download_models.py
```

安装脚本创建 `.venv`，安装依赖与 LIBERO，并下载仿真资源。使用其他 Python 路径时，可设置 `PYTHON=/path/to/python3.11 bash scripts/setup.sh`。系统 NVIDIA 驱动需支持 EGL 无头渲染。

依赖版本见 [requirements-runtime.txt](requirements-runtime.txt)，模型与资源版本固定在 [upstream.lock.json](upstream.lock.json)。基础模型使用 [lerobot/smolvla_libero](https://huggingface.co/lerobot/smolvla_libero)。仓库不包含权重、轨迹或原始实验文件。

## 运行

每个新终端先执行 `source scripts/env.sh`。默认独立训练任务 6、0、4，每个任务训练 20 轮 PPO，共 5,120 条轨迹；随后完成 checkpoint 选择、候选续跑、价值网络训练和三种方法的统一评测。

```bash
# 检查配置。
python -m smolvla_rl.reproduce --output runs/reproduce --check

# 执行完整流程。
python -m smolvla_rl.reproduce --output runs/reproduce
```

PPO 参数见 [configs/ppo.yaml](configs/ppo.yaml)，任务、GPU 编号及采样预算见 [configs/reproduce.yaml](configs/reproduce.yaml)。分阶段运行、恢复规则、数据划分、随机种子和模型导出见[复现指南](docs/reproduction.md)。生成的模型、轨迹和评测结果保存在本地 `runs/` 目录。

## 目录

```text
src/smolvla_rl/     PPO、环境、候选续跑、价值网络、评测与复现入口
configs/           PPO 参数与完整复现配置
scripts/           安装、资源下载、策略导出与分片评测工具
docs/              复现协议和运行说明
```

## 许可与引用

代码采用 [Apache-2.0](LICENSE) 许可证。Flow-SDE、PPO 和 value head 的实现参考 RLinf，改编文件保留版权声明，详情见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型和仿真资源遵循各自上游许可。

相关工作：[SmolVLA](https://arxiv.org/abs/2506.01844)、[LeRobot](https://github.com/huggingface/lerobot)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[RLinf](https://github.com/RLinf/RLinf)。贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
