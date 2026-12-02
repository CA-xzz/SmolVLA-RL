# 第三方来源

本项目代码采用 [Apache-2.0](LICENSE) 许可证。下列依赖、模型和仿真资源由安装或下载步骤获取，其许可由各上游项目规定。

| 来源 | 用途 | 许可或来源说明 |
|---|---|---|
| [LeRobot](https://github.com/huggingface/lerobot/tree/v0.4.4) | SmolVLA 网络、预处理与权重加载 | Apache-2.0，固定版本 0.4.4 |
| [RLinf](https://github.com/RLinf/RLinf/tree/8e7e8601f267333d6abd0e2654f32b0281ec51b8) | Flow-SDE、PPO、价值头及渲染处理参考 | Apache-2.0 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) / [RLinf LIBERO](https://github.com/RLinf/LIBERO) | 任务、仿真环境与初始状态 | MIT；安装分发版本为 `rlinf-libero==0.1.3` |
| [LIBERO assets](https://huggingface.co/datasets/RLinf/LIBERO-assets) | 仿真网格、纹理与场景 | 按资源仓库所附许可使用 |
| [lerobot/smolvla_libero](https://huggingface.co/lerobot/smolvla_libero) | 初始策略与归一化统计 | 按模型仓库所附许可使用 |
| [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | 视觉语言模型配置与分词器 | 按模型仓库所附许可使用 |

`src/smolvla_rl/policy.py` 中的 Flow-SDE 转移和 `value_head.py` 中的价值头参考并适配了上述 RLinf 固定版本。PPO 损失、优势归一化及中间帧渲染处理也参考该版本。相关来源声明见 [NOTICE](NOTICE)。本仓库的训练入口与环境管理由 `smolvla_rl` 提供。

模型和资源版本记录于 [upstream.lock.json](upstream.lock.json)。下载的第三方文件保存在被 Git 忽略的目录中。
