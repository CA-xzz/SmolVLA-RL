# 参与贡献

问题反馈和修改建议请提交至 [GitHub Issues](https://github.com/CA-xzz/SmolVLA-RL/issues)，附上复现命令、相关配置、依赖版本和最小错误信息。

提交修改前，请检查源码、命令入口和配置：

```bash
python -m compileall -q src scripts
python -m smolvla_rl.reproduce --output runs/config-check --check
```

修改训练、采样或环境行为时，应使用本地验证确认概率重算、梯度、随机数流和终止处理符合预期。在 Pull Request 中说明行为变化、使用的验证方式及其结果，并同步更新相关文档。

公开提交包含核心源码、最终配置、必要工具和文档。实验过程脚本、测试产物、模型权重、轨迹、结果、日志和图表保存在本地忽略目录。

贡献采用 Apache-2.0 许可证。改编第三方代码时，请保留原始版权与许可声明。
