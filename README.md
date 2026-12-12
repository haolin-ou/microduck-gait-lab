# Microduck HD1910 自训

第一次试跑使用平地行走任务，包含 HD1910 齿隙，固定种子 42。使用参考骨架、舵机参数和默认质量配置。64 个并行环境跑 5 轮，用于检查 2080 Ti 上的训练链路。

在 Ubuntu WSL2 下准备 `uv`，将 [Pollen Robotics 训练引擎](https://github.com/pollen-robotics/microduck_rl) 的 `8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec` 检出到 `~/microduck-training-studio/engines/official_0151`。启动脚本还需要同级的 [kissqy 训练中控 R1.5.27](https://kissqy.github.io/Microduck-kissqy/build/advanced.html) 源码目录。

在工作区根目录运行 `bash microduck-own-training/run-smoke.sh`。模型和 TensorBoard 日志写入训练引擎的 `logs/rsl_rl/`。启动时会先执行 CUDA 张量运算。5 轮短测通过后，会按同一配方运行 1024 个并行环境、60 轮的测速。预热后的每轮耗时写入 benchmark.local.log，可结合显存占用选择正式训练的并行数。

正式训练使用 4096 个并行环境，从零训练 50000 轮。配置为 walk-training-2080ti.json，选型的实测结果见 walk-benchmark-result.json。WSL 中运行 bash run-walk-training.sh walk-training-2080ti.json 可启动该配方。

训练进行时可运行 bash verify-walk-checkpoint.sh 1000，等待第一个检查点，然后用 CPU 导出 ONNX 并执行五阶段平地评估。仿真验收覆盖三个随机种子的站立、前进、左右转向和停止。实机验收需另行核对固件和标定。
