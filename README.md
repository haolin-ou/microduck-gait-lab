# Microduck HD1910 自训

## 第二阶段训练结果

[下载 63000 模型包](release/63000/walk.zip) · [360 项仿真报告](release/63000/walk.sweep.json) · [历次模型与复测记录](release/README.md)

两组均已训练到第 64,000 轮。第二组第 63,000 轮成绩最高，扩展仿真通过 **351/360（97.5%）**，零重置。基础仿真两次均通过 45/45。普通推扰通过 180/180，强推通过 171/180。未通过的 9 项包括直行 4 项、左转 4 项、右转 1 项。该模型尚未实机验证。

| 检查点 | 站立 | 直行 | 左转 | 右转 | 停止 | 通过数 | 平均恢复 | 最大倾角 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [53673](release/53673/) | 72 | 54 | 60 | 53 | 71 | 310/360 | 0.460 秒 | 16.04° |
| [59000](release/59000/) | 72 | 67 | 66 | 69 | 72 | 346/360 | 0.393 秒 | 17.11° |
| [60000](release/60000/) | 72 | 64 | 69 | 70 | 72 | 347/360 | 0.380 秒 | 15.45° |
| [62000](release/62000/) | 72 | 68 | 65 | 72 | 72 | 349/360 | 0.379 秒 | 14.64° |
| [63000](release/63000/) | 72 | 68 | 68 | 71 | 72 | **351/360** | 0.366 秒 | 15.89° |

每个动作满分 72。与 53673 相比，63000 多通过 41 项。与第一组 62000 相比，左转多过 3 项，右转少过 1 项，最大倾角增加 1.25°。[查看两组全部 10 个检查点及评测](release/final/README.md)。

## 上一版模型实机录像

以下 4 段原声录像展示上一版模型在实体鸭子上的表现，包含跌倒和人工扶正。点击预览可打开完整 MP4。

<p align="center"><a href="media/physical-tests/carpet-wide.mp4"><img src="media/physical-tests/walk.gif" width="600" alt="上一版模型在地毯上行走的全景"></a><br><a href="media/physical-tests/carpet-wide.mp4">地毯行走全景（59 秒）</a></p>

| [近距离动作与扶正（56 秒）](media/physical-tests/carpet-close.mp4) | [地毯移动与转向（46 秒）](media/physical-tests/carpet-turn.mp4) | [桌面短距离移动（8 秒）](media/physical-tests/desktop.mp4) |
| :---: | :---: | :---: |
| [![近距离动作与扶正](media/physical-tests/carpet-close.gif)](media/physical-tests/carpet-close.mp4) | [![地毯移动与转向](media/physical-tests/carpet-turn.gif)](media/physical-tests/carpet-turn.mp4) | [![桌面短距离移动](media/physical-tests/desktop.gif)](media/physical-tests/desktop.mp4) |

## 训练环境和早期实验

第一次试跑使用平地行走任务，包含 HD1910 齿隙，固定种子 42。使用参考骨架、舵机参数和默认质量配置。64 个并行环境跑 5 轮，用于检查 2080 Ti 上的训练链路。

在 Ubuntu WSL2 下准备 `uv`，将 [Pollen Robotics 训练引擎](https://github.com/pollen-robotics/microduck_rl) 的 `8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec` 检出到 `~/microduck-training-studio/engines/official_0151`。启动脚本还需要同级的 [kissqy 训练中控 R1.5.27](https://kissqy.github.io/Microduck-kissqy/build/advanced.html) 源码目录。

在工作区根目录运行 `bash microduck-own-training/run-smoke.sh`。模型和 TensorBoard 日志写入训练引擎的 `logs/rsl_rl/`。启动时会先执行 CUDA 张量运算。5 轮短测通过后，会按同一配方运行 1024 个并行环境、60 轮的测速。预热后的每轮耗时写入 benchmark.local.log，可结合显存占用选择正式训练的并行数。

正式训练使用 4096 个并行环境，从零训练 50000 轮。配置为 walk-training-2080ti.json，选型的实测结果见 walk-benchmark-result.json。WSL 中运行 bash run-walk-training.sh walk-training-2080ti.json 可启动该配方。

训练进行时可运行 bash verify-walk-checkpoint.sh 1000，等待第一个检查点，然后用 CPU 导出 ONNX 并执行五阶段平地评估。仿真验收覆盖三个随机种子的站立、前进、左右转向和停止。实机验收需另行核对固件和标定。

验收门槛保持固定：在三个种子上检查站立、前进、左右转向和停步。每次要求零复位、重力方向对齐至少 0.75、前进和横向平均绝对速度误差不超过 0.08 m/s、转向误差不超过 0.25 rad/s。

第一段续训将线速度奖励由 2 提到 3。第 51,998 号检查点仍为 6/15，但三种动态命令的横向误差降至约 0.13–0.14 m/s，详细记录见 release/finetune-linvel3-evaluation.json。当前实验将奖励提高到 5，另保留独立的横向奖励实现，供原验收仍报告横向误差超标时使用。
