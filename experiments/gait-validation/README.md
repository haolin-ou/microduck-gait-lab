# MicroDuck 步态验证 · 阶段 1

[English](README.en.md) · [实验报告](REPORT.md) · [来源及许可](THIRD_PARTY.md) · [独立复现记录](VERIFICATION-stage-1.md)

原装与 20 g 带壳模型在平地仿真中各通过 3/3。偏航率命令为零时，两组均明显向右转。带壳速度略降，支撑脚滑移增加。

## 复现

在本目录使用 Python 3.13，按终端类型激活环境。项目附带固定版本的策略、MJCF、所需 STL 网格与 BAM 运行文件。

```text
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux (POSIX shell)
# . .venv/bin/activate
python -m pip install -r requirements.txt
python verify_checksums.py
```

```text
python -m unittest -v
python validate.py --case baseline --label repro_baseline --speed .3 --seeds 0 1 2
python validate.py --case shell --label repro_shell --speed .3 --seeds 0 1 2
```

每次仿真使用新的输出标签。归档结果见 [baseline_20s](results/baseline_20s/summary.json) · [shell_initial_20s](results/shell_initial_20s/summary.json)。实验为平地 CPU 仿真。

## 回放

- 原装与带壳 · [GIF](replay/paired_seed_0_1x.gif) · [逐帧图](replay/contact_sheet_seed_0.png)

回放使用 Pollen Robotics 几何，展示仿真步态和测试壳，按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 分享。详见[署名与改动](THIRD_PARTY.md)。

若环境支持 MuJoCo OpenGL，可重新生成一组对比回放。命令为 `python replay.py --output replay-local`。
