# MicroDuck 步态验证 · 阶段 2

[English](README.en.md) · [实验报告](REPORT.md) · [来源及许可](THIRD_PARTY.md) · [独立复现记录](VERIFICATION-stage-2.md)

加入有界航向反馈后，六次配对仿真的峰值绝对偏航均低于 10°，原装和带壳各通过 3/3。起步仍慢，不同初态的速度波动明显。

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
python validate.py --case baseline --label repro_baseline --speed .3 --seeds 0 1 2 --heading-gain 2 --heading-limit .6
python validate.py --case shell --label repro_shell --speed .3 --seeds 0 1 2 --heading-gain 2 --heading-limit .6
python audit_heading.py --output heading-audit-local.json
```

每次仿真使用新的输出标签。归档结果见 [baseline_heading_20s](results/baseline_heading_20s/summary.json) · [shell_heading_20s](results/shell_heading_20s/summary.json)。实验为平地 CPU 仿真。

## 回放

- 原装与带壳 · [GIF](replay/paired_seed_0_1x.gif) · [逐帧图](replay/contact_sheet_seed_0.png)
- 航向反馈 · [GIF](replay/paired_seed_0_1x_heading.gif) · [逐帧图](replay/contact_sheet_seed_0_heading.png)

回放使用 Pollen Robotics 几何，展示仿真步态和测试壳，按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 分享。详见[署名与改动](THIRD_PARTY.md)。

若环境支持 MuJoCo OpenGL，可重新生成一组对比回放。命令为 `python replay.py --heading --output replay-local`。
