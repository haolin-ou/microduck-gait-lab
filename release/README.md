# HD1910 平地行走模型

## 53305 · 增强推扰实验版

[实验模型](53305/walk.zip) · [训练配置](../walk-stage2-pair-2080ti.json) · [平地报告](53305/walk.gait-evaluation.json) · [普通推扰](53305/walk.push-evaluation.json) · [增强推扰](53305/walk.strong-push-evaluation.json) · [基线增强推扰](53305/baseline-53304.strong-push-evaluation.json)

从 53304 续训 2 轮。随机推扰间隔 2–4 秒，水平两轴各 ±0.40 m/s。使用 evaluate-walk.py 的 --strong-push 选项复测 0.40 m/s 定向扰动。两档推扰用相同的启动种子、方向和时间。平地测试沿用原始流程，启动环境可能有波动。

| 版本 | 平地 | 0.25 m/s 推扰 | 0.40 m/s 推扰 | 两档受扰最大倾角 |
| --- | --- | --- | --- | --- |
| 53304 基线 | 15/15 | 15/15 | 14/15 | 8.79°、14.44° |
| 53305 实验版 | 14/15 | 15/15 | 14/15 | 8.51°、14.15° |

两版各 45 项均零复位。实验版平地与增强推扰各有一项右转超标，继续保留 53304 为基线。倾角差异仅来自本次仿真，尚未验证实机表现。

ZIP SHA-256 54AEA0BF11BD1528A62214386F547D8D60EE0D5ACA2B28571B9A7C5BAACBF63E

## 53304 · 第二阶段稳定性与抗干扰训练

[模型包](53304/walk.zip) · [平地验收](53304/walk.gait-evaluation.json) · [推扰验收](53304/walk.push-evaluation.json) · [53297 对照](53304/baseline-53297.push-evaluation.json) · [训练配置](../walk-stage2-short-2080ti.json)

从 53297 续训 8 轮，4096 个并行环境。随机推扰间隔从 3–6 秒缩短到 2–4 秒，水平两轴的速度增量各在 ±0.3 m/s 内，直立奖励权重从 2 提至 2.15。训练时使用 lateral_finetune.py。普通平地测试与固定推扰测试各通过 15/15，全程零复位。

推扰测试在 evaluate-walk.py 中启用 --push-test，启动种子为 42。每个动作开始 0.5 秒后沿世界坐标轴施加一次速度增量，种子 42、43、44 分别对应 +Y、−Y、+X，大小为 0.25 m/s。受扰起每步记录直立程度，原速度误差统计窗口为每阶段后两秒。

| 推扰测试 | 通过 | 最大倾角 | 最大横向平均绝对误差 | 最大角速度平均绝对误差 |
| --- | --- | --- | --- | --- |
| 53297 | 15/15 | 8.872° | 0.07677 m/s | 0.22611 rad/s |
| 53304 | 15/15 | 8.791° | 0.07760 m/s | 0.23357 rad/s |

这些结果只覆盖上述仿真工况。最大倾角差异很小，速度跟踪误差略增，实机表现待验证。

ZIP SHA-256 64ECBB8572318032EC247F9479D3EA21A71CE36F41251AA9FB5E2AD9373C2AF0

## 53297 · 两次仿真均通过 15/15

[下载模型包](53297/walk.zip) · [首次验收](53297/walk.gait-evaluation.json) · [从 ZIP 解包后独立复测](53297/policy.gait-evaluation.json) · [训练配置](../walk-finetune-turn-six-2080ti.json)

使用 RTX 2080 Ti 从 53292 号检查点续训 6 轮。包内含 policy.onnx、可续训的 checkpoint.pt、部署参数和训练配置。两次均使用种子 42、43、44，依次测试站立、以 0.2 m/s 前进、以 ±0.6 rad/s 左右转向和停止。每阶段 3 秒，统计后 2 秒的误差与直立程度，全程零复位。实机表现尚待验证。

- ZIP SHA-256 C7BD203D29FD46DA909743D6670EA1C8B621A19DE3589C5F38CCA2898A7DFCAC
- ONNX SHA-256 7B50334F36F8E2FBF8AAE8040E85ED988CF227C8FDB3C27000FC6777B2CFED94

## 53292 · 早期版本

[53292 模型包](53292/walk.zip) 包含 policy.onnx 和可续训的 checkpoint.pt。使用 RTX 2080 Ti 训练，在三个随机种子上分别检查站立、前进、左转、右转和停止。仅完成平地仿真，实机表现待验证。

[首次验收](53292/walk.gait-evaluation.json) 通过 15/15。[从 ZIP 解包后独立复测](53292/policy.gait-evaluation.json) 通过 13/15，种子 42 和 43 的右转角速度平均绝对误差分别为 0.26005 和 0.25460 rad/s，超过 0.25 rad/s。两次均零复位。两份 ONNX 的 SHA-256 一致。

- ZIP SHA-256 230e0b4127ff2e27a2f30aef0950732f7b95e2a9a674881b5ef022bf154ba50f
- ONNX SHA-256 4415f22d4ecbe2695a76913bc5497b34fb9157a9919883a7b7d1760520ce2659

# 第 1 轮自训模型

使用 RTX 2080 Ti、4096 并行环境与参考 HD1910 骨架，从零训练 50,000 轮。包内含 ONNX、可续训的检查点、训练配置与部署参数。训练引擎和 HD1910 适配来源见项目 README。训练使用参考参数，尚未通过实机验证。

仿真 15 项中通过 6 项。三个随机种子的站立与停止均通过，前进和转向均因横向速度误差未达阈值，所有用例均未复位。横向速度误差为瞬时绝对值的平均，无法从该指标单独判断净侧漂。

ZIP SHA-256

91af35495a16c7aef284bcc0a1dee8d61a0754db6f72a2ac9f41dcac7caa8a68

复测见 gait-diagnostic.json。三次前进的净横偏约 3–4 cm（约 43–45 cm 的净平移）；原地转向净平移约 3–6 cm。0.16 m/s 的瞬时绝对横向速度误差主要反映周期性摇摆。保留原验收阈值与原始验收结果。

包内部署说明由 kissqy 的训练中控生成。中控及其说明保留上游归属，见 KISSQY-TRAINING-NOTICE.md 和 KISSQY-PERSONAL-NONCOMMERCIAL.txt。
