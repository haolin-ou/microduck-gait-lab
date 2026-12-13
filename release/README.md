# HD1910 平地行走模型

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
