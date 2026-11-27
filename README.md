# F1-PCOM

## B 线｜可靠性感知的多麦语音增强

本仓库保存 B 线的冻结工程基线和主论文证据。基线为四麦 **Ext2 SPP-MWF + C3 V2.1 X×S**，采用均匀活动先验和 Ext2 原生 GCC。X 约束本帧观测及求解子阵，S 约束噪声和混合协方差递推。Gd-U 是评价目标，运行时无需干净语音、故障标注或外部故障广播。

### 运行基线

支持 Python 3.10+，运行依赖为 NumPy。

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m bline four_channel_16k.wav enhanced.wav
```

命令行输入同步四麦的 16 kHz、16 位 PCM WAV，输出等长单声道文件。已有输出文件会保留。数组接口 `bline.enhance(pcm)` 接收 `(4, samples)` 的实数 PCM 缓冲区。流式接口 `bline.Ext2XS().process_hop(t, pcm)` 每次接收 `(4, 256)` 的一帧，`t` 从零连续计数。初始帧对应合成前导，收尾补一帧零输入。数组接口负责前导丢弃、末尾冲刷与等长裁剪。

### 证据索引

| 内容 | 文件 |
| --- | --- |
| 冻结方法、历史单线程计时和故障边界 | [基线报告](reports/baseline.md) · [历史核验](evidence/BASELINE_VERIFY.json) |
| D3 三档与 D1 三场景的 Ext2 四格 | [配对裁决](reports/ext2-factorial.md) · [D1 数值](evidence/D1_FACTORIAL.json) · [D3 数值](evidence/D3_FACTORIAL.json) |
| A–D 研究线状态与各自的证据边界 | [研究线索引](reports/research-lines.md) |
| 固定参与集合条件不变性 | [形式命题](reports/conditional-invariance.md) |
| 迁移后的独立运行与端点对账 | [移植核验](evidence/PORT_PARITY.json) · [源码出处与哈希](evidence/SOURCE_PROVENANCE.json) |
| 实验底材与比较口径 | [数据与复现范围](reports/data.md) |

本仓库可独立执行冻结推理和单元测试。历史评分通过汇总证据和源文件哈希追溯。完整 D1/D3 盲测回放依赖历史数据渲染、故障注入和评分工具。
