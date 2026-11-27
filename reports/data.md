# 数据与复现范围

运行基线仅需已有同步四麦 PCM。输入需要保持通道顺序和统一时钟。命令行固定在 16 kHz 工作。

- RealMAN 提供真实录音底材。D1 主表使用 OfficeRoom2、Cafeteria1、BadmintonCourt2 的验收子集。对照所用麦通道为 CH9、CH11、CH13、CH15。故障由冻结的数字注入定义生成。[RealMAN 项目与数据说明](https://github.com/Audio-WestlakeU/RealMAN)
- D3 使用 dEchorate 同一物理房间的三档已测 RIR。30 条干声跨档重复渲染，统计以原句配对。RIR 为实测，语音、背景混合及故障为渲染或注入。[dEchorate 原论文与数据说明](https://doi.org/10.1186/s13636-021-00229-0)
- SMARD 的 FA03_09 和 MD24_04 提供两条不同录音条件。逐例结果保留，样本量限制跨环境外推。[SMARD 官方数据页](https://www.es.aau.dk/research/audio-analysis-lab/smard)

E 为完整输出误差，D 为目标误差，L 为残噪能量成本。差值按候选减基线，成本为负代表改善。感知分数正差代表改善。原生 D 和同残噪 D 单列。后者以双方较低的残噪为共同能量，增益下限 0.25 的删失分母保留在汇总中。

从 [证据目录](../evidence) 可复核配对汇总与核验状态。公开底材的分发及署名遵照上游条件，原轨、渲染波形、权重和本机路径均留在仓库外。
