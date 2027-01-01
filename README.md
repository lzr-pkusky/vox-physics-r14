# Vox Physics · R14

**用气压驱动声带，让声道决定音色。** 这是为《远航星的告别》一次特定演唱调整的物理发声实验。给定每 5 毫秒一行的动作，模型从静止开始计算声带接触、空气流动和口鼻辐射，输出 48 kHz 单声道歌声。

> **原曲版权声明**　根据项目方提供的授权说明，原曲《远航星的告别》版权属于 鸣潮先约电台/Tarokiki。[74 列控制谱](scores/R14.npz)已获授权公开。欢迎在 [MIT 许可](LICENSE)下二次创作代码和独立示例。歌曲、控制谱及相关音频的权利范围见[控制谱说明](scores/README.md)。

[运行示例](#快速开始) · [架构图](#从动作到声音) · [上游与改进](#上游与改进) · [调参流程](#为这首歌做了哪些调整) · [局限性](#局限性)

## 快速开始

克隆或下载仓库后，在根目录使用 [uv](https://docs.astral.sh/uv/)、Python 3.12 和支持 C++17 的编译器。默认调用 `c++`，也可用环境变量 `CXX` 指定编译器。在 macOS 上验证过，Linux 需要相应的开发工具链。

```sh
# 先听三秒独立示例。输入完全由 demo.py 生成
uv run --frozen python demo.py

# 从已授权控制谱重放单曲，附加输出空间清唱和遥测
uv run --frozen python r14.py scores/R14.npz out/voice.wav --room out/room.wav --trace out/trace.npz

# 用独立元音检验优化器，无需参考录音
uv run --frozen python -m optimizer --demo
```

第一次运行需要安装锁定的依赖。编译产物只放在临时目录。若只要干声，省去 `--room` 和 `--trace` 即可。

| 输出 | 应当听到或看到什么 |
|---|---|
| `out/vowels.wav` | 一次吸气，随后从「啊」滑向「衣」和「乌」。张力目标保持 220 Hz。试着改 [demo.py](demo.py) 里最后几个截面积，听唇端收窄的影响 |
| `out/voice.wav` | 物理干声，24 位 PCM，共 9,297,641 个采样，约 193.701 秒。保留原曲起始时间，开头有约 9 秒安静段 |
| `out/room.wav` | 同一干声经过矩形房间的反射和指向性话筒模型。P1 的伴奏和片尾题卡时长均未包含在内 |
| `out/trace.npz` | 每 5 ms 一帧，共 46 项观测。示例和整曲默认写到同一位置，保留对照时可换文件名 |
| `out/refined.npz` | 优化后的独立示例控制谱。可传给 `r14.py` 试听 |

## 从动作到声音

```mermaid
flowchart TD
    S["74 列控制谱 · 每秒 200 帧"] --> P["肺压、张力、内收与参与比例"]
    S --> G["声道截面、支腔开口与软壁"]
    S --> J["24 路喷流控制"]
    P --> F["左右声带组织 · 96 kHz"]
    P --> B["呼吸通路 · 吸气时流向反转"]
    F -->|"声门开度与流量"| A["时变气道 · 192 kHz"]
    B --> A
    G --> A
    F -->|"射流损耗"| T["受可用能量约束的湍流"]
    B --> T
    J --> T
    T --> A
    A -->|"声门两侧压力反馈"| F
    A --> R["口、鼻及体表辐射"]
    R --> D["抗混叠、降采样 · 48 kHz 干声"]
    D --> M["可选 · 房间反射与话筒"]
    A -.-> Q["遥测 · 每秒 200 帧"]
    style S fill:#e4f2ff,stroke:#376798,color:#112d49
    style F fill:#ffeadd,stroke:#aa5534,color:#522a18
    style A fill:#d7f2ea,stroke:#247b70,color:#103e38
```

图中的回路决定了声带和声道为什么要一起算。空气推动组织，组织改变声门开度，声道中的压力又会影响下一步的组织运动。音高列给出张力的校准目标，声带的实际运动由求解器逐步算出。干声导出时做固定滤波和一次全段峰值归一化。

**跟踪一次换气。** 在原曲第 66.475–66.800 秒，查看[输入和遥测](scores/README.md#观察换气)里的肺压、呼吸流量和声门面积。先用流向识别吸气，再看气声的变化。只凭一条高频亮线，很难判断它来自喷流还是共鸣。

## 上游与改进

工程以 Jameson Hodge 的 [CHIMERA 0.2.4](https://github.com/jamesondh/chimera-vocal-synth/tree/15fe6d2d8013102733edef6a024a8bc6692c53df) 为基线，参考了 [babysor/UniversalThroat](https://github.com/babysor/UniversalThroat/tree/3833b0adcb3afee35d00c7a284b7537ee8bd18e0)。下表链接固定到与本地参考文件一致的版本。公开包运行时使用 C++17 实现，无需安装原 Rust 或 Web 工程。

| 起点 | 针对本实验的改动 | 实现 |
|---|---|---|
| CHIMERA 的[气道网络](https://github.com/jamesondh/chimera-vocal-synth/blob/15fe6d2d8013102733edef6a024a8bc6692c53df/crates/chimera/src/airway/network.rs)与[参数化声门](https://github.com/jamesondh/chimera-vocal-synth/blob/15fe6d2d8013102733edef6a024a8bc6692c53df/crates/chimera/src/sources/glottis.rs) | 沿用非线性气流端口思路，以国际单位制重写。用压力驱动左右两侧的下缘、上缘和肌体，计算位移、速度和接触。增加边缘变薄与前后向传播延迟 | [分层组织](engine/softfolds.hpp) · [边缘](engine/thin_edge.hpp) · [传播](engine/longitudinal.hpp) |
| CHIMERA 的人体声道和 UniversalThroat 的[支腔](https://github.com/babysor/UniversalThroat/blob/3833b0adcb3afee35d00c7a284b7537ee8bd18e0/crates/chimera/src/voice/cavity.rs)与[气道结构](https://github.com/babysor/UniversalThroat/blob/3833b0adcb3afee35d00c7a284b7537ee8bd18e0/crates/chimera/src/voice/human_airway.rs) | 将主声道离散为 32 段，耦合双侧鼻道、窦腔、梨状窝、舌下、颊侧、会厌谷、声门下支路和可动管壁 | [几何与端口](engine/airway.hpp) · [声学推进](engine/leapfrog.hpp) |
| 单曲中弱声、擦音、吸气容易互相混淆 | 增加双向呼吸通路，对声门与口内喷流分别建模，限制湍流可用功率，保留各项能量和气流观测 | [耦合主循环](engine/sing.cpp) · [涡流储能](engine/eddy_budget.hpp) · [吸气](engine/inhalation.hpp) |
| 录音中的房间反射会影响反演 | 用镜像声源和一阶指向性话筒分别估计干声与房间声，联合判断哪些偏差值得调整 | [房间](room.py) · [单曲优化器](optimizer/README.md) |

声带降阶模型参考 [Story 与 Titze 的肌体–覆盖层模型](https://pubmed.ncbi.nlm.nih.gov/7876446/)及[双侧三角声门几何](https://pmc.ncbi.nlm.nih.gov/articles/PMC11748384/)。研发阶段的元音几何先验参考了 [Dresden Vocal Tract Dataset](https://www.nature.com/articles/s41597-020-00597-w)。原始测量来自另一位受试者。前端曾使用 [Demucs](https://github.com/facebookresearch/demucs) 分离人声，公开的正向渲染无需分离模型或真人录音。

## 为这首歌做了哪些调整

R14 从上一轮已有的演唱动作出发。先锁住压力、张力、声道几何和清浊切换，再检验哪些音色差异可以由声带参与比例和喷流解释。这样做能避免为补一处弱声而挪动整句发音。

```mermaid
flowchart TD
    P["已有控制谱与气流观测"] --> W["限制过强气声、检查弱声、调整吸气喷流"]
    W --> P4["4 组喷流随机种子 · 组织扰动相同"]
    W --> Q["1 组关闭喷流的对照"]
    P4 --> E["比较干声和房间声的频带功率"]
    Q --> E
    R["时间对齐的目标声音"] --> E
    E --> H["按可听度、随机方差与声源贡献加权"]
    H --> L["求解 24 路喷流修正和弱声参与量"]
    L --> V{"几何、压力和清浊边界保持不变？"}
    V -->|"否"| X["拒绝该候选"]
    V -->|"是"| C["输出新控制谱"]
    C --> A["独立种子重放与整句复核"]
    style E fill:#e4f2ff,stroke:#376798,color:#112d49
    style C fill:#d7f2ea,stroke:#247b70,color:#103e38
```

最终选择 `broad` 方案。24 路喷流的更新强度为 0.78，已有相干振动的更新强度为 0.45。只允许第 3 列和第 48–71 列变化，列号从 0 起。优化工作在渲染前完成，回放时只读冻结的动作。

[优化器使用说明](optimizer/README.md)介绍了输入、单曲筛选区间、额外测量和验收方式。想修改演唱的人可以从现有控制谱开始，不需要先重做历史标定。

## 局限性

- **只针对这次演唱做了优化。** 没有从任意人的几秒录音提取个人音色的接口，也不能直接输入任意歌词或乐谱生成同一歌手的新歌。换曲需要新的时序、发音动作和校准。
- **几何与材料参数有多解。** 这是低维组织与管网模型，缺少目标歌手的 MRI、喉镜和组织测量。声门面积、气流和能量均为模型量，不能据此认定真人当时的生理状态。
- **局部误差仍然存在。** 约 94.71 秒的擦音和模型吸气有约 89 ms 重叠。短时间窗内仍可观察到能量收支偏差。单曲内的拟合改进不能证明跨歌曲泛化，也没有足够真人盲听证据支持“真假难辨”。
- **复现范围有限。** 仓库提供正向重放与 R14 最后一轮优化代码。原唱录音、伴奏、混音、视频、历史演唱谱、前端测量缓存和个人工作记录未随包公开。仅凭这个包无法从原始录音重做历轮反演。

## 验证与二次创作

`uv run --frozen python -m unittest -v test_r14` 核对控制谱摘要、示例音频、气流方向、房间反射和调参边界。测试只渲染独立元音。不同编译器或 CPU 的浮点误差可能使长时自激相位逐渐分离，跨机器比较时也要看时长、流向及整句音色。

欢迎修改、分发和扩展自有代码及独立示例，保留 [MIT 许可](LICENSE) 和上游的 [CHIMERA 声明](vendor/chimera/LICENSE)、[UniversalThroat 声明](vendor/universalthroat/LICENSE)。请将原曲和演唱相关材料与软件许可分开处理。
