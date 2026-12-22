# QAP-V6S　报价、非理想访问和有限预算的补充实验

本包独立运行。保留原项目、.venv 和 QAP-V6 的结果。无需原 V6 目录、权重、联网服务或量子计算机。唯一复用的实验数据是原有 design.json 中冻结的三条电路参数。实验使用模拟器，所有成功率都来自指定的五候选任务。CPU 执行电路枚举、动态规划、核算与制图，PyTorch 在 RTX 3080 上执行配对轨迹模拟。这里没有重新训练 PPO。

## Windows 与 PyCharm

将 ZIP 复制到 C:\Users\Administrator\qactive_3080，解压到当前目录。ZIP 自带一层 QAP-V6S。下面用 PyCharm 的 PowerShell 终端，整行运行。已手工解压时跳过 Expand-Archive。不要用 Excel 打开正在写入的 CSV。

~~~powershell
Set-Location C:\Users\Administrator\qactive_3080
Expand-Archive -LiteralPath .\QAP-V6S.zip -DestinationPath .
Test-Path .\QAP-V6S\run.py
.\.venv\Scripts\python.exe -c "import torch,numpy,pandas,scipy,matplotlib; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA')"
~~~

Test-Path 应为 True。建议沿用已成功运行 V6 的 Python 3.12、torch 2.4.1+cu121 环境。最低 Python 3.10。只有缺少依赖才运行下行，requirements.txt 假设已有 CUDA 版 torch。指定 cuda 时如果检测不到 GPU 程序会明确停止。

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r .\QAP-V6S\requirements.txt
~~~

### 1　先运行测试与小实验

~~~powershell
.\.venv\Scripts\python.exe .\QAP-V6S\tests.py
.\.venv\Scripts\python.exe .\QAP-V6S\run.py --preset smoke --device cuda --resume
~~~

预期 Ran 12 tests 和 OK。没有 CUDA 时，CPU/GPU 一致性测试会跳过，使用 --device cpu 可执行整个实验。smoke 的两个编号只做流程检查，末尾应出现 Analysis package。

### 2　一次运行全部正式补充实验

~~~powershell
.\.venv\Scripts\python.exe .\QAP-V6S\run.py --preset paper --device cuda --resume
~~~

脚本会依次显示 28 组总体递推、30 个独立编号、统计和出图进度。开头 GPU 利用率低是正常现象。相对输出路径以脚本目录为起点。PyCharm Run 配置的 Script path 指向 QAP-V6S\run.py，Parameters 填 --preset paper --device cuda --resume，解释器用项目 .venv。中途退出可原样重跑，程序会重算总体表，校验并跳过完整编号。每个新编号写完才落盘。不要同时向同一目录写入。修改代码、设备或环境后用新的 --output results\new_name 保存。程序保留原实验文件。

**请回传自动校验并生成的这一份压缩包。**

~~~text
C:\Users\Administrator\qactive_3080\QAP-V6S\results\v6s_paper_analysis.zip
~~~

### 3　可选重放

~~~powershell
.\.venv\Scripts\python.exe .\QAP-V6S\run.py --preset paper --device cuda --verify-run 3100
~~~

重放会核对该编号的全部 144 行汇总。结果包 source 中有全部源文件，用相同软件环境重建，若要用原结果重放，--output 指向解压后含 manifest.json 的绝对目录。平台变化时请新建输出重算。不要将两个设备上的同一编号当作独立重复。

| preset | 编号 | 回合数/编号 | 每回合轮次 | 动态规划轮次 |
|---|---|---:|---:|---|
| smoke | 93000–93001 | 128 | 8 | 4, 8 |
| pilot | 83000–83003 | 1024 | 32 | 8, 16, 32, 64 |
| paper | 3100–3129 | 4096 | 32 | 8, 16, 32, 64, 128, 256 |
| replica | 4100–4129 | 4096 | 32 | 同 paper |

replica 使用另一批编号，可单独复算。若已收到随项目提供的 CPU replica 结果，直接跑 paper 即可。两批分别报告。实际随机种子为 760000000000 加编号。smoke 和 pilot 不计算显著性。

## 研究问题与事先写入程序的比较

这是观察 V6 后设计的补充验证，程序内固定了主终点、种子和比较组。没有外部预注册。原 V6 存档用于选择研究问题和回归测试。不要挑选更好看的编号或用补充结果替换旧表。所有比较的范围均限于以下接口。

每轮五个独立均匀 ±1 符号，标签为去掉一个位置后其余四个符号的乘积。当前预览 r 给出排除位置 0 的概率，其他位置各 (1−r)/4。每个预览等概率，独立于其他轮、设备和报价。原分布 v6 为 .20/.22/.24/.26/.29/.34/.42/.55，shift 为 .20/.23/.25/.28/.32/.37/.45/.60。每种分布都重算经典最优树，因此检验的是任务分布变化后的结论稳健性。只有 ignore_noise 冻结相位噪声假设。

每回合硬预算 βT，β 取 2 或 3。经典读取无误、每点收费 1，可根据已读符号在 0–5 点间停止。混合策略在该轮首次读取前可以选择一次 Q2 并结束该轮，不能中途切换。Q2 指两次相邻黑箱相位访问构成的一次完整电路。设备状态每轮以 .04 概率切换，初始各半。遥测正确率 .66，成败延迟两轮。两种状态的门噪声分别 .012 与 .0001。每个 RY 和 CX 后对参与比特依次加退极化、振幅阻尼、相位阻尼，末端读出翻转。深度 18、26、34，CX 数 12、20、28，每个相位黑箱深度记为 1。

| 设置 | 含义 |
|---|---|
| clean | 仅无额外的相位访问误差，保留门与读出噪声 |
| reg05 / reg10 | 每次访问之后独立以 5% / 10% 概率对四比特寄存器整体完全退相干 |
| wire02 | 每次访问后各线独立以 2% 概率 Z 翻转，仅总体递推 |
| equal | Q2 价格 4，等价四次经典读取的抽象支出 |
| variable | 价格 2/4/6，概率 .30/.50/.20，平均 3.8 |
| no2 | 把原来的报价 2 提升到 4，价格 4/6，概率 .80/.20，平均 4.4 |
| same_mean | 价格 3/4/6，概率 .40/.50/.10，平均仍为 3.8，改变了整个报价分布 |
| fixed2/3/5/6 | 固定报价，连同 equal 覆盖 2 到 6 |

核心报价 equal、variable 在两种预览和 clean、reg05 下扫描全部轮次。reg10 与 wire02 固定主回合长度。其余价格只在 clean 下做总体对照。程序没有用真实设备来标定报价或噪声，不能推断制备、路由、延迟或墙钟时间优势。

## 方法与可审计性

- planning.py 把指定四元组已读点数、符号和、组外符号以及同时翻转的对称性合并为 24 个状态。每个状态比较立即停止与再读一个点的期望，保存精确剩余支出的价值。将记录的决策逐个展开到 32 个符号串，与递推等式核对。放宽上界每轮免费揭示当前设备状态，按真实马尔可夫转移重新优化所有子树，不可用于实际控制。
- probe.py 使用全部 32 个符号串正向传播 16×16 密度矩阵，分别在两次访问后施加信道。整体完全退相干消除标签相关性，直接核对成功率偏离 1/2 的部分按 (1−ε)² 缩放。每线 Z 错误则按基态间汉明距离衰减相干项。
- witness.py 独立枚举全部 3⁵ 个部分读数，用整数和有理数求使最省、最费最优树的期望花费夹住 β 的影子价格 λ。构造策略在过度支出时选最省树，否则选最费树。当报价为 2 且预览落在最低四档时改用深度 26。下次付款会超预算时，本轮及余下轮均公平猜测。程序用实际支出分布向前传播剩余资金，计算这个策略的有限期表现，忽略所有遥测和过去成败。
- rollout.py 的六种方法共享外生符号、隐含排除位置、报价、设备轨迹、信号和成败阈值。每轮在决策结束后才用隐藏变量计分。成败在两轮后归回原来的状态更新信念。符号串仅用于执行已固定的读取树。所有策略无训练。和原 V6 相比，二值反馈此次显式抽取同一个排除位置，概率边缘一致，但随机轨迹不会逐项相同。

| 方法 | 决策与未来价值 |
|---|---|
| classical | 完整逐点最优经典树 |
| bayes | V6 的延迟贝叶斯滤波，使用当前真实噪声模型和纯经典未来价值 |
| blind_dp | 存在未来报价时重算所有树，完全忽略信号及过去的 Q 成败，采用平稳设备均值 |
| lookahead | 本轮使用贝叶斯后验，未来价值与经典子树使用 blind_dp，属于近似策略 |
| ignore_noise | 与 bayes 相同，但成败似然及报价决策忽略访问的附加噪声 |
| fixed26 | 与 bayes 相同，只允许深度 26 |

## 如何看论文表格

1. **动态主比较**。每批 30 个配对编号，24 个场景，6 种方法，共 4320 行。primary.csv 仅包含 v6 + clean 和 shift + reg05 两组各自两种费用和两种预算的 8 项 bayes − classical。主指标为每编号 accuracy 之差乘 100，单位为百分点。accuracy 对当轮尚未生成的符号、标签与成败边缘化，保留该轮设备状态和已发生的轨迹。shot_accuracy 为实际抽样二值成败。两者同源。置信区间为对编号配对重抽 10000 次的逐项 95% 百分位区间。双侧配对 t 检验对 8 项一起做 Holm 校正，显著性水平 .05。退化样本保守记 p=1。符号检验剔除平局，另做 8 项校正。两类置信区间均未同时校正。两种主环境同时改变预览及访问噪声，单因素解释请使用完整交叉表。
2. **探索性分析**。exploratory.csv 提供动态对照和配对区间，包含主比较的重复展示，不作为新增独立证据。summary.csv 保存各编号结果，means.csv 汇总均值和调用次数。cheap_share、last3_share 分别为报价 2 和末三轮占 Q2 调用的比例，无调用时留空。q_increment 等是相对经典延续价值的 Q2 部分贡献，单位为每轮答对数。blind_dp 和 lookahead 还改变了经典子树，不能用该列代替完整收益差。mc_check.csv 将经典和 blind_dp 的抽样均值与总体值对照，误差和标准误均为百分点。
3. **总体递推**。population.csv 的 blind_pp 是无遥测无反馈策略相对最优经典的可实现收益，cap_pp 是揭示真实设备状态的上界。witness_pp 是指定构造策略的有限期差，允许负值。U 是经典每轮的对偶上界，witness_minus_ceiling_pp 若为正则在该模型和长度下给出严格正的数值证据，若为负只能说明该界无法确认正收益。long_witness.csv 单独计算 T=1024 的构造策略与 U，未计算该长度下的最优值。overflow_probability 是触发公平猜测的路径概率，实际支出始终不超预算。总体递推使用双精度，不做随机检验。
4. **理论条件**。trees.csv 是有理数决策树核算表，circuits.csv 是模拟门表，certificates.csv 的 U=1/2+E[Fλ]+βλ，其中 Fλ 是单轮经典正确率减去 1/2 与 λ 倍支出后的最优值。vanishing_sufficient 表示经典最优支出严格夹住 β 且最大 Q2 收益小于最低价格乘 λ。positive_sufficient 要求替换后支出仍严格夹住 β 且净收益增加。delta_pp 为带符号的净增量，certified_liminf_pp 为据此得到的最优每轮增益渐近下界，未通过则保留平凡下界 0。只有经典子树部分用了精确有理数，含噪门表为浮点。条件检验依赖 V6 推导中的独立性与有界漂移论证，不能替代数学证明或同行检查，也不保证某个有限回合控制器达到渐近界。
5. **图件**。figures/horizon 展示两种主环境下同价上限、变价无信号最优值及构造策略相对经典上界的差。figures/contrasts 的 A/B 为 8 个主差值，C 为变价时校准与忽略噪声的差，D 为报价控制。正式批次 A–C 的误差线为逐项 95% 区间。每组导出矢量 PDF、SVG 和 600 dpi PNG。manifest.json 记录设置与来源，checksums.json 记录压缩包内其他条目的 SHA-256。
