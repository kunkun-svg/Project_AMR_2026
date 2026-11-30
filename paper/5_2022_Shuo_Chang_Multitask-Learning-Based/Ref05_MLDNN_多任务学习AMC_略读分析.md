# 文献5 略读分析报告：Multitask-Learning-Based Deep Neural Network for Automatic Modulation Classification

## 基本信息

- **论文题目**：Multitask-Learning-Based Deep Neural Network for Automatic Modulation Classification
- **作者**：Shuo Chang、Sai Huang、Ruiyun Zhang、Zhiyong Feng、Liang Liu
- **发表期刊**：*IEEE Internet of Things Journal*
- **发表时间**：2022 年 2 月 1 日
- **卷期与页码**：Vol. 9, No. 3, pp. 2192–2206
- **DOI**：10.1109/JIOT.2021.3091523
- **研究主题**：分析 I/Q 与 A/P 两种信号表示在不同 SNR 下的识别特点，并通过多任务学习将两种表示融合，提出 MLDNN。
- **研究类型**：端到端深度学习 AMC、多任务学习、双路特征融合、时序特征提取。
- **研究范围**：单天线接收信号，使用 RadioML.2016.10A 和 RadioML.2018.01A 数据集，属于 SISO AMC 研究。

---

## 1. 问题转化（Problem Formulation）

- 作者将自动调制分类（AMC）建模为监督式多类别分类问题：输入接收端的复基带信号，输出其所属的调制类型。
- 论文关注的核心问题是：I/Q 与 A/P 两种信号表示各有优势，单独使用其中一种表示可能无法充分利用接收信号中的信息。
- I/Q 是复信号的笛卡尔坐标表示，A/P 是由 I/Q 转换得到的幅度/相位表示。作者通过实验发现：
  - 在低 SNR 条件下，使用 I/Q 的 CNN-RNN 类算法通常优于使用 A/P 的算法。
  - 在高 SNR 条件下，使用 A/P 的 CNN-RNN 类算法通常优于使用 I/Q 的算法。
  - I/Q 与 A/P 提取的特征具有互补性。
- 因此，作者提出 **Multitask-Learning-Based Deep Neural Network（MLDNN）**，通过多任务学习机制融合 I/Q 与 A/P 两路信息，使网络能够根据 SNR 情况利用不同分支的特征。

### 信号模型

论文考虑的接收信号模型为：

x(l) = h · exp(j · (2πfl + θ)) · s_k(l) + e(l)

其中：

- s_k(l)：第 k 种调制方式对应的发送信号。
- h：Rayleigh 衰落信道系数，由 sum-of-sinusoids 方法实现，假设在一次观测区间内保持不变。
- f：频率偏移。
- theta：相位偏移。
- e(l)：零均值加性白高斯噪声（AWGN）。
- l：采样点索引。

### MLDNN 的整体结构

MLDNN 主要包含三个部分：

1. **双路 Backbone**
   - 一路处理 A/P 表示，另一路处理 I/Q 表示。
   - 每一路分别使用 CNN、BiGRU 和 SAFN 提取特征。
   - 两路网络结构相同，但参数不共享。

2. **Multi-Task Learning Head（MTLH，多任务学习头）**
   - 包含高 SNR 调制分类头（HSNR-SCH）。
   - 包含低 SNR 调制分类头（LSNR-SCH）。
   - 包含 SNR 二分类头（SNR-SCH）。
   - 包含最终融合调制分类头（MSNR-SCH）。

3. **在线推理**
   - 训练阶段使用四个分类头的联合损失。
   - 推理阶段由 MSNR-SCH 输出最终调制类别。

### 三个关键设计

- **双路表示**：分别学习 I/Q 与 A/P 特征，利用两种表示的互补性。
- **SAFN（Step Attention Fusion Network）**：对 BiGRU 的不同时间步输出分配不同权重，不再只使用最后一个时间步的输出。
- **多任务融合头**：通过 SNR 分类任务辅助区分高、低 SNR 样本，并利用高/低 SNR 分支的分类概率进行融合。

---

## 2. 输入与输出（Inputs & Outputs）

### 输入（Input）

原始接收信号为复数序列：

x = [x(1), x(2), ..., x(L)]，属于长度为 L 的复数序列

作者将其转换为两种实数矩阵。

**I/Q 表示：**
- 第一行：Re(x(1)), Re(x(2)), ..., Re(x(L))，即各采样点的实部。
- 第二行：Im(x(1)), Im(x(2)), ..., Im(x(L))，即各采样点的虚部。
- 第一行对应 I（同相分量），第二行对应 Q（正交分量）。

**A/P 表示：**
- 第一行：|x(1)|, |x(2)|, ..., |x(L)|，即各采样点的幅度。
- 第二行：angle(x(1)), angle(x(2)), ..., angle(x(L))，即各采样点的相位。

因此，两种表示均为 2 × L 的实数矩阵。

在 RadioML.2016.10A 实验中，每个输入样本长度为 128，即输入形状为 2 × 128。

### 输出（Output）

- 输出为候选调制类型的概率向量。
- 最终通过 MSNR-SCH 的 Softmax 概率选择预测类别：

预测类别 k_hat = argmax（k 从 1 到 K）p_M(k | x)

其中 K 为候选调制类别数。

### Backbone 结构

**1. CNN Block**

- I/Q 和 A/P 两路各有一个 CNN Block，结构相同、权重不同。
- 每个 CNN Block 包含三组卷积层。
- 每组由卷积层、ReLU 和 Dropout 构成。
- Dropout rate 为 0.5。
- CNN 特征输出形状为 [N × 80 × 1 × 122]。

**2. BiGRU Block**

- 使用两层 BiGRU 提取序列的双向时序信息。
- 第一层 input_size = 80，hidden_size = 50。
- 双向拼接后，每个时间步的特征维度为 100。
- 第二层 BiGRU 的 input_size = 100。
- 两层 BiGRU 之间使用 0.5 的 Dropout。
- 输出形状为 [N × 122 × 100]。

**3. SAFN Block**

- SAFN 根据 CNN 特征计算各时间步的注意力权重。
- 使用 Sigmoid 将权重限制在 [0,1]。
- 对 BiGRU 的全部 122 个时间步输出加权求和，形成 100 维 Backbone 特征。
- 其核心作用是保留不同时间位置的信息，并根据重要程度进行融合。

### MTLH 多任务学习头

| 分类头 | 任务 | 监督标签 |
|---|---|---|
| HSNR-SCH | 高 SNR 条件下的调制分类 | 调制类别 |
| LSNR-SCH | 低 SNR 条件下的调制分类 | 调制类别 |
| SNR-SCH | 判断输入属于高 SNR 还是低 SNR | SNR 二分类标签 |
| MSNR-SCH | 融合两路特征后的最终调制分类 | 调制类别 |

融合头根据 SNR-SCH 的输出，对高 SNR 和低 SNR 分支的调制概率进行加权融合：

f_M(i,j) = p_S(i,1) × p_L(i,j) + p_S(i,2) × p_H(i,j)

再通过 Softmax 得到最终调制概率。

四个分类头均使用交叉熵损失，整体损失为：

E = E_H + E_L + E_M + E_S

论文还限制了 SNR-SCH 的部分梯度反向传播路径，避免 SNR 分类任务的梯度干扰 BiGRU 和 SAFN 的调制特征学习。

---

## 3. 数据集与实验设置（Datasets & Experimental Setup）

### RadioML.2016.10A

- **数据来源**：基于 GNU Radio 仿真生成。
- **调制类别数**：11 类，其中 3 类模拟调制、8 类数字调制。
- **样本总数**：220,000。
- **单样本输入**：2 × 128 个 I/Q 采样值。
- **信道影响**：频率偏移、采样率偏移、AWGN、多径和衰落。
- **数据划分**：
  - 训练集：50%。
  - 测试集：40%。
  - 验证集：10%。
- 作者先使用验证集调整 batch size、优化器和学习率等参数；参数确定后，将训练集与验证集合并，用于最终模型训练和评估。

11 类调制方式：

- **模拟调制**：AM-DSB、AM-SSB、WBFM。
- **数字调制**：8PSK、BPSK、CPFSK、GFSK、4PAM、16QAM、64QAM、QPSK。

### RadioML.2018.01A

- **数据来源**：包含仿真信道影响和 Over-the-Air（OTA）实测记录。
- **调制类别数**：24 类，包含模拟和数字调制。
- **样本总数**：2,555,904。
- **单样本输入**：2 × 1024 个 I/Q 采样值。
- **数据划分及其他基本设置**：论文沿用 RadioML.2016.10A 的设置。
- 因为 2018.01A 的信号序列更长，论文在各算法的分类头前增加了一个 Average Pooling 层。

24 类调制方式：

- **模拟调制**：FM、AM-SSB-SC、AM-DSB-SC、AM-SSB-WC、AM-DSB-WC。
- **数字调制**：32PSK、16APSK、32QAM、GMSK、32APSK、OQPSK、8ASK、BPSK、8PSK、4ASK、16PSK、64APSK、128QAM、128APSK、64QAM、QPSK、256QAM、OOK、16QAM。

### 训练与实现设置

- **深度学习框架**：PyTorch。
- **训练平台**：Linux 服务器。
- **GPU**：8 张 NVIDIA GTX 1080 Ti。
- **CPU**：Intel Xeon E5-2640。
- **优化器**：Adam。
- **Batch Size**：640。
- **学习率**：0.0004。
- **训练 Epoch**：400。
- **最优 Epoch 选择**：根据 MSNR-SCH 的分类准确率确定。

### 复杂度

论文报告的 MLDNN 复杂度为：

- 参数量：899.25K。
- 前向推理 FLOPs：0.15 GFLOPs。
- 总训练时间：不超过 27 h。
- 单个信号前向推理时间：0.017 s。

---

## 4. 评价标准与关键结果（Evaluation Metrics & Results）

论文主要采用以下指标：

- **Accuracy**：正确分类样本数占总预测样本数的比例。
- **F1 Score**：针对每一种调制类型计算的 F1 分数。
- **MAA（Mean Average Accuracy）**：平均准确率。
- **MAF（Mean Average F1 Score）**：平均 F1 分数。
- **SNR-Accuracy Curve**：分析模型在不同 SNR 下的分类准确率。
- **Modulation-F1 Score Curve**：分析不同调制类型上的分类表现。
- **Confusion Matrix**：分析不同调制类别之间的误分类情况。
- **参数量、FLOPs 和推理时间**：衡量模型复杂度。

### 关键结果

**1. I/Q 与 A/P 在不同 SNR 下具有不同优势**

在 RadioML.2016.10A 上，作者比较了使用 I/Q 和 A/P 输入的 CNN-RNN 类模型。

- 低 SNR（SNR < 0 dB）：I/Q 输入的算法整体表现更好。
- 高 SNR（SNR ≥ 0 dB）：A/P 输入的算法整体表现更好。
- 不同调制类型的 F1 分数也显示，I/Q 和 A/P 各有优势。

这说明两种表示不是简单的替代关系，而是具有互补性。

**2. MLDNN 在 RadioML.2016.10A 上取得较好的综合结果**

与五种 I/Q 输入的深度学习算法比较：

| 算法 | MAA | MAF |
|---|---:|---:|
| MLDNN | **0.634** | **0.658** |
| DSCLDNN | 0.618 | 0.638 |
| ResCNN-IQ | 0.558 | 0.578 |
| CLDNN-IQ | 0.562 | 0.575 |
| CNN4-IQ | 0.555 | 0.575 |
| DensCNN-IQ | 0.550 | 0.566 |

- MLDNN 在 MAA 和 MAF 两项指标上均排名第一。
- 当 SNR = 0 dB 时，MLDNN 的分类准确率仍达到 90% 以上。
- 相比 DSCLDNN，MLDNN 的 MAF 提高约 0.02。
- CNN-RNN 类算法整体优于论文中比较的 CNN 类算法。

**3. 消融实验验证了双路输入、BiGRU 和 SAFN 的作用**

论文在 RadioML.2016.10A 上进行了九组递进式消融实验：

| 版本 | 主要设置 | MAA | MAF |
|---|---|---:|---:|
| V1 | 仅 A/P | 0.492 | 0.519 |
| V2 | 仅 I/Q | 0.548 | 0.561 |
| V3 | I/Q + A/P + MTLH | 0.553 | 0.567 |
| V4 | V3 + BiGRU | 0.624 | 0.649 |
| V5 | V4 + SAFN | 0.628 | 0.654 |
| MLDNN | 完整模型，包含梯度截断 | **0.634** | **0.658** |
| V6 | 使用单向 GRU 的变体 | 0.629 | 0.651 |
| V7 | 使用 Attention 融合的变体 | 0.628 | 0.652 |
| V8 | 仅使用最后时间步输出的变体 | 0.624 | 0.649 |
| V9 | 使用 Add 融合的变体 | 0.622 | 0.646 |

主要结论：

- 单独使用 I/Q 的 V2 优于单独使用 A/P 的 V1。
- 加入双路输入和 MTLH 后，V3 的表现有所提升。
- 加入 BiGRU 后，V4 相比 V3 的 MAA 和 MAF 分别提高 0.071 和 0.082。
- SAFN 利用 BiGRU 的全部时间步输出，进一步提高分类表现。
- 完整 MLDNN 通过梯度截断进一步改善结果。
- 简单 Add 融合不如 SAFN，说明不同时间步的重要性并不相同。

**4. MLDNN 在 RadioML.2018.01A 上仍取得较好的综合排名**

论文在 RadioML.2018.01A 上得到：

| 算法 | MAA | MAF |
|---|---:|---:|
| MLDNN | **0.607** | **0.610** |
| DSCLDNN | 0.593 | 0.599 |
| ResCNN-IQ | 0.546 | 0.569 |
| CLDNN-IQ | 0.554 | 0.557 |
| CNN4-IQ | 0.543 | 0.548 |
| DensCNN-IQ | 0.540 | 0.567 |

- MLDNN 在 MAA 和 MAF 上均排名第一。
- 在 SNR ≥ 12 dB 时，MLDNN 的 SNR-Accuracy 曲线优于其他对比算法。
- 在部分 SNR 条件下，MLDNN 并非准确率最高。
- 与第二名 DSCLDNN 相比，MLDNN 在不同调制类别上的 F1 分数波动较小，表现出更好的稳定性。
- 作者指出，RadioML.2018.01A 沿用了 2016.10A 的训练参数，这些参数未必适合更长的 2018.01A 信号序列。

**5. 混淆矩阵揭示了模型的具体薄弱类别**

论文分析了 −6、0、6 和 12 dB 四种 SNR 下的混淆矩阵：

- 低 SNR（例如 −6 dB）时，不同调制信号容易被误判为 AM-DSB 或 AM-SSB。
- QPSK 和 8PSK 对 SNR 较为敏感。
- 在 −6 dB 时，正确分类的 QPSK 样本数为 106；在 0 dB 时增加到 388。
- 当 SNR ≥ 0 dB 时，WBFM 是较难识别的类别，容易被误判为 AM-DSB。
- 在 12 dB 时，CPFSK 的 Recall 达到 100%，Precision 达到 99.75%。

因此，作者认为后续改进应重点关注低 SNR 下 QPSK、8PSK 的性能，以及高 SNR 下 WBFM 的 Recall。

---

## 5. 对 Topic_AMC_Multimodal 的启发（Key Takeaways）

1. **I/Q 与 A/P 双表示融合是本文最直接的研究启发**
   - I/Q 和 A/P 来自同一复基带信号，但保留的信息侧重点不同。
   - 论文通过实验说明两种表示在不同 SNR 下各有优势。
   - 后续可以把双表示作为多分支 AMC 的一个研究方向，而不只是单纯增加网络深度。

2. **不同表示可以采用独立分支提取特征**
   - MLDNN 的 I/Q 与 A/P 分支结构相同，但参数不共享。
   - 这允许两路网络分别学习适合自身输入表示的特征。
   - 后续可以比较共享权重和独立权重两种设计。

3. **SAFN 提供了时序特征融合思路**
   - 普通 CNN-RNN 方法经常只取最后一个时间步的输出。
   - MLDNN 对 BiGRU 的所有时间步学习权重，再加权求和。
   - 对 AMC 而言，不同采样位置可能携带不同的调制判别信息，可以通过时间注意力进行筛选。

4. **多任务学习可以把 SNR 信息引入分类过程**
   - MLDNN 除了调制分类，还训练一个高/低 SNR 二分类头。
   - SNR 任务辅助网络学习不同噪声条件下的特征，并参与双路概率融合。
   - 这为后续研究 SNR-aware AMC 提供了可参考的结构。

5. **消融实验是验证多分支模型有效性的关键**
   - 论文逐步加入双路输入、BiGRU、SAFN 和梯度截断。
   - 通过 MAA、MAF 的变化，可以区分每个模块的实际贡献。
   - 后续设计多模态 AMC 时，也应避免只报告完整模型的最终准确率。

### 本篇阅读结论

文献5提出 MLDNN，通过 I/Q 与 A/P 两路输入提取互补特征，并结合 CNN、BiGRU、SAFN 和多任务学习头完成调制分类。其关键创新是利用 SNR 分类任务辅助高、低 SNR 特征学习，再通过概率融合得到最终调制识别结果。

在 RadioML.2016.10A 上，MLDNN 的 MAA 和 MAF 分别达到 0.634 和 0.658；在 RadioML.2018.01A 上分别达到 0.607 和 0.610，均在论文相应对比实验中排名第一。消融实验显示，BiGRU、SAFN 和双路表示融合对性能提升具有实际贡献。

**对 Topic_AMC_Multimodal 最值得记录的内容**：I/Q 与 A/P 双表示输入、双分支独立特征提取、BiGRU 全时间步注意力融合，以及 SNR 辅助的多任务分类机制。需要注意，I/Q 和 A/P 是同一信号的两种数学表示，并非来自不同传感器的多模态数据。

## 原文定位

- **第 1–3 页**：研究背景、I/Q 与 A/P 表示的研究动机、相关 AMC 方法和主要贡献。
- **第 4 页**：接收信号模型、I/Q/A/P 预处理和 MLDNN 总体流程。
- **第 5–6 页**：双路 CNN、BiGRU 和 SAFN 结构。
- **第 7–8 页**：MTLH、四个分类头、损失函数、梯度分析和在线推理。
- **第 9 页**：数据集、训练参数、复杂度和 I/Q/A/P 对比结果。
- **第 10–11 页**：消融实验、与其他 I/Q/A/P 算法及传统特征方法的比较。
- **第 12–13 页**：混淆矩阵、RadioML.2018.01A 实验结果和论文结论。
