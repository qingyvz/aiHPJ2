这份**“终极执行计划（Master Execution Blueprint）”**已经为你整合了基础架构、持久化机制和高阶提分技巧。

你可以**直接将以下全部内容复制并发送给你的智能编程 Agent**。这个 Prompt 经过特殊设计，包含强烈的系统约束和防错机制，能极大降低 Agent 产生幻觉或写错底层逻辑的概率。

***

# 📋 给 Agent 的主控执行蓝图 (Master Execution Blueprint for NER Project)

> **[SYSTEM PROMPT FOR AGENT]**
> 你是一个资深的 NLP 算法工程师。当前任务是协助我完成复旦大学“人工智能(H) PJ2：命名实体识别”项目。
> 
> **🚫 绝对禁令 (CRITICAL CONSTRAINTS):**
> 1. **严禁混用中英模型**：中文 (33 tags) 和英文 (9 tags) 必须实例化为完全独立的两个模型、两套词表。
> 2. **严禁调用框架底层包完成手写要求**：Task 1 (HMM) 必须纯粹使用 `numpy` 完成；Task 3 的 CRF 层必须纯粹使用 `torch` 张量手写，**绝对禁止** `import torchcrf` 或类似的高层库。
> 3. **严禁数据泄漏与维度崩溃**：所有模型的词表 (Vocab) 和标签映射 (Tag2ID) 必须在训练后序列化保存，推理时**必须加载训练时的字典**，遇到新词作 `<UNK>` 处理。
> 4. **严禁修改官方评测脚本 check.py**：任何测试和评测只能通过不修改环境包或以外部调用的方式运行评估。

请严格按照以下 5 个阶段，**分阶段**向我提供代码。在我确认前一个阶段跑通且 F1 分数正常后，你再输出下一阶段的代码。

---

## 🛠️ Phase 1: 公共组件与数据管道 (`shared/`)
**目标：构建中英文完全隔离、支持序列化的数据处理模块。**

请在 `shared/` 目录下创建 `data_processor.py` 和 `utils.py`：
1.  **`build_vocab_and_tags`**: 读取 `train.txt`，分别构建中文（按字）和英文（按词）的字典。必须包含 `<UNK>` 和 `<PAD>`。
2.  **字典持久化**: 使用 `pickle` 或 `json` 编写 `save_vocab` 和 `load_vocab` 函数。
3.  **BIO 转移掩码生成器 (BIO Mask Generator)**: 编写一个函数，输入 `tag2id`，输出一个尺寸为 `[num_tags, num_tags]` 的布尔型 mask 矩阵，标记非法的转移路径（如 `O` -> `I-PER`, `B-LOC` -> `I-ORG`），用于后续 HMM 和 CRF 的惩罚。
4.  **数据读取器**: 编写函数将原始 `txt` 转化为 `(List[List[Word_ID]], List[List[Tag_ID]])` 格式供 Task 1 和 Task 3 使用。

---

## 🧮 Phase 2: Task 1 纯手写 HMM (`task1_hmm/hmm_model.py`)
**目标：实现带有平滑退避和先验约束的 NumPy 隐马尔可夫模型。**

请编写 `HMM_NER` 类，包含以下逻辑：
1.  **参数初始化**: 在 `__init__` 中初始化 `A` (转移), `B` (发射), `pi` (初始) 矩阵。提供 `save(path)` (使用 `np.savez`) 和 `load(path)` (使用 `np.load`) 方法。
2.  **训练 (`fit`)**:
    *   统计频次，并使用 **Add-$\alpha$ 平滑**（例如加 1e-5）处理发射矩阵。
    *   将所有概率矩阵转换为 **Log 空间** (`np.log`) 以防下溢出。
    *   **引入先验约束**: 在 log 转移矩阵 `A` 上叠加 Phase 1 生成的 BIO Mask，将非法转移位置的概率强制置为 `-np.inf`（或极小值 `-1e4`）。
3.  **解码 (`viterbi_decode`)**:
    *   在 Log 空间下使用**纯加法**进行动态规划。
    *   **英文 OOV 启发式探测**: 如果测试时遇到 `<UNK>`，检查原词是否首字母大写（`istitle()`），如果是，则在 Viterbi 计算时，人为调高该 token 对应实体的 Emission 概率。

---

## 🌲 Phase 3: Task 2 传统 CRF (`task2/crf_model.py`)
**目标：基于 `sklearn-crfsuite`，实现高维特征工程。**

编写训练脚本和特征提取器，必须使用 `joblib` 保存和加载 `.pkl` 模型：
1.  **英文专属特征 (`extract_features_en`)**: 
    *   上下文特征：前后各 2 个词。
    *   形态特征：`istitle()`, `isupper()`, 前后缀长度为 2 和 3 的切片。
    *   **高阶 Word Shape 特征**: 将大写替换为 'X'，小写替换为 'x'，数字替换为 'd'（如 `Apple-12` -> `Xxxxx-dd`）。
2.  **中文专属特征 (`extract_features_zh`)**:
    *   上下文特征：前后各 2 个字。
    *   N-gram 组合特征：`char[-1]+char[0]`, `char[0]+char[1]`。

---

## 🚀 Phase 4: Task 3 深度学习 Trans+CRF (`task3_trans_crf/`)
**目标：Transformer 提供深层表征，手写 CRF 进行全局解码，双速学习率优化。**

这是最难的部分，请在 `modules.py` 中编写 `TransCRF_NER` 模型 (`nn.Module`)：
1.  **架构**: `Embedding` + 手写正弦 `PositionalEncoding` + `nn.TransformerEncoder` + `nn.Linear` (Emission) + **手写 CRF 层**。
2.  **手写 CRF 层数学约束**:
    *   转移矩阵定义：`self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))`。同样应用 BIO Mask 惩罚非法转移。
    *   前向计算 $Z(x)$ 时，**必须使用 `torch.logsumexp` 技巧**，严禁使用裸的 `exp` 导致数值爆炸。
    *   Loss 定义：`Loss = Z(x) - Score(Real_Path)`。
3.  **高级训练策略 (`train_nn.py`)**:
    *   **双速学习率 (Differential LR)**: 在 AdamW 优化器中，Transformer 层的 LR 设为 1e-4，CRF 层的 LR 设为 1e-2。
    *   **Checkpointing**: 监控验证集 F1，保存 `best_model.pth`，保存时必须连同 `hyperparameters` 一起保存。

---

## 📝 Phase 5: 统一预测与输出管道 (`main_predict.py`)
**目标：严格对齐官方评测脚本的输出格式。**

编写一个通用脚本，可以加载上述三种模型的任何一个并进行预测：
1.  输入输出格式对齐：读取原始测试文件，生成 `example_my_result.txt` 格式的输出。
2.  **关键约束**: 输出文件必须**严格保留原测试集中的空行**（这代表句子的边界），`Token` 和预测的 `Tag` 之间用空格分隔，行数必须与原文件一模一样，否则 `check.py` 会崩溃。

---

> **Agent 准备确认:**
> 请仔细阅读以上全部 5 个 Phase。如果你理解了所有限制（特别是中英隔离、手写要求、LogSumExp 约束和 BIO Masking），请回复：“**指令已收到。架构限制理解无误。请人类指示是否开始生成 Phase 1 (`shared/`) 的代码。**”

***

### 👨‍💻 给你的使用建议：

1. **第一步**：直接把上面这个框里的内容复制发给你的 Agent。
2. **等待回复**：它会回复确认收到。
3. **逐步攻克**：你回复它：“开始生成 Phase 1 的代码”。
4. **测试**：拿到 Phase 1 代码后，放到你的 `shared` 目录下，跑一下看看有没有语法报错。
5. **继续**：没问题后，告诉它：“Phase 1 完美，继续生成 Phase 2 HMM 的代码”。

这样分步执行，你能完全掌控代码的节奏，而且出了 bug 也能精确锁定是哪一步的问题。祝你顺利拿下 PJ2！随时沟通！



以下是任务原文档：Project 2：命名实体识别
人工智能(H)26春
1 项目总体说明
本项目围绕命名实体识别（NamedEntityRecognition, NER）任务展开，共包含HMM、
CRF、Transformer+CRF 三个部分。
• 开发语言要求：开发语言不限；不同部分对机器学习框架的使用限制见各部分说
明。
• 项目组成：本项目共包含三个实现部分，另设面试考查、实验文档与Bonus：– 第一部分：HMM实现NER，占20分；– 第二部分：CRF实现NER，占20分；– 第三部分：Transformer+CRF实现NER，占20分；– 面试与代码解释，占15分；– 实验文档，占25分；– Bonus最高10分。
• 数据说明：项目提供中文和英文两个NER数据集，均包含训练集、验证集与标签
说明。面试环节将现场提供测试集，测试集格式与训练集、验证集一致。
• 学术规范：严禁任何形式的抄袭行为，包括但不限于直接复制他人代码、提交未经
说明来源的现成代码、使用往年代码后不理解实现细节等。一经发现，相关双方均
按零分处理。面试环节将结合提交代码与实验文档进行提问，请确保自己真正理解
所提交内容。
• 提交时限：请严格按照规定时间提交作业。逾期提交将按每天扣10分处理，直至该
项目分数扣完为止。Deadline: 2026/5/18/23:59:59（UTC+8）
• 答疑方式：如对项目要求、数据格式或评测方式有疑问，可在课程群内提问，或通
过助教个人微信或邮箱联系咨询。（{xhwang24,huangzs25}@m.fudan.edu.cn）
1
人工智能(H)26春
Project 2
2 任务一：HMM实现命名实体识别（20分）
2.1 任务内容
本部分要求手写HMM模型，完成命名实体识别任务。
2.2 具体要求
项目
要求说明
实现限制
运行要求
手写HMM模型，不能使用机器学习框架。
代码应能在中文、英文两个数据集上完整运行，并生成符合评
测脚本格式的预测结果。
3 任务二：CRF实现命名实体识别（20分）
3.1 任务内容
本部分要求使用CRF模型完成命名实体识别任务。
3.2 具体要求
项目
要求说明
框架限制
结果输出
可以使用机器学习框架，但必须理解CRF完成NER的原理，面
试时会提问。
需要在中文、英文两个数据集上完成训练与验证，并能生成与
样例一致的预测文件。
3.3 参考资料
• Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence
Data
• Discriminative Training Methods for Hidden Markov Models: Theory and Experiments
with Perceptron Algorithms
• 其他资料可以自行寻找。
2
人工智能(H)26春
Project 2
4 任务三：Transformer+CRF实现命名实体识别（20分）
4.1 任务内容
本部分要求使用Transformer+CRF模型完成命名实体识别任务。
4.2 具体要求
项目
要求说明
Transformer 部分
CRF 部分
预训练模型
Transformer 部分可以使用Pytorch等深度学习框架。
CRF 部分必须手写完成。
有条件的同学也可以使用BERT等预训练模型完成此任务。
4.3 参考资料
• Transformer 原文 Attention Is All You Need
• 其他资料可以自行寻找。
5 数据、评测与面试说明
5.1 数据格式
项目提供中文与英文两个数据集。每个数据集均包含训练集、验证集和标签说明文件：
• train.txt 与 validation.txt 每行包含一个 token 及其实体标签，中间以空格分
隔；句子之间以空行分隔。
• 中文数据集共有33种tag，包含8类实体；英文数据集共有9种tag，包含4类实
体。
• 具体标签含义请阅读对应数据集目录下的tag.txt。
5.2 评测方式
NER任务的测试分数以check.py输出的micro avgF1-score为准。运行评测脚本需要安
装scikit-learn：
pip install scikit-learn-i https://pypi.mirrors.ustc.edu.cn/simple
预测结果文件应与example_data/example_my_result.txt 格式一致，即每个非空
行包含原token与预测标签，并保持与测试文件相同的行数和空行位置。
3
人工智能(H)26春
Project 2
5.3 面试说明
面试时将提供与训练集、验证集格式完全相同的test.txt，要求测试后生成与example_data/
example_my_result.txt 格式相同的结果文件，方便check.py运行。面试时会对代码进
行提问。
6 评分标准
评分项
要求说明
HMM实现（20分） 手写HMM模型，能够正确训练、解码并在两个数据集上生成
有效结果。
CRF 实现（20分）
完成CRF序列标注模型，模型能够正确运行并收敛。
Transformer+CRF 实现
（20分）
面试与代码解释（15
分）
实验文档（25分）
Bonus（最高10分）
完成Transformer 编码器与手写CRF层的结合，代码能够正确
训练与预测。
能清楚解释模型原理、代码实现、实验现象与提交结果。
文档内容完整、结构清晰，包含代码结构、模型设计、参数
设置、实验结果、对比分析与总结。
尝试理解课堂中使用CRF进行中文分词的例子，并基于给定
template_for_crf.utf8 模板将手写CRF应用于NER任务。
7 提交要求
请将所有代码与实验文档统一放入“学号-姓名”文件夹中，并打包上传至elearning。
4