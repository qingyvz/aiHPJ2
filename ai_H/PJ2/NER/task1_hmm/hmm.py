"""
task1_hmm/hmm.py
----------------
手写 HMM 模型 —— 训练阶段。
实现三矩阵的统计估计（加 Laplace 平滑）和 log 概率转换。
不使用任何 ML 框架，仅用 Python 标准库。
"""

import math
from collections import defaultdict
from typing import Dict, List, Tuple

# 从共享工具导入类型别名
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.data_utils import Sentence


# 用于 OOV（未登录词）的极小 log 概率
# 含义：若某词从未在训练集出现，给它一个均匀分布下的对数概率
LOG_ZERO = float("-inf")


class HMM:
    """
    隐马尔可夫模型（Hidden Markov Model）。

    三个核心参数（均以 log 概率存储，避免连乘下溢）：
        log_pi[tag]          —— 初始概率：序列第一个位置标签为 tag 的 log 概率
        log_A[tag_prev][tag] —— 转移概率：前一标签为 tag_prev、当前为 tag 的 log 概率
        log_B[tag][word]     —— 发射概率：当前标签为 tag、观测到 word 的 log 概率

    训练方式：最大似然估计 + Laplace 平滑（alpha）。
    """

    def __init__(self, alpha: float = 1e-6):
        """
        alpha：Laplace 平滑系数。
               太大 → 平滑过度，模型退化为均匀分布；
               太小 → OOV 词概率接近 0，解码出 -inf。
               推荐范围：1e-6 ~ 0.1，可在验证集上调。
        """
        self.alpha = alpha

        # 标签集与词表（训练后填充）
        self.tags: List[str] = []
        self.tag2id: Dict[str, int] = {}
        self.vocab: set = set()

        # log 概率表
        self.log_pi: Dict[str, float] = {}
        self.log_A: Dict[str, Dict[str, float]] = {}
        self.log_B: Dict[str, Dict[str, float]] = {}

        # OOV 时每个标签的 log 发射概率（均匀分布的对数）
        self.log_unk: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------

    def train(self, sentences: List[Sentence]) -> None:
        """
        从训练句子中统计三矩阵的计数，然后做 Laplace 平滑并转为 log 概率。
        """
        # 1. 收集标签集和词表
        tag_set = {tag for sent in sentences for _, tag in sent}
        self.tags = sorted(tag_set)
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.vocab = {word for sent in sentences for word, _ in sent}

        n_tags = len(self.tags)
        n_vocab = len(self.vocab)

        # 2. 计数
        pi_count: Dict[str, float] = defaultdict(float)   # 初始标签计数
        A_count: Dict[str, Dict[str, float]] = {          # 转移计数
            t: defaultdict(float) for t in self.tags
        }
        B_count: Dict[str, Dict[str, float]] = {          # 发射计数
            t: defaultdict(float) for t in self.tags
        }

        for sent in sentences:
            for i, (word, tag) in enumerate(sent):
                if i == 0:
                    pi_count[tag] += 1
                else:
                    prev_tag = sent[i - 1][1]
                    A_count[prev_tag][tag] += 1
                B_count[tag][word] += 1

        # 3. Laplace 平滑 → log 概率
        #    公式：log P(x) = log( (count + alpha) / (total + alpha * size) )

        total_sents = len(sentences)

        # π：初始概率
        self.log_pi = {
            t: math.log(
                (pi_count[t] + self.alpha) /
                (total_sents + self.alpha * n_tags)
            )
            for t in self.tags
        }

        # A：转移概率
        self.log_A = {}
        for s in self.tags:
            total_s = sum(A_count[s].values())
            self.log_A[s] = {
                t: math.log(
                    (A_count[s][t] + self.alpha) /
                    (total_s + self.alpha * n_tags)
                )
                for t in self.tags
            }

        # B：发射概率
        self.log_B = {}
        self.log_unk = {}
        for t in self.tags:
            total_t = sum(B_count[t].values())
            denom = total_t + self.alpha * (n_vocab + 1)   # +1 for <UNK> slot
            self.log_B[t] = {
                word: math.log((B_count[t][word] + self.alpha) / denom)
                for word in self.vocab
            }
            # OOV：假设未见词落在 <UNK> slot，概率 = alpha / denom
            self.log_unk[t] = math.log(self.alpha / denom)

    # ------------------------------------------------------------------
    # 查询接口（供 Viterbi 使用）
    # ------------------------------------------------------------------

    def emit(self, tag: str, word: str) -> float:
        """返回 log P(word | tag)，未登录词返回 log_unk。"""
        return self.log_B[tag].get(word, self.log_unk[tag])

    def transit(self, prev_tag: str, tag: str) -> float:
        """返回 log P(tag | prev_tag)。"""
        return self.log_A[prev_tag][tag]

    def init(self, tag: str) -> float:
        """返回 log P(tag) 作为初始概率。"""
        return self.log_pi[tag]