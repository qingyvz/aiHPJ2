"""
task1_hmm/viterbi.py
--------------------
Viterbi 算法：给定 HMM 模型和观测序列，找出最优标签路径。
纯 Python 实现，不依赖任何框架。

算法核心思想（动态规划）：
    dp[i][s]  = 到第 i 个位置、当前标签为 s 时，前缀路径的最大 log 概率
    bp[i][s]  = 达到 dp[i][s] 时，第 i-1 位置的最优标签（回溯指针）

递推：
    dp[0][s]  = log_pi[s] + log_B[s][x_0]
    dp[i][s]  = max_{t} { dp[i-1][t] + log_A[t][s] } + log_B[s][x_i]

解码：从最后一位找最大 dp[T-1][s]，然后沿 bp 回溯。
"""

from typing import List
from task1_hmm.hmm import HMM


def viterbi(model: HMM, tokens: List[str]) -> List[str]:
    """
    对一条 token 序列做 Viterbi 解码，返回最优标签序列。

    参数
    ----
    model  : 已训练好的 HMM 实例
    tokens : 待标注的 token 列表，如 ["北京", "大学", "的"]

    返回
    ----
    tags   : 与 tokens 等长的标签列表，如 ["B-LOC", "I-LOC", "O"]
    """
    T = len(tokens)
    tags = model.tags          # 所有可能标签
    N = len(tags)

    if T == 0:
        return []

    # ---- 初始化 DP 表和回溯指针 ----
    # dp[s]  : 当前位置、标签为 tags[s] 时的最优 log 概率
    # bp[i]  : 第 i 位置的回溯指针列表，bp[i][s] = 上一步最优标签的索引
    dp = [float("-inf")] * N
    bp = [[0] * N for _ in range(T)]   # bp[0] 不使用，占位

    # ---- 第 0 步：初始化 ----
    for s, tag in enumerate(tags):
        emit_s = model.emit(tag, tokens[0])
        # dp[s] = model.init(tag) + emit_s
        dp[s] = model.init(tag) + emit_s

    # ---- 递推：第 1 ~ T-1 步 ----
    for i in range(1, T):
        new_dp = [float("-inf")] * N

        for s, tag in enumerate(tags):
            emit_s = model.emit(tag, tokens[i])
            
            # If word is unknown
            if tokens[i] not in model.vocab:
                word = tokens[i]
                lw = word.lower()
                
                if lw in model.vocab:
                    # fallback to lower case emission probability
                    emit_s = model.emit(tag, lw)
                    # if we fallback to lowercase and tag != O, give it a title boost
                    if tag != "O" and (word.istitle() or word.isupper()):
                        if "PER" in tag:
                            emit_s += 12.0
                        elif "ORG" in tag:
                            emit_s += 10.0
                        elif "LOC" in tag:
                            emit_s += 8.0
                        else:
                            emit_s += 6.0
                else:
                    if tag != "O":
                        if word.istitle():
                            if "PER" in tag:
                                emit_s += 12.0
                            elif "LOC" in tag:
                                emit_s += 8.0
                            else:
                                emit_s += 6.0
                        elif word.isupper():
                            if "ORG" in tag:
                                emit_s += 12.0
                            else:
                                emit_s += 8.0
                        elif word.islower():
                            emit_s -= 20.0
                        elif any(c.isdigit() for c in word):
                            emit_s -= 20.0
                        
                        if "-" in word and "MISC" in tag:
                            emit_s += 5.0
                    else:
                        if word.islower():
                            emit_s += 10.0
                        if any(c.isdigit() for c in word):
                            emit_s += 10.0

            best_score = float("-inf")
            best_prev  = 0

            for t, prev_tag in enumerate(tags):
                score = dp[t] + model.transit(prev_tag, tag)
                if score > best_score:
                    best_score = score
                    best_prev  = t

            new_dp[s]  = best_score + emit_s
            bp[i][s]   = best_prev

        dp = new_dp

    # ---- 回溯 ----
    # 从最后一步找得分最高的标签
    best_last = max(range(N), key=lambda s: dp[s])

    path = [0] * T
    path[T - 1] = best_last
    for i in range(T - 2, -1, -1):
        path[i] = bp[i + 1][path[i + 1]]

    return [tags[s] for s in path]


def predict(model: HMM, sentences: List[List[str]]) -> List[List[str]]:
    """
    对多条句子批量解码。

    参数
    ----
    model     : 已训练好的 HMM 实例
    sentences : token 序列列表

    返回
    ----
    每条句子对应的预测标签列表
    """
    return [viterbi(model, tokens) for tokens in sentences]
