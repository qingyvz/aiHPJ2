"""
shared/data_utils.py
--------------------
公共数据读取与评测工具，三个 Task 共用。
不依赖任何 ML 框架，纯标准库实现。
"""

from typing import List, Tuple, Dict


# ---------- 类型别名 ----------
# 一个句子 = [(token, tag), ...]
Sentence = List[Tuple[str, str]]


# ---------- 数据读取 ----------

def load_data(filepath: str) -> List[Sentence]:
    """
    读取 CoNLL 格式文件。
    每行格式：  token<空格>tag
    句子之间：  空行分隔

    返回：句子列表，每个句子是 (token, tag) 对的列表。
    """
    sentences: List[Sentence] = []
    current: Sentence = []

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.strip() == "":          # 空行 → 句子结束
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    token, tag = parts[0], parts[1]
                    current.append((token, tag))
                # 若只有 token（测试集可能无标签），tag 设为 "O"
                elif len(parts) == 1:
                    current.append((parts[0], "O"))

    if current:                              # 文件末尾无空行时兜底
        sentences.append(current)

    return sentences


def load_tokens_only(filepath: str) -> List[List[str]]:
    """
    只读取 token（用于推理阶段，测试集无标签时使用）。
    """
    sentences = load_data(filepath)
    return [[token for token, _ in sent] for sent in sentences]


# ---------- 词表 / 标签表构建 ----------

def build_vocab(sentences: List[Sentence]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    从训练集构建词表。
    返回 (word2id, id2word)。
    包含特殊符号 <PAD> 和 <UNK>。
    """
    word_set = {token for sent in sentences for token, _ in sent}
    word2id = {"<PAD>": 0, "<UNK>": 1}
    for w in sorted(word_set):
        word2id[w] = len(word2id)
    id2word = {i: w for w, i in word2id.items()}
    return word2id, id2word


def build_tag_vocab(sentences: List[Sentence]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    从训练集构建标签表。
    返回 (tag2id, id2tag)。
    """
    tag_set = {tag for sent in sentences for _, tag in sent}
    tag2id = {t: i for i, t in enumerate(sorted(tag_set))}
    id2tag = {i: t for t, i in tag2id.items()}
    return tag2id, id2tag


# ---------- 预测结果写出 ----------

def write_predictions(
    filepath: str,
    sentences_tokens: List[List[str]],
    sentences_preds: List[List[str]],
) -> None:
    """
    将预测结果写成与 example_my_result.txt 相同的格式。

    格式：
        token<空格>预测标签
        （句子之间空行）
    """
    assert len(sentences_tokens) == len(sentences_preds), \
        "句子数量不一致，检查预测输出"

    with open(filepath, "w", encoding="utf-8") as f:
        for tokens, preds in zip(sentences_tokens, sentences_preds):
            assert len(tokens) == len(preds), \
                f"句子长度不一致: tokens={len(tokens)}, preds={len(preds)}"
            for token, pred in zip(tokens, preds):
                f.write(f"{token} {pred}\n")
            f.write("\n")          # 句子间空行


# ---------- 简易本地评测（复现 check.py 逻辑） ----------

def evaluate(
    gold_sentences: List[Sentence],
    pred_sentences: List[List[str]],
) -> Dict[str, float]:
    """
    计算 token 级别的 micro F1（与 check.py 行为一致）。
    gold_sentences：带真实标签的句子列表。
    pred_sentences：预测标签列表（与 gold 一一对应）。

    返回：{"precision": ..., "recall": ..., "f1": ...}
    """
    tp = fp = fn = 0

    for gold_sent, pred_tags in zip(gold_sentences, pred_sentences):
        for (_, gold_tag), pred_tag in zip(gold_sent, pred_tags):
            if gold_tag != "O":
                if pred_tag == gold_tag:
                    tp += 1
                else:
                    fn += 1
            if pred_tag != "O":
                if pred_tag != gold_tag:
                    fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {"precision": precision, "recall": recall, "f1": f1}