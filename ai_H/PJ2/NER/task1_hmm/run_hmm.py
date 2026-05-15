"""
task1_hmm/run_hmm.py
--------------------
Task 1 入口脚本。
用法：
    python task1_hmm/run_hmm.py \\
        --train  data/zh/train.txt \\
        --val    data/zh/validation.txt \\
        --output results/hmm_pred_zh.txt

面试时将 --val 换成 --val test.txt 即可。
"""

import argparse
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.data_utils import load_data, write_predictions, evaluate
from task1_hmm.hmm import HMM
from task1_hmm.viterbi import predict


def main():
    parser = argparse.ArgumentParser(description="HMM NER")
    parser.add_argument("--train",  required=True, help="训练集路径")
    parser.add_argument("--val",    required=True, help="验证集/测试集路径")
    parser.add_argument("--output", required=True, help="预测结果输出路径")
    parser.add_argument("--alpha",  type=float, default=1e-6,
                        help="Laplace 平滑系数（默认 1e-6）")
    args = parser.parse_args()

    # 1. 读取数据
    print(f"读取训练集：{args.train}")
    train_sents = load_data(args.train)
    print(f"  → {len(train_sents)} 条句子")

    print(f"读取验证集：{args.val}")
    val_sents = load_data(args.val)
    print(f"  → {len(val_sents)} 条句子")

    # 2. 训练 HMM
    print(f"\n训练 HMM（alpha={args.alpha}）...")
    model = HMM(alpha=args.alpha)
    model.train(train_sents)
    print(f"  标签数：{len(model.tags)}")
    print(f"  词表大小：{len(model.vocab)}")

    # 3. Viterbi 解码
    print("\n解码验证集...")
    val_tokens = [[tok for tok, _ in sent] for sent in val_sents]
    val_preds  = predict(model, val_tokens)

    # 4. 本地评测
    result = evaluate(val_sents, val_preds)
    print(f"\n验证集评测结果：")
    print(f"  Precision : {result['precision']:.4f}")
    print(f"  Recall    : {result['recall']:.4f}")
    print(f"  F1        : {result['f1']:.4f}")

    # 5. 写出预测文件
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    write_predictions(args.output, val_tokens, val_preds)
    print(f"\n预测文件已写出：{args.output}")
    print("可用 check.py 验证格式是否正确。")


if __name__ == "__main__":
    main()
