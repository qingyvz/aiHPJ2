import os
import argparse
import joblib
import sklearn_crfsuite

from crf_model import sent2features, sent2labels
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_data(file_path):
    sentences = []
    current_sentence = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_sentence:
                    sentences.append(current_sentence)
                    current_sentence = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    current_sentence.append((parts[0], parts[-1]))
        
        if current_sentence:
            sentences.append(current_sentence)
            
    return sentences

def write_results(file_path, sentences, y_pred):
    with open(file_path, 'w', encoding='utf-8') as f:
        for i, sent in enumerate(sentences):
            for j, (token, true_label) in enumerate(sent):
                pred_label = y_pred[i][j]
                f.write(f"{token} {pred_label}\n")
            f.write("\n")

def main():
    parser = argparse.ArgumentParser(description="CRF for NER")
    parser.add_argument("--lang", type=str, required=True, choices=["english", "chinese"], help="Language: english or chinese")
    parser.add_argument("--train", type=str, required=True, help="Path to training data")
    parser.add_argument("--test", type=str, required=True, help="Path to validation data")
    parser.add_argument("--output", type=str, required=True, help="Path to output predictions")
    parser.add_argument("--model", type=str, default="crf_model.pkl", help="Path to save the model")
    
    args = parser.parse_args()
    
    print(f"Loading {args.lang} data...")
    train_sents = load_data(args.train)
    test_sents = load_data(args.test)
    
    print("Extracting features...")
    X_train = [sent2features(s, args.lang) for s in train_sents]
    y_train = [sent2labels(s) for s in train_sents]
    
    X_test = [sent2features(s, args.lang) for s in test_sents]
    y_test = [sent2labels(s) for s in test_sents]
    
    print("Training CRF model...")
    crf = sklearn_crfsuite.CRF(
        algorithm='lbfgs',
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True
    )
    crf.fit(X_train, y_train)
    
    print(f"Saving model to {args.model}...")
    joblib.dump(crf, args.model)
    
    print("Predicting...")
    y_pred = crf.predict(X_test)
    
    print(f"Writing results to {args.output}...")
    write_results(args.output, test_sents, y_pred)
    
    print("Done!")

if __name__ == "__main__":
    main()
