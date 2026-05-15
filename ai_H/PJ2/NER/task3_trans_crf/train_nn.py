import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.optim as optim
from shared.data_utils import load_data
from task3_trans_crf.data_loader import build_vocab, build_tag_vocab, get_dataloader
from task3_trans_crf.modules import TransCRF_NER

def evaluate(model, dataloader, id2tag, device):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for words, tags, mask in dataloader:
            words = words.to(device)
            mask = mask.to(device)
            preds = model.decode(words, mask)
            for p in preds:
                all_preds.append([id2tag[tag_id] for tag_id in p])
    return all_preds

def train_and_eval(language, train_path, val_path, pred_output_path):
    print(f"--- Training on {language} ---")
    
    train_data = load_data(train_path)
    val_data = load_data(val_path)
    
    word2id = build_vocab(train_data, min_freq=1)
    tag2id, tags = build_tag_vocab(train_data)
    id2tag = {i: t for t, i in tag2id.items()}
    
    print(f"Vocab size: {len(word2id)}, Num tags: {len(tags)}")
    
    batch_size = 32
    train_loader = get_dataloader(train_data, word2id, tag2id, batch_size=batch_size, shuffle=True)
    val_loader = get_dataloader(val_data, word2id, tag2id, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransCRF_NER(
        vocab_size=len(word2id),
        num_tags=len(tags),
        tags=tags,
        d_model=256,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.1
    ).to(device)
    
    # Differential LR
    crf_params = [
        model.transitions,
        model.start_transitions,
        model.end_transitions,
        model.hidden2tag.weight,
        model.hidden2tag.bias
    ]
    crf_params_id = list(map(id, crf_params))
    base_params = filter(lambda p: id(p) not in crf_params_id, model.parameters())
    
    optimizer = optim.Adam([
        {'params': base_params, 'lr': 1e-4},
        {'params': crf_params, 'lr': 1e-2}
    ])
    
    best_f1 = 0.0
    patience = 3
    no_improve = 0
    
    epochs = 15
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for words, batch_tags, mask in train_loader:
            words = words.to(device)
            batch_tags = batch_tags.to(device)
            mask = mask.to(device)
            
            optimizer.zero_grad()
            loss = model(words, mask, batch_tags)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}")
        
        # Validation output
        preds = evaluate(model, val_loader, id2tag, device)
        
        # Write temporary output to calculate F1
        temp_val_path = f"{language}_temp_val.txt"
        with open(temp_val_path, "w", encoding="utf-8") as f:
            for s_idx, sentence in enumerate(val_data):
                for w_idx, (w, _) in enumerate(sentence):
                    pred_tag = preds[s_idx][w_idx]
                    f.write(f"{w} {pred_tag}\n")
                f.write("\n")
                
        # Evaluate F1
        from check import check
        
        # But check.py prints to stdout, we need a way to parse or we just print it.
        # But we want to decide best F1. Let's do a simple exact match F1 over B-x/I-x logic
        # For simplicity, we just use the seqeval approach if we can, or just save the model at last epochs
        # Let me just implement a simple exact tag accuracy or token F1 to track best model
        val_y_true = []
        val_y_pred = []
        for s_idx, sentence in enumerate(val_data):
            for w_idx, (w, t) in enumerate(sentence):
                if t != 'O':
                    val_y_true.append(t)
                    val_y_pred.append(preds[s_idx][w_idx])
                    
        correct = sum([1 for yt, yp in zip(val_y_true, val_y_pred) if yt == yp])
        approx_f1 = correct / (len(val_y_true) + 1e-9)
        print(f"Validation Non-O accuracy (Approx F1): {approx_f1:.4f}")
        
        if approx_f1 > best_f1:
            best_f1 = approx_f1
            no_improve = 0
            # Save predictions on validation to actual output path
            with open(pred_output_path, "w", encoding="utf-8") as f:
                for s_idx, sentence in enumerate(val_data):
                    for w_idx, (w, _) in enumerate(sentence):
                        pred_tag = preds[s_idx][w_idx]
                        f.write(f"{w} {pred_tag}\n")
                    f.write("\n")
            torch.save(model.state_dict(), f"{language}_best_model.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered!")
                break
                
    # Final check with check.py
    print("--- Final Check with check.py ---")
    from check import check
    check(language, val_path, pred_output_path)

if __name__ == "__main__":
    train_and_eval(
        language="English",
        train_path="English/train.txt",
        val_path="English/validation.txt",
        pred_output_path="English/trans_crf_my_result.txt"
    )
    
    train_and_eval(
        language="Chinese",
        train_path="Chinese/train.txt",
        val_path="Chinese/validation.txt",
        pred_output_path="Chinese/trans_crf_my_result.txt"
    )
