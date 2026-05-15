import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from shared.data_utils import load_data
import torch
from torch.utils.data import Dataset, DataLoader

class NERDataset(Dataset):
    def __init__(self, data, word2id, tag2id, pad_token_id=0, unk_token_id=1, pad_tag_id=-100):
        self.data = data
        self.word2id = word2id
        self.tag2id = tag2id
        self.pad_token_id = pad_token_id
        self.unk_token_id = unk_token_id
        self.pad_tag_id = pad_tag_id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sentence = self.data[idx]
        word_ids = [self.word2id.get(w, self.unk_token_id) for w, t in sentence]
        tag_ids = [self.tag2id[t] for w, t in sentence] if len(sentence) > 0 and len(sentence[0]) > 1 else []
        return torch.tensor(word_ids, dtype=torch.long), torch.tensor(tag_ids, dtype=torch.long)

def collate_fn(batch, pad_token_id=0, pad_tag_id=-100):
    words, tags = zip(*batch)
    lengths = torch.tensor([len(w) for w in words])
    max_len = max(lengths)
    
    padded_words = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    padded_tags = torch.full((len(batch), max_len), pad_tag_id, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    
    for i, (w, t) in enumerate(zip(words, tags)):
        padded_words[i, :len(w)] = w
        padded_tags[i, :len(t)] = t
        mask[i, :len(w)] = True
        
    return padded_words, padded_tags, mask

def build_vocab(data, min_freq=1):
    word_freq = {}
    for sentence in data:
        for w, _ in sentence:
            word_freq[w] = word_freq.get(w, 0) + 1
            
    word2id = {"<PAD>": 0, "<UNK>": 1}
    for w, freq in word_freq.items():
        if freq >= min_freq:
            word2id[w] = len(word2id)
            
    return word2id

def build_tag_vocab(data):
    tags = set()
    for sentence in data:
        for _, t in sentence:
            tags.add(t)
    # Give reproducible order, starting with O usually, but let's just sort
    sorted_tags = sorted(list(tags))
    if 'O' in sorted_tags:
        sorted_tags.remove('O')
        sorted_tags = ['O'] + sorted_tags
    tag2id = {t: i for i, t in enumerate(sorted_tags)}
    return tag2id, sorted_tags

def get_dataloader(data, word2id, tag2id, batch_size=32, shuffle=True):
    dataset = NERDataset(data, word2id, tag2id)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda b: collate_fn(b, pad_token_id=0, pad_tag_id=-100))
