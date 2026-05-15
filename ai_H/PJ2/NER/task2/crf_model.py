

import re

def word_shape(word):
    shape = ""
    for c in word:
        if c.isupper():
            shape += "X"
        elif c.islower():
            shape += "x"
        elif c.isdigit():
            shape += "d"
        else:
            shape += c
    # simplify shape, e.g., XXxx -> Xx
    return re.sub(r'(.)\1+', r'\1', shape)

def extract_features_en(sent, i):
    word = sent[i][0]
    
    features = {
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word.istitle()': word.istitle(),
        'word.isupper()': word.isupper(),
        'word.shape': word_shape(word),
        'word.prefix-2': word[:2],
        'word.prefix-3': word[:3],
        'word.suffix-2': word[-2:],
        'word.suffix-3': word[-3:],
    }
    
    if i > 0:
        word1 = sent[i-1][0]
        features.update({
            '-1:word.lower()': word1.lower(),
            '-1:word.istitle()': word1.istitle(),
            '-1:word.isupper()': word1.isupper(),
        })
    else:
        features['BOS'] = True
        
    if i > 1:
        word2 = sent[i-2][0]
        features.update({
            '-2:word.lower()': word2.lower(),
        })
        
    if i < len(sent) - 1:
        word1 = sent[i+1][0]
        features.update({
            '+1:word.lower()': word1.lower(),
            '+1:word.istitle()': word1.istitle(),
            '+1:word.isupper()': word1.isupper(),
        })
    else:
        features['EOS'] = True
        
    if i < len(sent) - 2:
        word2 = sent[i+2][0]
        features.update({
            '+2:word.lower()': word2.lower(),
        })
        
    return features


def extract_features_zh(sent, i):
    char = sent[i][0]
    
    features = {
        'bias': 1.0,
        'char': char,
    }
    
    if i > 0:
        char1 = sent[i-1][0]
        features.update({
            '-1:char': char1,
            'bigram_left': char1 + char,
        })
    else:
        features['BOS'] = True
        
    if i > 1:
        char2 = sent[i-2][0]
        features.update({
            '-2:char': char2,
        })
        
    if i < len(sent) - 1:
        char1 = sent[i+1][0]
        features.update({
            '+1:char': char1,
            'bigram_right': char + char1,
        })
    else:
        features['EOS'] = True
        
    if i < len(sent) - 2:
        char2 = sent[i+2][0]
        features.update({
            '+2:char': char2,
        })
        
    return features

def sent2features(sent, language):
    if language.lower() == 'english':
        return [extract_features_en(sent, i) for i in range(len(sent))]
    elif language.lower() == 'chinese':
        return [extract_features_zh(sent, i) for i in range(len(sent))]
    else:
        raise ValueError("Language must be 'english' or 'chinese'")

def sent2labels(sent):
    return [label for token, label in sent]

def sent2tokens(sent):
    return [token for token, label in sent]
