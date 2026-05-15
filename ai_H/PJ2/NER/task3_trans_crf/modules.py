import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Arguments:
            x: Tensor, shape ``[seq_len, batch_size, embedding_dim]``
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

def build_transition_mask(tags):
    """
    tags: list of tag strings.
    returns mask matrix of size (num_tags, num_tags), True if valid, False if invalid.
    Transitions are from i to j (matrix[i, j]).
    """
    num_tags = len(tags)
    mask = torch.ones(num_tags, num_tags, dtype=torch.bool)
    
    for i, t_from in enumerate(tags):
        for j, t_to in enumerate(tags):
            # English BIO constraints
            if t_to.startswith('I-'):
                t_to_type = t_to[2:]
                # can only transition to I-XXX from B-XXX or I-XXX
                if t_from == 'O':
                    mask[i, j] = False
                elif t_from.startswith('B-') or t_from.startswith('I-'):
                    t_from_type = t_from[2:]
                    if t_from_type != t_to_type:
                        mask[i, j] = False
            
            # Chinese BMES constraints
            if t_to.startswith('M-') or t_to.startswith('E-'):
                t_to_type = t_to[2:]
                if t_from == 'O' or t_from.startswith('S-') or t_from.startswith('E-'):
                    mask[i, j] = False
                elif t_from.startswith('B-') or t_from.startswith('M-'):
                    t_from_type = t_from[2:]
                    if t_from_type != t_to_type:
                        mask[i, j] = False
                        
            if t_from.startswith('B-') or t_from.startswith('M-'):
                if t_to == 'O' or t_to.startswith('B-') or t_to.startswith('S-'):
                    mask[i, j] = False
                    
    return mask

class TransCRF_NER(nn.Module):
    def __init__(self, vocab_size, num_tags, tags, d_model=256, nhead=8, num_layers=3, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.num_tags = num_tags
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.hidden2tag = nn.Linear(d_model, num_tags)
        
        # transitions[i, j] = score of transitioning from tag i to tag j
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        
        # start and end transitions
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        
        # Apply mask constraints
        mask = build_transition_mask(tags)
        self.register_buffer('transition_mask', mask)

        # Enforce start mask constraints
        start_mask = torch.ones(num_tags, dtype=torch.bool)
        for i, t in enumerate(tags):
            if t.startswith('I-') or t.startswith('M-') or t.startswith('E-'):
                start_mask[i] = False
        self.register_buffer('start_mask', start_mask)
        
    def _apply_constraints(self):
        with torch.no_grad():
            self.transitions.data.masked_fill_(~self.transition_mask, -10000.0)
            self.start_transitions.data.masked_fill_(~self.start_mask, -10000.0)

    def _get_features(self, x, mask):
        # x: [batch_size, seq_len]
        # Transformer expects [seq_len, batch_size, d_model]
        batch_size, seq_len = x.size()
        embeds = self.embedding(x) 
        embeds = embeds * math.sqrt(embeds.size(-1)) # [B, S, D]
        embeds = embeds.transpose(0, 1) # [S, B, D]
        embeds = self.pos_encoder(embeds)
        
        # key_padding_mask: True means padding (ignore)
        key_padding_mask = ~mask # [B, S]
        
        # src_mask: not needed since bidirectional
        encoded = self.transformer_encoder(embeds, src_key_padding_mask=key_padding_mask) # [S, B, D]
        encoded = encoded.transpose(0, 1) # [B, S, D]
        
        emissions = self.hidden2tag(encoded) # [B, S, num_tags]
        return emissions

    def forward(self, x, mask, tags):
        self._apply_constraints()
        emissions = self._get_features(x, mask)
        score = self._compute_score(emissions, tags, mask)
        partition = self._compute_normalizer(emissions, mask)
        return partition - score

    def _compute_score(self, emissions, tags, mask):
        batch_size, seq_len = emissions.size(0), emissions.size(1)
        score = torch.zeros(batch_size, device=emissions.device)
        
        for b in range(batch_size):
            valid_len = mask[b].sum().item()
            if valid_len == 0:
                continue
                
            b_tags = tags[b, :valid_len]
            # Start score
            score[b] += self.start_transitions[b_tags[0]]
            score[b] += emissions[b, 0, b_tags[0]]
            
            # Transition score
            for i in range(1, valid_len):
                score[b] += self.transitions[b_tags[i-1], b_tags[i]]
                score[b] += emissions[b, i, b_tags[i]]
                
            # End score
            score[b] += self.end_transitions[b_tags[-1]]
            
        return score.mean()

    def _compute_normalizer(self, emissions, mask):
        batch_size, seq_len = emissions.size(0), emissions.size(1)
        
        # Initialize alpha with start transitions + first emission
        # Shape: [batch_size, num_tags]
        alpha = self.start_transitions + emissions[:, 0, :]
        
        for i in range(1, seq_len):
            # [batch_size, 1, num_tags] - prev tag is i, next tag is j
            alpha_expanded = alpha.unsqueeze(2) 
            # [1, num_tags, num_tags]
            transitions_expanded = self.transitions.unsqueeze(0)
            # [batch_size, 1, num_tags]
            emissions_expanded = emissions[:, i, :].unsqueeze(1)
            
            # [batch_size, num_tags, num_tags]
            inner = alpha_expanded + transitions_expanded + emissions_expanded
            
            new_alpha = torch.logsumexp(inner, dim=1)
            
            # Update only valid tokens
            is_valid = mask[:, i].unsqueeze(1) # [batch_size, 1]
            alpha = torch.where(is_valid, new_alpha, alpha)
            
        # Add end transitions
        alpha = alpha + self.end_transitions.unsqueeze(0)
        
        # log_sum_exp over all possible final states
        Z = torch.logsumexp(alpha, dim=1)
        return Z.mean()

    def decode(self, x, mask):
        self._apply_constraints()
        emissions = self._get_features(x, mask)
        batch_size, seq_len = emissions.size(0), emissions.size(1)
        
        best_paths = []
        for b in range(batch_size):
            valid_len = mask[b].sum().item()
            if valid_len == 0:
                best_paths.append([])
                continue
                
            b_emissions = emissions[b, :valid_len]
            
            # Viterbi decoding
            score = self.start_transitions + b_emissions[0]
            backpointers = []
            
            for i in range(1, valid_len):
                # [num_tags_prev, num_tags_next]
                inner = score.unsqueeze(1) + self.transitions + b_emissions[i].unsqueeze(0)
                max_score, best_tag_id = torch.max(inner, dim=0)
                score = max_score
                backpointers.append(best_tag_id.tolist())
                
            # Add end transitions
            score += self.end_transitions
            
            best_tag_id = torch.argmax(score).item()
            path = [best_tag_id]
            
            for bp in reversed(backpointers):
                best_tag_id = bp[best_tag_id]
                path.append(best_tag_id)
                
            path.reverse()
            best_paths.append(path)
            
        return best_paths
