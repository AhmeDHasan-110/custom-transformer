import torch
import torch.nn as nn

class PositionalEncoder(nn.Module):
    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        vertical_pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)

        exp = torch.arange(0, d_model, 2) / d_model
        horizontal_pos = (1 / (torch.tensor(10000.0).pow(exp))).repeat_interleave(2)
        horizontal_pos = horizontal_pos.unsqueeze(0)

        pe_matrix = torch.matmul(vertical_pos, horizontal_pos)
        pe_matrix[:, 0::2] = torch.sin(pe_matrix[:, 0::2])
        pe_matrix[:, 1::2] = torch.cos(pe_matrix[:, 1::2])

        self.register_buffer('pe_matrix', pe_matrix.unsqueeze(0))

    def forward(self, x):
        return x + self.pe_matrix[:, :x.size(1)]
    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_head = d_model // num_heads

        self.w_query = nn.Linear(d_model, d_model)
        self.w_key = nn.Linear(d_model, d_model)
        self.w_value = nn.Linear(d_model, d_model)

        self.linear = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size, seq_len, _ = q.shape

        q = self.w_query(q).view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        k = self.w_key(k).view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        v = self.w_value(v).view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(2, 3)) / torch.sqrt(torch.tensor(self.d_head))
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        norm_scores = torch.softmax(scores, dim=-1)
        attn_v = torch.matmul(norm_scores, v)

        attn_v = attn_v.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.linear(attn_v)

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.expand = nn.Linear(d_model, d_ff)
        self.compress = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.compress(self.relu(self.expand(x)))

class EncoderLayer(nn.Module):
    def __init__(self, num_heads: int, d_model: int, d_ff: int, p_dropout: float):
        super().__init__()
        self.attn = MultiHeadAttention(num_heads, d_model)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()
        self.dropout = nn.Dropout(p_dropout)
    
    def forward(self, x, mask=None):
        x = self.norm1(x + self.dropout(self.attn(x, x, x, mask)))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, num_heads: int, d_model: int, d_ff: int, p_dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(num_heads, d_model)
        self.cross_attn = MultiHeadAttention(num_heads, d_model)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()
        self.norm3 = nn.LayerNorm()
        self.dropout = nn.Dropout(p_dropout)
    
    def forward(self, x, enc_output, dec_mask, enc_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, dec_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_output, enc_output, enc_mask)))
        ff_out = self.ff(x)
        x = self.norm3(x + self.dropout(ff_out))
        return x

class Transformer(nn.Module):
    def __init__(
            self, 
            d_model, 
            max_seq_len,
            num_layers,
            num_heads,
            d_ff,
            src_vocab_size,
            trg_vocab_size,
            p_dropout,
            pad_id
        ):
        super().__init__()
        self.pad_id = pad_id
        self.pe = PositionalEncoder(max_seq_len, d_model)

        self.src_embd = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.trg_embd = nn.Embedding(trg_vocab_size, d_model, padding_idx=pad_id)

        self.encoders = nn.ModuleList([
            EncoderLayer(num_heads, d_model, d_ff, p_dropout) for _ in range(num_layers)
        ])
        self.decoders = nn.ModuleList([
            DecoderLayer(num_heads, d_model, d_ff, p_dropout) for _ in range(num_layers)
        ])

        self.fc = nn.Linear(d_model, trg_vocab_size)


    def forward(self, src_idx, trg_idx):
        enc_mask, dec_mask = self._gen_mask(src_idx, trg_idx, self.pad_id)

        enc_input = self.pe(self.src_embd(src_idx))
        for enc_layer in self.encoders:
            enc_input = enc_layer(enc_input, enc_mask)
        
        dec_input = self.pe(self.trg_embd(trg_idx))
        for dec_layer in self.decoders:
            dec_input = dec_layer(dec_input, enc_input, dec_mask, enc_mask)
        
        logits = self.fc(dec_input)
        return logits

    def _gen_mask(self, src_idx, trg_idx, pad_id):
        device = src_idx.device
        enc_mask = (src_idx == pad_id).unsqueeze(1).unsqueeze(2) # N, 1, 1, src_seq_len
        
        pad_trg_mask = (trg_idx == pad_id).unsqueeze(1) # N, 1, trg_seq_len

        seq_len = trg_idx.shape[1]
        tri_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), 
            diagonal=1
        ).bool().unsqueeze(0) # 1, trg_seq_len, trg_seq_len

        dec_mask = (pad_trg_mask | tri_mask).unsqueeze(1) # N, 1, 1, trg_seq_len

        return enc_mask, dec_mask
