from builtins import float, print, range, super # type: ignore
import torch, math # type: ignore
import torch.nn as nn # type: ignore

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, max_T, num_heads=8, dropout = 0.1, causal=False):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "Equal partitional of heads not possible"
        
        self.h       = num_heads
        self.d_model = d_model
        self.d_head  = self.d_model//self.h
        self.causal  = causal
        
        self.Query = nn.Linear(self.d_model, self.d_model)
        self.Key   = nn.Linear(self.d_model, self.d_model)
        self.Value = nn.Linear(self.d_model, self.d_model)
        
        self.softmax      = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(dropout)
        self.linear_proj  = nn.Linear(self.d_model, self.d_model)
        
        self.register_buffer('causal_mask', torch.triu(torch.ones(max_T, max_T, dtype = torch.bool), diagonal=1))
        
    def forward(self, tokens, key_padding_mask = None):
        """
        tokens: (B, T, d_model)
        attn_mask:
            - (T, T)          -> causal / custom mask, True = mask
            - (B, T, T)       -> per-sample custom mask, True = mask
        key_padding_mask: (B, T), True = PAD (key positions to ignore)
        """
        
        B, T, _ = tokens.size()
        device = tokens.device
        
        # (B, T, d_model)
        Q = self.Query(tokens)
        K = self.Key(tokens)
        V = self.Value(tokens)
        
        # (B, T, d_model) -> (B, T, h, d_head) -> (B, h, T, d_head)
        Q = Q.view(B, T, self.h, self.d_head).transpose(1,2)
        K = K.view(B, T, self.h, self.d_head).transpose(1,2)
        V = V.view(B, T, self.h, self.d_head).transpose(1,2)
        
        # (B, h, T, d_head) @ (B, h, d_head, T) -> (B, h, T, T)
        score = (Q @ K.transpose(-2,-1))/(self.d_head**.5)
        
        # Causal mask (no attending to future positions) 
        # structural
        # (T, T)
        if self.causal:
            assert self.causal_mask.size(0) >= T, "T exceeds max_T"
            causal_mask = self.causal_mask[:T, :T].to(device)
            score = score.masked_fill(causal_mask, float('-inf'))
               
        # key padding mask (mask the PAD keys only)
        # padding
        # (B, T) -> (B, 1, 1, T), True = PAD
        if key_padding_mask is not None:
            assert key_padding_mask.size(0) == B, "key_padding_mask (B,T) must match batch size B"
            assert key_padding_mask.size(1) == T, "key_padding_mask (B,T) must match sequence length T"
            kmp = key_padding_mask.to(device = device, dtype = torch.bool).view(B, 1, 1, T)
            score = score.masked_fill(kmp, float('-inf'))
        attn_weights = self.softmax(score)
        attn = self.attn_dropout(attn_weights)
        # (B, h, T, T) @ (B, h, T, d_head) -> (B, h, T, d_head)
        out = attn @ V
        # (B, h, T, d_head) -> (B, T, h, d_head) -> (B, T, h*d_head) = (B, T, d_model)
        out = out.transpose(1,2).contiguous().view(B, T, self.h*self.d_head)
        out = self.linear_proj(out)
        return out, attn_weights

class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super(FeedForwardNetwork, self).__init__()
        
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
        
    def forward(self, x):
        # x: (B, T, embedding)
        
        # (B, T, embedding) -> (B, T, 4*d_model)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        
        # (B, T, 4*d_model) -> (B, T, d_model)
        x = self.fc2(x)
        
        return x

class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, d_ff, max_T, num_heads=8, dropout = 0.1):
        super(TransformerDecoderBlock, self).__init__()
        
        self.MHA  = MultiHeadAttention(d_model, max_T, num_heads, dropout = dropout, causal=True)
        
        self.LN1 = nn.LayerNorm(d_model)
        self.LN2 = nn.LayerNorm(d_model)
        
        self.FFN  = FeedForwardNetwork(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, key_padding_mask = None):
        """
        x:                (B, T_tgt, d_model)
        enc_out:          (B, T_src, d_model)
        key_padding_mask: (B, T), True = PAD
        """
        
        # MHA sub Layer
        mha_out, _ = self.MHA(self.LN1(x), key_padding_mask = key_padding_mask)
        x = x + self.dropout(mha_out)

        
        # FFN sub layer
        ffn_out = self.FFN(self.LN2(x))
        x = x + self.dropout(ffn_out)
        
        return x

class TransformerDecoder(nn.Module):
    def __init__(self, config):
        super(TransformerDecoder, self).__init__()
        
        self.max_T   = config.Global.max_length-1
        self.d_model = config.model.d_model
        self.num_heads = config.model.num_heads
        self.d_ff = config.model.d_ff
        self.layers = config.model.layers
        self.vocab_size = config.Global.vocab_size
        self.dropout = config.model.dropout if config.modes[config.Global.mode].dropout else 0.0
        
        self.embedding = nn.Embedding(self.vocab_size, self.d_model)
        self.embedding_dropout = nn.Dropout(self.dropout)
        self.final_ln = nn.LayerNorm(self.d_model)
        self.fc_out  = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.make_sin_positional()
        
        self.blocks = nn.ModuleList([
                                        TransformerDecoderBlock(self.d_model, self.d_ff, self.max_T, self.num_heads, dropout = self.dropout) for _ in range(self.layers)
                                    ])
        
    def make_sin_positional(self):
        '''
            This function calculates sin positional encodings
        '''
        assert self.d_model % 2 ==0, 'd_model should be even'
        
        pos = torch.arange(self.max_T, dtype=torch.float32)                   # (max_T,) = (128,)
        pos = pos.unsqueeze(1)                                                # (max_T,) = (128, 1)
        k = torch.arange(self.d_model // 2, dtype=torch.float32)              # (512//2,)
        PE = torch.zeros(self.max_T, self.d_model, dtype=torch.float32)       # (128, 512)


        inv_freq = torch.exp(-math.log(10000)*2*k/self.d_model)               # (256,)
        inv_freq = inv_freq.unsqueeze(0)                                      # (1, 256)
        angles = pos*inv_freq                                                 # (128, 256)

        PE[:,0::2] = torch.sin(angles)
        PE[:,1::2] = torch.cos(angles)
        self.register_buffer('PE', PE)
        
    
    def forward(self, y, key_padding_mask = None):
        """
        y:  (B, T)
        key_padding_mask: (B, T), True = PAD
        """
        
        tokens = self.embedding(y)* math.sqrt(self.d_model)
        _, T, _ = tokens.size()
        
        assert self.max_T >= T, "T exceeds max_T"
        pe = self.PE[:T,:]                                      # (T, d_model)
        tokens = tokens + pe.unsqueeze(0)                       # (B, T, d_model)
        tokens = self.embedding_dropout(tokens)
        
        x = tokens
        for block in self.blocks:
            x = block(x, key_padding_mask = key_padding_mask)
        
        out = self.final_ln(x)
        out = self.fc_out(out)
        return out
