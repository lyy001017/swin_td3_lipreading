import torch
import torch.nn as nn
import math


class APAM(nn.Module):
    """
    Adaptive Pooling Attention Module (APAM)
    As described in the paper:
    1. MaxPool + AvgPool along feature dimension (or temporal? Paper implies focusing on key frames).
       "Simulate human observing lip shape change... focus on key frames".
       Based on the context of 'Adaptive Pooling Attention Transformer', it likely
       weights the time steps (frames) to suppress noise.

    Structure:
    Input: (B, T, C)
    Output: (B, T, C) scaled by attention weights
    """

    def __init__(self, channel, reduction=16):  # reduction unused if conv1d k=1
        super(APAM, self).__init__()
        # Since we want to weight Frames (Time), we usually pool Features.
        # But paper says "MaxPool and AvgPool on input feature X".
        # If we assume Eq 3: Aj = Sigma(Conv([Fmax; Favg])).
        # To get a weight per time step (T), we should reduce C.

        # Conv layer to mix the pooled features and generate attention map
        # Input channels to conv: 2 (Max + Avg)
        # Output channels: 1 (Attention map)
        self.conv = nn.Conv1d(2, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, T, C)

        # We want to generate weights of shape (B, T, 1) to scale each frame.
        # Pool across C dimension: (B, T, C) -> (B, T, 1)
        # However, standard max_pool1d operates on the last dim if kernel size matches.
        # Or we can just use torch.max and torch.mean

        # F_max: (B, T, 1)
        f_max, _ = torch.max(x, dim=2, keepdim=True)
        # F_avg: (B, T, 1)
        f_avg = torch.mean(x, dim=2, keepdim=True)

        # Concat: (B, T, 2)
        cat_feat = torch.cat([f_max, f_avg], dim=2)

        # Permute for Conv1d: (B, 2, T)
        cat_feat = cat_feat.permute(0, 2, 1)

        # Conv: (B, 1, T)
        attn = self.conv(cat_feat)

        # Sigmoid: (B, 1, T)
        attn = self.sigmoid(attn)

        # Permute back: (B, T, 1)
        attn = attn.permute(0, 2, 1)

        # Scale input
        return x * attn


class APATLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(APATLayer, self).__init__()
        # APAM Module inserted before MHSA
        self.apam = APAM(d_model)

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = nn.ReLU() if activation == "relu" else nn.GELU()

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # src: (B, T, C)

        # 1. Adaptive Pooling Attention Module
        src_enhanced = self.apam(src)

        # 2. MHSA with Residual Connection (on enhanced src? or original? Usually enhanced input to attn)
        # Standard Transformer Add & Norm: x + Dropout(Sublayer(LayerNorm(x))) or LayerNorm(x + ...)
        # Paper Eq 7: X'' = LayerNorm(X' + MultiHead(Q,K,V)) where X' is APAM output.
        # Wait, usually ResNet connects around the block. If APAM filters info, maybe we shouldn't add raw X back immediately?
        # But standard Transformer block is:
        # src2 = self.self_attn(src_enhanced, src_enhanced, src_enhanced)[0]
        # src = src + self.dropout1(src2) # Here src is the input to the layer.
        # Let's follow standard Pre-Norm or Post-Norm. Here using Post-Norm style as per paper description implies.

        src2 = self.self_attn(src_enhanced, src_enhanced, src_enhanced, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # 3. FFN
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src


class APAT(nn.Module):
    """
    APAT Temporal Backend.
    Replaces TCN/DenseTCN.
    Input: (B, C, T) -> PyTorch convention in this repo for TCN is (B, C, T)
    But Transformer expects (B, T, C). We need to handle permutes.
    """

    def __init__(self, input_size, num_classes, apat_options):
        super(APAT, self).__init__()

        self.hidden_dim = apat_options.get('hidden_dim', 512)
        self.num_layers = apat_options.get('num_layers', 4)
        self.nhead = apat_options.get('nhead', 8)
        self.dropout = apat_options.get('dropout', 0.1)

        # Projection from input feature size to Transformer dim
        self.input_proj = nn.Linear(input_size, self.hidden_dim)

        # Positional Encoding (Standard learnable or sinusoidal)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 1000, self.hidden_dim))  # Max len 1000
        nn.init.trunc_normal_(self.pos_encoder, std=0.02)

        # Stack of APAT Layers
        self.layers = nn.ModuleList([
            APATLayer(d_model=self.hidden_dim, nhead=self.nhead,
                      dim_feedforward=self.hidden_dim * 4, dropout=self.dropout)
            for _ in range(self.num_layers)
        ])

        # Final classification head
        self.classifier = nn.Linear(self.hidden_dim, num_classes)

    def forward(self, x, lengths, B):
        # x input from backbone: (B, C, T) (based on TCN convention in model.py)

        # 1. Permute to (B, T, C)
        # x = x.transpose(1, 2)

        # 2. Project if dims don't match
        x = self.input_proj(x)

        # 3. Add Positional Encoding
        seq_len = x.size(1)
        x = x + self.pos_encoder[:, :seq_len, :]

        # 4. Transformer Layers
        for layer in self.layers:
            x = layer(x)

        # 5. Average Pooling (Consensus)
        # The TCN model averages over time based on lengths.
        # x is (B, T, C). We need to average valid frames.
        # This repo's _average_batch function handles (B, C, T).

        # Let's implement simple mean pooling here or transpose back to use repo's utils
        # To match the interface of TCN.forward which returns logits:

        # TCN forward in this repo:
        # x = self.tcn_trunk(x.transpose(1, 2)) -> returns (B, C, T)
        # x = self.consensus_func( x, lengths, B ) -> returns (B, C)
        # return self.tcn_output(x)

        # So we should output (B, num_classes)

        # Mean pooling over valid lengths
        output_list = []
        # for i in range(B):
        #     # length of this sample
        #
        #     l = lengths[i] if isinstance(lengths, list) else lengths[i].item()
        #     # Average over [0:l]
        #     mean_feat = x[i, :l, :].mean(dim=0)
        #     output_list.append(mean_feat)
        #
        # out = torch.stack(output_list)  # (B, C)
        #
        # return self.classifier(out)

        for i in range(B):
            # [修正开始] --------------------------------------------
            # 兼容 tuple, list 和 Tensor 类型的 lengths
            if isinstance(lengths, (list, tuple)):
                l = lengths[i]
            else:
                l = lengths[i].item()
            # [修正结束] --------------------------------------------

            # slicing: take only valid frames for this sample
            valid_x = x[i, :l, :]

            if valid_x.size(0) == 0:
                # Fallback for empty (should not happen in valid data)
                pooled = x[i].mean(dim=0)
            else:
                pooled = valid_x.mean(dim=0)

            output_list.append(pooled)

        out = torch.stack(output_list, dim=0)  # (B, C)

        # 6. MLP Head
        return self.classifier(out)