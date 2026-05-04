import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    import warnings
    HAS_TRITON = False
    warnings.warn("Triton is not installed. RGLRU will fall back to the pure PyTorch implementation.")

class GatedMLP(nn.Module):
    """SwiGLU MLP"""
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(dim, hidden_dim * 2)
        self.out_proj = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        x = self.proj(x)
        gate, val = x.chunk(2, dim=-1)
        return self.out_proj(F.silu(gate) * val)
    
class CausalConv1d(nn.Module):
    """Causal Depthwise 1D畳み込み"""
    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=dim, 
            out_channels=dim, 
            kernel_size=kernel_size, 
            groups=dim,           # Depthwise
            padding=kernel_size - 1 # Causal padding用
        )

    def forward(self, x):
        # x: (B, L, D) -> (B, D, L)
        x = x.transpose(1, 2)
        x = self.conv(x)
        # paddingを削る
        x = x[..., :-(self.kernel_size - 1)]
        return x.transpose(1, 2)
    
    
if HAS_TRITON:
    @triton.jit
    def rglru_forward_kernel(
        x_ptr, r_in_ptr, i_in_ptr, lambda_ptr, h_out_ptr,
        stride_b, stride_l, stride_d,
        B, L, D,
        BLOCK_D: tl.constexpr
    ):
        batch_idx = tl.program_id(0)
        d_block_idx = tl.program_id(1)
        d_offsets = d_block_idx * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d_offsets < D

        x_base = x_ptr + batch_idx * stride_b
        r_in_base = r_in_ptr + batch_idx * stride_b
        i_in_base = i_in_ptr + batch_idx * stride_b
        h_out_base = h_out_ptr + batch_idx * stride_b

        lambda_val = tl.load(lambda_ptr + d_offsets, mask=mask, other=0.0).to(tl.float32)
        lambda_exp = tl.exp(lambda_val)
        h = tl.zeros([BLOCK_D], dtype=tl.float32)

        for t in range(L):
            offset_t = t * stride_l + d_offsets * stride_d

            x_t = tl.load(x_base + offset_t, mask=mask, other=0.0).to(tl.float32)
            r_in_t = tl.load(r_in_base + offset_t, mask=mask, other=0.0).to(tl.float32)
            i_in_t = tl.load(i_in_base + offset_t, mask=mask, other=0.0).to(tl.float32)

            r_t = 1.0 / (1.0 + tl.exp(-r_in_t))
            i_t = 1.0 / (1.0 + tl.exp(-i_in_t))
            a_t = tl.exp(-lambda_exp * r_t)
            s_t = tl.sqrt(1.0 - a_t * a_t + 1e-6)
            
            x_mod_t = x_t * i_t * s_t
            h = a_t * h + x_mod_t
            tl.store(h_out_base + offset_t, h.to(h_out_ptr.dtype.element_ty), mask=mask)
            
    class RGLRUFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, r_in, i_in, Lambda):
            B, L, D = x.shape
            h_out = torch.empty_like(x)
            BLOCK_D = triton.next_power_of_2(D) if D <= 128 else 128
            grid = (B, triton.cdiv(D, BLOCK_D))

            rglru_forward_kernel[grid](
                x, r_in, i_in, Lambda, h_out,
                x.stride(0), x.stride(1), x.stride(2),
                B, L, D, BLOCK_D=BLOCK_D
            )
            ctx.save_for_backward(x, r_in, i_in, Lambda, h_out)
            ctx.BLOCK_D = BLOCK_D
            return h_out
else:
    RGLRUFunction = None

class RGLRU(nn.Module):
    """Real-Gated Linear Recurrent Unit (Griffin/Hawk)"""
    def __init__(self, dim, force_pytorch=False):
        super().__init__()
        self.dim = dim
        self.W_r = nn.Linear(dim, dim)
        self.W_i = nn.Linear(dim, dim)
        self.Lambda = nn.Parameter(torch.zeros(dim))
        
        # Allows explicitly turn off Triton for debugging
        self.force_pytorch = force_pytorch 

    def forward(self, x):
        x = x.contiguous()
        
        # Project Linear gates
        r_in = self.W_r(x).contiguous()
        i_in = self.W_i(x).contiguous()
        
        # Route to appropriate backend
        if HAS_TRITON and x.is_cuda and not self.force_pytorch:
            return RGLRUFunction.apply(x, r_in, i_in, self.Lambda)
        else:
            return self._forward_pytorch(x, r_in, i_in)

    def _forward_pytorch(self, x, r_in, i_in):
        """Pure PyTorch Fallback path"""
        B, L, D = x.shape
        
        r_t = torch.sigmoid(r_in)
        i_t = torch.sigmoid(i_in)
        
        a_t = torch.exp(-torch.exp(self.Lambda) * r_t)
        var_scale = torch.sqrt(1.0 - a_t**2 + 1e-6)
        x_mod = var_scale * i_t * x
        
        h = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        out = []
        
        # Unbind eliminates creating slice tensors L times in the python loop
        a_t_seq = a_t.unbind(dim=1)
        x_mod_seq = x_mod.unbind(dim=1)
        
        for a_t_step, x_mod_step in zip(a_t_seq, x_mod_seq):
            h = a_t_step * h + x_mod_step
            out.append(h)
            
        return torch.stack(out, dim=1)

class TemporalMixer(nn.Module):
    """Conv1D + RG-LRU + Gated Output - Hawk(RNN) Block"""
    def __init__(self, dim):
        super().__init__()
        self.proj_in = nn.Linear(dim, dim * 2)
        self.conv = CausalConv1d(dim, kernel_size=4)
        self.rg_lru = RGLRU(dim)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, x):
        # 1. Gated Input
        x_proj = self.proj_in(x)
        x_rnn_in, z_gate = x_proj.chunk(2, dim=-1)
        
        # 2. Feature Extraction (Conv) -> Global Dependencies (RNN)
        x_conv = self.conv(x_rnn_in)
        x_rnn = self.rg_lru(x_conv)
        
        # 3. Gated Output
        out = self.proj_out(x_rnn) * F.silu(z_gate)
        return out
    
class LocalMultiheadAttention(nn.Module):
    """Local Attention block"""
    def __init__(self, dim, num_heads, window_size=256):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        
        self.sink_token = nn.Parameter(torch.randn(1, 1, dim))
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        sink = self.sink_token.expand(x.shape[0], 1, x.shape[2])
        # Sink Token を先頭に追加 (BOS)
        x_with_sink = torch.cat([sink, x], dim=1)
        
        B, L, D = x_with_sink.shape
        qkv = self.qkv(x_with_sink).view(B, L, 3, self.num_heads, D // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # それぞれ (B, H, L, head_dim)
        
        # Local + Causal Attention Mask
        # i(クエリ) >= j(キー) かつ、i - j < window_size である位置のみ True
        idx = torch.arange(L, device=x.device)
        mask = (idx.unsqueeze(1) >= idx.unsqueeze(0)) & (idx.unsqueeze(1) - idx.unsqueeze(0) < self.window_size)
        # 絶対位置が 0 == Sink Token の位置はマスクしない
        mask[0] = True
        # mask shape: (L, L)
        
        # PyTorchのScaled Dot-Product Attentionで効率的に計算
        # （マスクがTrueの場所だけ注意を向ける）
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(0).unsqueeze(0))
        
        # (B, H, L, head_dim) -> (B, L, D)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        
        # 追加した Sink Token を削除
        out = out[:, 1:, :]
        
        return self.proj(out)
    

class GriffinTSHCModel(nn.Module):
    """Griffin + Temporal-Semantic Hybrid Compressor"""
    def __init__(self, input_dim=384, hidden_dim=256, num_heads=4, num_layers=3, window_size=256):
        super().__init__()
        self.embed = nn.Linear(input_dim, hidden_dim)
        
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            # Griffin: RNN層とAttention層を混ぜる（例: 3層ごとにAttention）
            if (i + 1) % 3 == 0:
                mixer = LocalMultiheadAttention(hidden_dim, num_heads, window_size)
            else:
                mixer = TemporalMixer(hidden_dim)
            
            self.blocks.append(nn.ModuleDict({
                'norm1': nn.RMSNorm(hidden_dim),
                'mixer': mixer,
                'norm2': nn.RMSNorm(hidden_dim),
                'mlp': GatedMLP(hidden_dim, hidden_dim * 3) # 中間層は3倍の次元（Griffin論文より）
            }))

        # Dynamic Pruning & Pooling (元のTSHCのアイデア)
        self.saliency_gate = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.projector = nn.Linear(hidden_dim, input_dim)
        nn.init.xavier_uniform_(self.projector.weight)

    def forward(self, x):
        # x shape: (B, L, input_dim)
        h = self.embed(x)
        
        # Griffin Blocks 処理
        for block in self.blocks:
            # Mixerパス (RNN or Attention)
            h = h + block['mixer'](block['norm1'](h))
            # MLPパス
            h = h + block['mlp'](block['norm2'](h))

        # Saliency Scoring & Pooling
        saliency_scores = self.saliency_gate(h) # (B, L, 1)
        pruned_out = h * saliency_scores # Soft-Masking
        
        # Weighted Pooling (チャンク化)
        pooled_vector = torch.sum(pruned_out, dim=1) / (torch.sum(saliency_scores, dim=1) + 1e-9)
        
        output = self.projector(pooled_vector)
        output = F.normalize(output, p=2, dim=-1)
        
        return output, saliency_scores

class TSHCModel(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=256, num_heads=4):
        super(TSHCModel, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.saliency_gate = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.projector = nn.Linear(hidden_dim, input_dim)
        nn.init.xavier_uniform_(self.projector.weight)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        attn_out, _ = self.attention(gru_out, gru_out, gru_out)
        saliency_scores = self.saliency_gate(attn_out)
        pruned_out = attn_out * saliency_scores
        pooled_vector = torch.sum(pruned_out, dim=1) / (torch.sum(saliency_scores, dim=1) + 1e-9)
        output = self.projector(pooled_vector)
        return torch.nn.functional.normalize(output, p=2, dim=-1), saliency_scores

class NoveltyClassifier(nn.Module):
    def __init__(self, input_dim=384):
        super(NoveltyClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 1) 
        )
        nn.init.kaiming_normal_(self.net[0].weight, mode='fan_out')
        nn.init.kaiming_normal_(self.net[2].weight)
        nn.init.xavier_uniform_(self.net[-1].weight)
    
    def forward(self, diff_vector, similarity):
        x = torch.cat([diff_vector, similarity], dim=-1)
        return self.net(x)
