import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, List


# --- 1. CORE UTILS (Bez zmian) ---

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.cos_cached = None;
        self.sin_cached = None

    def forward(self, q, k, offset=0):
        if self.cos_cached is None or self.cos_cached.shape[2] < q.shape[2] + offset:
            t = torch.arange(q.shape[2] + offset, device=q.device)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cos_cached = emb.cos()[None, None, :, :];
            self.sin_cached = emb.sin()[None, None, :, :]
        c = self.cos_cached[:, :, offset:offset + q.shape[2], :]
        s = self.sin_cached[:, :, offset:offset + q.shape[2], :]
        return self._rot(q, c, s), self._rot(k, c, s)

    def _rot(self, x, c, s):
        return (x * c) + (torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1) * s)


# --- 2. MORPHING LINEAR (Upgrade z V39) ---

class StepAwareLinear(nn.Module):
    """
    Kluczowa zmiana względem V35.
    Wagi zmieniają się w zależności od 'step'.
    """

    def __init__(self, in_features, out_features, max_steps=12, rank=32):
        super().__init__()
        # Baza (duża macierz)
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        # Adaptery (małe macierze zależne od czasu)
        self.lora_A = nn.Parameter(torch.randn(max_steps, in_features, rank) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(max_steps, rank, out_features))

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x, step):
        # x: [B, N, In]
        # Base: x @ W.T
        base_out = F.linear(x, self.weight)

        # Morphing: (x @ A[t]) @ B[t]
        # A[step]: [In, R], B[step]: [R, Out]
        delta = torch.matmul(torch.matmul(x, self.lora_A[step]), self.lora_B[step])

        return base_out + delta


# --- 3. STABILIZED DELTA MEMORY (Twoja wersja z V35) ---

class DeltaMemory(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.k_norm = nn.LayerNorm(head_dim, elementwise_affine=False)

    def update_state(self, M, k, v, beta):
        # FP32 Precision Core
        k = self.k_norm(k).float()
        v = v.float()
        beta = beta.float()

        if M is None:
            B, H, N, D = k.shape
            M = torch.zeros(B, H, D, D, device=k.device, dtype=torch.float32)

        V_new = torch.einsum('bhn, bhnd, bhne -> bhde', beta.squeeze(-1), v, k)
        K_cov = torch.einsum('bhn, bhnd, bhne -> bhde', beta.squeeze(-1), k, k)

        erasure = torch.matmul(M, K_cov)
        return M - erasure + V_new

    def retrieve(self, q, M):
        if M is None: return torch.zeros_like(q)
        # Cast M down to input dtype (BF16) for speed
        return torch.einsum('bhde, bhne -> bhnd', M.to(q.dtype), q)


# --- 4. UNIVERSAL MORPHING LAYER (Upgrade z V35) ---

class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        h = int(2 * dim * 4 / 3)
        self.w1 = nn.Linear(dim, h, bias=False);
        self.w2 = nn.Linear(dim, h, bias=False);
        self.w3 = nn.Linear(h, dim, bias=False)

    def forward(self, x): return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SharedMoE(nn.Module):
    def __init__(self, dim, num_experts=8, top_k=2):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(dim) for _ in range(num_experts)])
        self.shared = SwiGLU(dim)
        self.shared_gate = nn.Parameter(torch.ones(1) * 0.1)
        self.top_k = top_k

    def forward(self, x):
        l = self.gate(x)
        w, idx = torch.topk(F.softmax(l, -1), self.top_k, -1)
        w = w / (w.sum(-1, True) + 1e-6)
        out = torch.zeros_like(x)
        fx = x.view(-1, x.shape[-1])
        for k in range(self.top_k):
            # Simplified loop
            for i, e in enumerate(self.experts):
                m = (idx[:, :, k].view(-1) == i)
                if m.any(): out.view(-1, x.shape[-1])[m] += e(fx[m]) * w[:, :, k].view(-1, 1)[m]
        return (self.shared(x) * self.shared_gate) + out


class RhodiumV40Layer(nn.Module):
    def __init__(self, dim, num_heads, rope, max_depth=12):
        super().__init__()
        self.num_heads = num_heads
        self.rope = rope
        self.norm1 = RMSNorm(dim);
        self.norm2 = RMSNorm(dim)

        # UPGRADE: Używamy StepAwareLinear zamiast nn.Linear
        self.qkv = StepAwareLinear(dim, dim * 3, max_steps=max_depth)
        self.o = StepAwareLinear(dim, dim, max_steps=max_depth)

        # UPGRADE: Beta (bramka pamięci) też zależy od kroku myślenia!
        self.beta_head = StepAwareLinear(dim, num_heads, max_steps=max_depth)

        self.memory = DeltaMemory(dim // num_heads)
        self.moe = SharedMoE(dim)
        self.step_embed = nn.Embedding(32, dim)
        self.merge_gate = nn.Parameter(torch.tensor([0.5]))

    def forward(self, x, step, memory_state=None, kv_cache=None, pos_offset=0):
        x_mod = x + self.step_embed(torch.tensor(step, device=x.device))
        res = x
        x_norm = self.norm1(x_mod)
        B, N, D = x.shape

        # Morphing Projection
        qkv = self.qkv(x_norm, step).view(B, N, 3, self.num_heads, D // self.num_heads)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2);
        k = k.transpose(1, 2);
        v = v.transpose(1, 2)

        q_rope, k_rope = self.rope(q, k, offset=pos_offset)

        # Local Attn
        if kv_cache:
            pk, pv = kv_cache
            k_l = torch.cat([pk, k_rope], 2);
            v_l = torch.cat([pv, v], 2)
            new_cache = (k_l, v_l)
        else:
            k_l, v_l = k_rope, v;
            new_cache = None

        loc_out = F.scaled_dot_product_attention(q_rope, k_l, v_l, is_causal=True)

        # Global Memory
        glob_out = self.memory.retrieve(q, memory_state)

        g = torch.sigmoid(self.merge_gate)
        # Morphing Output
        attn_out = self.o(((g * loc_out) + ((1 - g) * glob_out)).transpose(1, 2).reshape(B, N, D), step)

        x = res + attn_out
        x = x + self.moe(self.norm2(x))

        # Morphing Beta
        beta = torch.sigmoid(self.beta_head(x_norm, step)).transpose(1, 2).unsqueeze(-1)

        return x, new_cache, (k, v, beta)


# --- 5. MAIN MODEL V40 ---

class RhodiumV40(nn.Module):
    def __init__(self, vocab_size, dim=1024, num_heads=16, max_depth=12, min_depth=2):
        super().__init__()
        self.dim = dim
        self.max_depth = max_depth
        self.min_depth = min_depth

        self.embed = nn.Embedding(vocab_size, dim)
        self.rope = RotaryEmbedding(dim // num_heads)

        # V40 Layer
        self.universal = RhodiumV40Layer(dim, num_heads, self.rope, max_depth)

        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.value_head = nn.Linear(dim, 1)  # The Critic

        self.think_start = vocab_size - 2
        self.think_end = vocab_size - 1

    def forward(self, input_ids):
        # Training forward: Always max depth for power
        x = self.embed(input_ids)
        for step in range(self.max_depth):
            x, _, _ = self.universal(x, step)
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        memory_state = None  # The Immortal Matrix
        kv_caches = [None] * self.max_depth

        is_thinking = False
        thought_buffer = []
        pos_offset = 0

        for _ in range(max_new_tokens):
            x = self.embed(idx[:, -1:])
            depth = self.max_depth if is_thinking else self.min_depth

            step_updates = []
            final_x = None

            for step in range(depth):
                x, new_c, up_t = self.universal(
                    x, step, memory_state, kv_caches[step], pos_offset
                )
                kv_caches[step] = new_c
                # Zbieramy dane tylko z najgłębszego poziomu rozumowania
                if step == depth - 1:
                    step_updates.append(up_t)
                    final_x = x

            logits = self.lm_head(self.norm_f(final_x))
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            tok_id = next_token.item()

            # --- V40 TRANSACTIONAL LOGIC ---

            if tok_id == self.think_start:
                print("\n[Start Thinking...]")
                is_thinking = True
                thought_buffer = []

            elif tok_id == self.think_end:
                is_thinking = False

                # 1. EVALUATE THOUGHT (The Critic)
                # Value > 0: Dobra myśl. Value < 0: Bzdura.
                value = torch.tanh(self.value_head(self.norm_f(final_x))).item()

                if value > 0.05:  # Threshold of acceptance
                    print(f"\n[Commit Thought. Value: {value:.2f}]")
                    # 2. COMMIT TO IMMORTAL MEMORY
                    if len(thought_buffer) > 0:
                        ks = torch.cat([t[0] for t in thought_buffer], dim=2)
                        vs = torch.cat([t[1] for t in thought_buffer], dim=2)
                        bs = torch.cat([t[2] for t in thought_buffer], dim=2)
                        memory_state = self.universal.memory.update_state(memory_state, ks, vs, bs)
                else:
                    print(f"\n[Rollback Thought. Value: {value:.2f} (Rejected)]")
                    # Memory state is UNTOUCHED. We discard the buffer.

                # 3. FLUSH RAM
                # Niezależnie od wyniku, czyścimy cache tokenów myśli.
                kv_caches = [None] * self.max_depth
                thought_buffer = []
                continue

            else:
                if is_thinking:
                    thought_buffer.extend(step_updates)
                else:
                    print(f"{tok_id} ", end="")
                    pos_offset += 1

            idx = torch.cat([idx, next_token], dim=1)

        return idx


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rhodium V40 (Morphing Immortal) on {dev}")

    # Init z max_depth=12 (12 wirtualnych warstw)
    model = RhodiumV40(vocab_size=1000, dim=512, max_depth=12).to(dev)
    model.think_start = 998;
    model.think_end = 999

    # Policz parametry: Morphing dodaje tylko mały ułamek
    params = sum(p.numel() for p in model.parameters())
    print(f"Total Params: {params / 1e6:.2f}M")

    x = torch.randint(0, 900, (1, 5)).to(dev)
    try:
        model.generate(x, 20)
    except:
        pass