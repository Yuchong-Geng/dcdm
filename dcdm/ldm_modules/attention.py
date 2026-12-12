from inspect import isfunction
import math
import torch
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange, repeat

from .diffusionmodules.util import checkpoint


def exists(val):
    return val is not None


def uniq(arr):
    return {el: True for el in arr}.keys()


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def max_neg_value(t):
    return -torch.finfo(t.dtype).max


def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


# feedforward
class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = rearrange(
            qkv, 'b (qkv heads c) h w -> qkv b heads c (h w)', heads=self.heads, qkv=3)
        k = k.softmax(dim=-1)
        context = torch.einsum('bhdn,bhen->bhde', k, v)
        out = torch.einsum('bhde,bhdn->bhen', context, q)
        out = rearrange(out, 'b heads c (h w) -> b (heads c) h w',
                        heads=self.heads, h=h, w=w)
        return self.to_out(out)


class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b, c, h, w = q.shape
        q = rearrange(q, 'b c h w -> b (h w) c')
        k = rearrange(k, 'b c h w -> b c (h w)')
        w_ = torch.einsum('bij,bjk->bik', q, k)

        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = rearrange(v, 'b c h w -> b c (h w)')
        w_ = rearrange(w_, 'b i j -> b j i')
        h_ = torch.einsum('bij,bjk->bik', v, w_)
        h_ = rearrange(h_, 'b c (h w) -> b c h w', h=h)
        h_ = self.proj_out(h_)

        return x+h_


class CrossAttention(nn.Module):
    def __init__(self, query_dim=None, context_dim=None, heads=8, dim_head=64, dropout=0., dim=None):
        super().__init__()
        if query_dim is None:
            query_dim = dim
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None):
        h = self.heads

        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(
            t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=h)
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True):
        super().__init__()
        self.attn1 = CrossAttention(
            dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        self.attn2 = CrossAttention(dim=dim, context_dim=context_dim,
                                    # is self-attn if context is none
                                    heads=n_heads, dim_head=d_head, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None):
        return checkpoint(self._forward, (x, context), self.parameters(), self.checkpoint)

    def _forward(self, x, context=None):
        x = self.attn1(self.norm1(x)) + x
        x = self.attn2(self.norm2(x), context=context) + x
        x = self.ff(self.norm3(x)) + x
        return


class ConceptCrossAttention(nn.Module):
    def __init__(self, qkv_dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(qkv_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(qkv_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(qkv_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, qkv_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, concept_centers_flattened, concept_dist, context=None, mask=None):
        """
        Inputs:
            x: (B, T, D)                     - image tokens
            concept_centers_flattened: (B, C, D) - cluster concept maps per batch
            concept_dist: (B, C)            - cluster probabilities per image
        Output:
            out: (B, T, D)                  - attended token representation
        """
        B, T, D = x.shape
        _, C, _ = concept_centers_flattened.shape
        h = self.heads
        d = D // h  # or explicitly dim_head

        # Linear projections
        q = self.to_q(x)                         # (B, T, h * d)
        k = self.to_k(concept_centers_flattened)  # (B, C, h * d)
        v = self.to_v(concept_centers_flattened)  # (B, C, h * d)

        # Reshape for multi-head attention: (B*h, T or C, d)
        q, k, v = map(lambda t: rearrange(
            t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        # q: (B*h, T, d)
        # k: (B*h, C, d)
        # v: (B*h, C, d)

        # Compute scaled dot-product similarity
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        # sim: (B*h, T, C)

        # Inject log concept prior: log p(y|x₀)
        logp = torch.log(concept_dist + 1e-8)          # (B, C)
        logp = repeat(logp, 'b c -> (b h) 1 c', h=h)    # (B*h, 1, C)
        # broadcast add → (B*h, T, C)
        sim = sim + logp

        # Optional: apply a mask (not typical for concept attention but included here)
        if mask is not None:
            mask = rearrange(mask, 'b ... -> b (...)')                # (B, T')
            mask = repeat(mask, 'b j -> (b h) () j',
                          h=h)             # (B*h, 1, T')
            sim.masked_fill_(~mask, -torch.finfo(sim.dtype).max)

        # Compute attention weights
        attn = sim.softmax(dim=-1)                    # (B*h, T, C)

        # Attend to values
        out = einsum('b i j, b j d -> b i d', attn, v)  # (B*h, T, d)

        # Merge heads
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)  # (B, T, h * d)

        # Final output projection
        return self.to_out(out)  # (B, T, D)


class ConceptTransformerBlock(nn.Module):
    def __init__(
        self, dim, n_heads, d_head, dropout=0.,
        context_dim=None, gated_ff=True, checkpoint=True
    ):
        super().__init__()

        self.attn1 = CrossAttention(  # always self-attn
            dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout
        )

        self.attn2 = CrossAttention(  # used only if context is given
            dim=dim, context_dim=context_dim,
            heads=n_heads, dim_head=d_head, dropout=dropout
        )

        self.attn3 = ConceptCrossAttention(  # optional concept attention
            qkv_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout
        )

        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)

        self.checkpoint = checkpoint

    def forward(self, x, context=None, concept_centers_flattened=None, concept_dist=None):
        """
        x: Tensor (B, T, D)
        context: Optional tensor (B, T', D)
        concept_centers_flattened: Optional tensor (B, C, T_c, D)
        concept_dist: Optional tensor (B, C)
        """
        return checkpoint(
            self._forward,
            (x, context, concept_centers_flattened, concept_dist),
            self.parameters(),
            self.checkpoint
        )

    def _forward(self, x, context=None, concept_centers_flattened=None, concept_dist=None):
        # (1) Self-attention (always)
        x = self.attn1(self.norm1(x)) + x  # shape: (B, T, D)

        # (2) Conditional cross-attention
        if context is not None:
            x = self.attn2(self.norm2(x), context=context) + \
                x  # shape: (B, T, D)

        # (3) Concept attention if concept info is given
        if concept_centers_flattened is not None and concept_dist is not None:
            x = self.attn3(self.norm3(x), concept_centers_flattened,
                           concept_dist) + x  # shape: (B, T, D)

        # (4) Feedforward
        x = self.ff(self.norm4(x)) + x  # shape: (B, T, D)

        return x


class SpatialTransformer(nn.Module):
    """
    Transformer block for image-like data.
    Applies transformer attention with optional context and concept bias.
    """

    def __init__(self, in_channels, n_heads, d_head,
                 depth=1, dropout=0., context_dim=None, use_concept_attn=False):
        super().__init__()
        self.in_channels = in_channels
        self.use_concept_attn = use_concept_attn
        inner_dim = n_heads * d_head
        self.inner_dim = inner_dim
        self.norm = Normalize(in_channels)

        self.proj_in = nn.Conv2d(in_channels, inner_dim, 1, 1, 0)

        self.transformer_blocks = nn.ModuleList([
            ConceptTransformerBlock(
                dim=inner_dim,
                n_heads=n_heads,
                d_head=d_head,
                dropout=dropout,
                context_dim=context_dim,
                checkpoint=True,
            ) for _ in range(depth)
        ])

        self.proj_out = zero_module(nn.Conv2d(inner_dim, in_channels, 1, 1, 0))

        # Optional concept center projection
        if use_concept_attn:
            self.concept_proj = nn.Conv2d(in_channels, inner_dim, 1)

    def forward(self, x, context=None, concept_dist=None, concept_centers=None):
        """
        x: (B, C, H, W)
        context: optional (B, T_ctx, D)
        concept_dist: optional (B, num_concepts)
        concept_centers: optional (num_concepts, C, H, W)
        """
        b, c, h, w = x.shape
        x_in = x

        # 1. Normalize and project image
        x = self.norm(x)
        x = self.proj_in(x)                   # (B, D, H, W)
        x = rearrange(x, 'b d h w -> b (h w) d')  # (B, T, D)

        # 2. Project concept centers (if used)
        concept_centers_flat = None
        if self.use_concept_attn and concept_centers is not None and concept_dist is not None:
            # concept_centers: (C, in_channels, H, W)
            projected = self.concept_proj(concept_centers)   # (C, D, H, W)
            projected = rearrange(
                projected, 'c d h w -> c (h w) d')  # (C, T, D)
            projected = projected.unsqueeze(0).expand(
                b, -1, -1, -1)  # (B, C, T, D)
            concept_centers_flat = projected

        # 3. Run through transformer blocks
        for block in self.transformer_blocks:
            x = block(
                x,
                context=context,
                concept_centers_flattened=concept_centers_flat,
                concept_dist=concept_dist
            )

        # 4. Restore image layout
        x = rearrange(x, 'b (h w) d -> b d h w', h=h, w=w)
        x = self.proj_out(x)

        return x + x_in
