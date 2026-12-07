# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from einops import rearrange, repeat
from .attention import flash_attention

__all__ = ['Wan22Model']

def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module

def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@torch.amp.autocast('cuda', enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_sizes, freqs, rope_start=0):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        prefix_len = int(rope_start)

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, prefix_len:prefix_len + seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x[i, :prefix_len], x_i, x[i, prefix_len + seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


def _build_prefix_current_frame_attention_mask(seq_lens, grid_sizes, total_seq_len, prefix_len):
    prefix_len = int(prefix_len)
    if prefix_len < 0 or prefix_len > total_seq_len:
        raise ValueError(f"prefix_len must be in [0, {total_seq_len}], got {prefix_len}")
    mask = torch.zeros(
        (seq_lens.size(0), total_seq_len, total_seq_len),
        device=seq_lens.device,
        dtype=torch.bool,
    )
    for i, (_, h, w) in enumerate(grid_sizes.tolist()):
        valid_len = int(seq_lens[i].item())
        if valid_len > total_seq_len:
            raise ValueError(f"seq_lens[{i}]={valid_len} exceeds total_seq_len={total_seq_len}")
        if valid_len < prefix_len:
            raise ValueError(f"seq_lens[{i}]={valid_len} is shorter than prefix_len={prefix_len}")
        current_frame_tokens = int(h * w)
        if valid_len <= 0:
            mask[i, :, 0] = True
            continue

        # PyTorch SDPA bool masks use True for allowed attention positions.
        mask[i, :valid_len, :valid_len] = True
        prefix_key_end = min(valid_len, int(prefix_len) + current_frame_tokens)
        if prefix_key_end < valid_len:
            mask[i, :prefix_len, prefix_key_end:valid_len] = False

        if valid_len < total_seq_len:
            mask[i, valid_len:, 0] = True
    return mask[:, None]


def _sdpa_attention(q, k, v, attn_mask):
    out_dtype = q.dtype
    q = q.transpose(1, 2).to(v.dtype)
    k = k.transpose(1, 2).to(v.dtype)
    v = v.transpose(1, 2)
    x = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return x.transpose(1, 2).contiguous().type(out_dtype)

class InflatedConv3d(nn.Conv2d):

    def forward(self, x, T, H, W):

        x = rearrange(x, "b (f h w) c -> (b f) c h w", f=T, h=H, w=W)
        x = super().forward(x)
        x = rearrange(x, "(b f) c h w -> b (f h w) c", f=T, h=H, w=W)

        return x

class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        rope_start=0,
        object_prefix_current_frame_only=False,
        object_prefix_attention_mask=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        q = rope_apply(q, grid_sizes, freqs, rope_start=rope_start)
        k = rope_apply(k, grid_sizes, freqs, rope_start=rope_start)

        if object_prefix_current_frame_only and int(rope_start) > 0:
            attn_mask = object_prefix_attention_mask
            if attn_mask is None:
                attn_mask = _build_prefix_current_frame_attention_mask(
                    seq_lens=seq_lens,
                    grid_sizes=grid_sizes,
                    total_seq_len=s,
                    prefix_len=int(rope_start),
                )
            x = _sdpa_attention(q=q, k=k, v=v, attn_mask=attn_mask)
        else:
            x = flash_attention(
                q=q,
                k=k,
                v=v,
                k_lens=seq_lens,
                window_size=self.window_size)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        if context.size(0) != b:
            raise RuntimeError(
                "WanCrossAttention batch mismatch: "
                f"x_shape={tuple(x.shape)}, "
                f"context_shape={tuple(context.shape)}, "
                f"context_lens_shape={None if context_lens is None else tuple(context_lens.shape)}"
            )

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm,
                                            eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        rope_start=0,
        object_prefix_current_frame_only=False,
        object_prefix_attention_mask=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, L1, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # assert e.dtype == torch.float32
        # with torch.amp.autocast('cuda', dtype=torch.float32):
        e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        # assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            self.norm1(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            seq_lens,
            grid_sizes,
            freqs,
            rope_start=rope_start,
            object_prefix_current_frame_only=object_prefix_current_frame_only,
            object_prefix_attention_mask=object_prefix_attention_mask)
        # with torch.amp.autocast('cuda', dtype=torch.float32):
        x = x + y * e[2].squeeze(2)

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), context, context_lens)
            y = self.ffn(
                self.norm2(x) * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
            # with torch.amp.autocast('cuda', dtype=torch.float32):
            x = x + y * e[5].squeeze(2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, L1, C]
        """
        # assert e.dtype == torch.float32
        # with torch.amp.autocast('cuda', dtype=torch.float32):
        e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
        x = (
            self.head(
                self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)))
        return x


class ObjectTrajectoryDecoder(nn.Module):

    def __init__(self, dim, num_frames, eps=1e-6):
        super().__init__()
        self.num_frames = int(num_frames)
        self.norm = WanLayerNorm(dim, eps)
        self.temporal_embedding = nn.Parameter(torch.randn(self.num_frames, dim) / dim**0.5)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 4),
            nn.Sigmoid(),
        )

    def forward(self, entity_tokens, interaction_tokens):
        context = torch.cat([entity_tokens, interaction_tokens], dim=1).mean(dim=1)
        x = context[:, None] + self.temporal_embedding[None].type_as(context)
        return self.mlp(self.norm(x))


class Wan22Model(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 object_aware=False,
                 object_aware_version='v1_frame0_cache',
                 object_readout_layers=(7, 14, 22, 29),
                 object_shared_tokens=4,
                 object_dino_tokens=16,
                 object_dino_dim=768,
                 object_bbox_frames=33,
                 v2_object_tokens=4,
                 v2_interaction_tokens=4,
                 v2_gripper_tokens=4):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v', 'ti2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.gradient_checkpointing = False
        self._reset_object_aware_modules()

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            WanAttentionBlock(dim, ffn_dim, num_heads, window_size, qk_norm,
                              cross_attn_norm, eps) for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)
        if object_aware:
            self.enable_object_aware(
                object_aware_version=object_aware_version,
                object_readout_layers=object_readout_layers,
                object_shared_tokens=object_shared_tokens,
                object_dino_tokens=object_dino_tokens,
                object_dino_dim=object_dino_dim,
                object_bbox_frames=object_bbox_frames,
                v2_object_tokens=v2_object_tokens,
                v2_interaction_tokens=v2_interaction_tokens,
                v2_gripper_tokens=v2_gripper_tokens,
            )

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
                               dim=1)

        # initialize weights
        self.init_weights()

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    def _reset_object_aware_modules(self):
        self.object_aware = False
        self.object_aware_version = "v1_frame0_cache"
        self.object_readout_layers = ()
        self.object_shared_tokens = 0
        self.object_bbox_tokens = 0
        self.object_dino_tokens = 0
        self.object_num_tokens = 0
        self.object_dino_dim = 0
        self.object_bbox_frames = 0
        self.object_tokens_count = 0
        self.interaction_tokens_count = 0
        self.gripper_tokens_count = 0
        self.object_tokens = None
        self.object_bbox_head = None
        self.object_dino_proj = None
        self.object_traj_head = None
        self.gripper_traj_head = None

    def _init_object_module_weights(self, modules):
        for module in modules:
            if module is None:
                continue
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def _make_object_dino_proj(self, device, dtype):
        return nn.Sequential(
            WanLayerNorm(self.dim, self.eps),
            nn.Linear(self.dim, self.object_dino_dim),
        ).to(device=device, dtype=dtype)

    def _make_v1_object_bbox_head(self, device, dtype):
        return nn.Sequential(
            WanLayerNorm(self.dim, self.eps),
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, 4),
            nn.Sigmoid(),
        ).to(device=device, dtype=dtype)

    def _configure_object_tokens(
        self,
        object_aware_version,
        object_shared_tokens,
        object_dino_tokens,
        object_bbox_frames,
        v2_object_tokens,
        v2_interaction_tokens,
        v2_gripper_tokens,
    ):
        self.object_aware_version = str(object_aware_version)
        self.object_dino_tokens = int(object_dino_tokens)
        self.object_bbox_frames = int(object_bbox_frames)
        if self.object_aware_version == "v2_densebbox":
            self.object_tokens_count = int(v2_object_tokens)
            self.interaction_tokens_count = int(v2_interaction_tokens)
            self.gripper_tokens_count = int(v2_gripper_tokens)
            self.object_shared_tokens = 0
            self.object_bbox_tokens = self.object_tokens_count
            self.object_num_tokens = (
                self.object_tokens_count
                + self.interaction_tokens_count
                + self.gripper_tokens_count
                + self.object_dino_tokens
            )
            return

        self.object_shared_tokens = int(object_shared_tokens)
        self.object_bbox_tokens = 1
        self.object_tokens_count = 0
        self.interaction_tokens_count = 0
        self.gripper_tokens_count = 0
        self.object_num_tokens = self.object_shared_tokens + self.object_bbox_tokens + self.object_dino_tokens

    def _build_object_heads(self, device, dtype):
        self.object_dino_proj = self._make_object_dino_proj(device, dtype)
        if self.object_aware_version == "v2_densebbox":
            self.object_bbox_head = None
            self.object_traj_head = ObjectTrajectoryDecoder(
                dim=self.dim,
                num_frames=self.object_bbox_frames,
                eps=self.eps,
            ).to(device=device, dtype=dtype)
            self.gripper_traj_head = ObjectTrajectoryDecoder(
                dim=self.dim,
                num_frames=self.object_bbox_frames,
                eps=self.eps,
            ).to(device=device, dtype=dtype)
            return (self.object_dino_proj, self.object_traj_head, self.gripper_traj_head)

        self.object_bbox_head = self._make_v1_object_bbox_head(device, dtype)
        self.object_traj_head = None
        self.gripper_traj_head = None
        return (self.object_bbox_head, self.object_dino_proj)

    def enable_object_aware(
        self,
        object_aware_version="v1_frame0_cache",
        object_readout_layers=(7, 14, 22, 29),
        object_shared_tokens=4,
        object_dino_tokens=16,
        object_dino_dim=768,
        object_bbox_frames=33,
        v2_object_tokens=4,
        v2_interaction_tokens=4,
        v2_gripper_tokens=4,
    ):
        self.object_aware = True
        self.object_readout_layers = tuple(int(i) for i in object_readout_layers)
        self.object_dino_dim = int(object_dino_dim)
        self._configure_object_tokens(
            object_aware_version=object_aware_version,
            object_shared_tokens=object_shared_tokens,
            object_dino_tokens=object_dino_tokens,
            object_bbox_frames=object_bbox_frames,
            v2_object_tokens=v2_object_tokens,
            v2_interaction_tokens=v2_interaction_tokens,
            v2_gripper_tokens=v2_gripper_tokens,
        )
        device = self.patch_embedding.weight.device
        dtype = self.patch_embedding.weight.dtype
        self.object_tokens = nn.Parameter(
            torch.randn(self.object_num_tokens, self.dim, device=device, dtype=dtype) / self.dim**0.5
        )
        self._init_object_module_weights(self._build_object_heads(device, dtype))

    def forward(
        self,
        *args,
        **kwargs
    ):
        return self._forward(*args, **kwargs)

    def _forward(
        self,
        x,
        t,
        context,
        seq_len,
        classify_mode=False,
        concat_time_embeddings=False,
        register_tokens=None,
        cls_pred_branch=None,
        gan_ca_blocks=None,
        clip_fea=None,
        y=None,
        return_object_outputs=False,
        object_prefix_current_frame_only=False,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        use_object_outputs = bool(return_object_outputs)
        if use_object_outputs and not self.object_aware:
            raise RuntimeError("return_object_outputs=True requires Wan22Model(object_aware=True)")

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long, device=device) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        video_seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long, device=device)
        assert video_seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])
        object_token_count = self.object_num_tokens if use_object_outputs else 0
        if use_object_outputs:
            object_tokens = repeat(self.object_tokens, "n d -> b n d", b=x.shape[0]).type_as(x)
            x = torch.cat([object_tokens, x], dim=1)
        total_seq_len = seq_len + object_token_count
        seq_lens = video_seq_lens + object_token_count

        # time embeddings
        if t.dim() == 1:
            t = t[:, None].expand(t.size(0), total_seq_len)
        elif use_object_outputs:
            if t.size(1) != seq_len:
                raise ValueError(f"Expected per-token timestep length {seq_len}, got {t.size(1)}")
            t = torch.cat([t[:, :1].expand(t.size(0), object_token_count), t], dim=1)
        # with torch.amp.autocast('cuda', dtype=torch.float32):
        bt = t.size(0)
        t = t.flatten()
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim,
                                    t).unflatten(0, (bt, total_seq_len)).type_as(x))
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]).type_as(x))
        if x.shape[0] != context.shape[0]:
            raise RuntimeError(
                "Wan22Model batch mismatch before blocks: "
                f"x_shape={tuple(x.shape)}, "
                f"context_shape={tuple(context.shape)}, "
                f"seq_lens_shape={tuple(seq_lens.shape)}, "
                f"grid_sizes_shape={tuple(grid_sizes.shape)}, "
                f"t_shape={tuple(t.shape)}"
            )

        # arguments
        object_prefix_attention_mask = None
        if object_prefix_current_frame_only and object_token_count > 0:
            object_prefix_attention_mask = _build_prefix_current_frame_attention_mask(
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                total_seq_len=x.size(1),
                prefix_len=object_token_count,
            )

        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            rope_start=object_token_count,
            object_prefix_current_frame_only=bool(object_prefix_current_frame_only),
            object_prefix_attention_mask=object_prefix_attention_mask)
        
        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward
        
        # TODO: Tune the number of blocks for feature extraction
        final_x = None
        object_readouts = []
        if classify_mode:
            assert register_tokens is not None
            assert gan_ca_blocks is not None
            assert cls_pred_branch is not None

            final_x = []
            registers = repeat(register_tokens(), "n d -> b n d", b=x.shape[0])

        gan_idx = 0    
        num_blocks = len(self.blocks)
        for i, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

            if classify_mode and i in [13, 21, 29]:
                gan_token = registers[:, gan_idx: gan_idx + 1]
                final_x.append(gan_ca_blocks[gan_idx](x, gan_token))
                gan_idx += 1
            if (
                use_object_outputs
                and i in self.object_readout_layers
            ):
                object_state = x[:, :object_token_count]
                if self.object_aware_version == "v2_densebbox":
                    dino_start = self.object_tokens_count + self.interaction_tokens_count + self.gripper_tokens_count
                    dino_tokens = object_state[:, dino_start:dino_start + self.object_dino_tokens]
                    object_readouts.append({
                        "layer": i,
                        "dino_tokens": self.object_dino_proj(dino_tokens),
                    })
                else:
                    bbox_token = object_state[:, self.object_shared_tokens]
                    dino_tokens = object_state[:, self.object_shared_tokens + self.object_bbox_tokens:]
                    object_readouts.append({
                        "layer": i,
                        "bbox": self.object_bbox_head(bbox_token),
                        "dino_tokens": self.object_dino_proj(dino_tokens),
                    })

        if classify_mode:
            final_x = torch.cat(final_x, dim=1) # torch.Size([1, 3, 3072])
            if concat_time_embeddings:
                final_x = cls_pred_branch(torch.cat([final_x, 10 * e[:, None, :]], dim=1).view(final_x.shape[0], -1))
            else:
                final_x = cls_pred_branch(final_x.view(final_x.shape[0], -1))
        # head
        final_object_state = x[:, :object_token_count] if use_object_outputs else None
        video_x = x[:, object_token_count:object_token_count + seq_len] if use_object_outputs else x
        video_e = e[:, object_token_count:object_token_count + seq_len] if use_object_outputs else e
        x = self.head(video_x, video_e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)

        if use_object_outputs:
            if self.object_aware_version == "v2_densebbox":
                if len(object_readouts) != len(self.object_readout_layers):
                    raise RuntimeError(
                        f"Expected {len(self.object_readout_layers)} V2 DINO readouts, got {len(object_readouts)}"
                    )
                object_end = self.object_tokens_count
                interaction_end = object_end + self.interaction_tokens_count
                gripper_end = interaction_end + self.gripper_tokens_count
                object_group = final_object_state[:, :object_end]
                interaction_group = final_object_state[:, object_end:interaction_end]
                gripper_group = final_object_state[:, interaction_end:gripper_end]
                object_outputs = {
                    "version": "v2_densebbox",
                    "object_bbox_traj": self.object_traj_head(object_group, interaction_group),
                    "gripper_bbox_traj": self.gripper_traj_head(gripper_group, interaction_group),
                    "dino_tokens": torch.stack([item["dino_tokens"] for item in object_readouts], dim=1),
                    "layers": [item["layer"] for item in object_readouts],
                }
            else:
                if len(object_readouts) != len(self.object_readout_layers):
                    raise RuntimeError(
                        f"Expected {len(self.object_readout_layers)} object readouts, got {len(object_readouts)}"
                    )
                object_outputs = {
                    "bbox": torch.stack([item["bbox"] for item in object_readouts], dim=1),
                    "dino_tokens": torch.stack([item["dino_tokens"] for item in object_readouts], dim=1),
                    "layers": [item["layer"] for item in object_readouts],
                }
            if classify_mode:
                return torch.stack(x), final_x, object_outputs
            return torch.stack(x), object_outputs

        if classify_mode:
            return torch.stack(x), final_x
        return torch.stack(x)

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
