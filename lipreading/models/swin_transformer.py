# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
#
#
# # -----------------------------------------------------------------------
# # Helper Classes for Swin Transformer
# # -----------------------------------------------------------------------
#
# class Mlp(nn.Module):
#     def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Linear(in_features, hidden_features)
#         self.act = act_layer()
#         self.fc2 = nn.Linear(hidden_features, out_features)
#         self.drop = nn.Dropout(drop)
#
#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x
#
#
# def window_partition(x, window_size):
#     """
#     Args:
#         x: (B, H, W, C)
#         window_size (int): window size
#     Returns:
#         windows: (num_windows*B, window_size, window_size, C)
#     """
#     B, H, W, C = x.shape
#     x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
#     windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
#     return windows
#
#
# def window_reverse(windows, window_size, H, W):
#     """
#     Args:
#         windows: (num_windows*B, window_size, window_size, C)
#         window_size (int): Window size
#         H (int): Height of image
#         W (int): Width of image
#     Returns:
#         x: (B, H, W, C)
#     """
#     B = int(windows.shape[0] / (H * W / window_size / window_size))
#     x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
#     x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
#     return x
#
#
# class WindowAttention(nn.Module):
#     def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         self.dim = dim
#         self.window_size = window_size  # Wh, Ww
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = qk_scale or head_dim ** -0.5
#
#         # Define a parameter table of relative position bias
#         self.relative_position_bias_table = nn.Parameter(
#             torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))
#
#         # get pair-wise relative position index for each token inside the window
#         coords_h = torch.arange(self.window_size[0])
#         coords_w = torch.arange(self.window_size[1])
#         coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
#         coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
#         relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
#         relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
#         relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
#         relative_coords[:, :, 1] += self.window_size[1] - 1
#         relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
#         relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
#         self.register_buffer("relative_position_index", relative_position_index)
#
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim, bias=True)
#         self.proj_drop = nn.Dropout(proj_drop)
#
#         nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
#         self.softmax = nn.Softmax(dim=-1)
#
#     def forward(self, x, mask=None):
#         B_, N, C = x.shape
#         qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]
#
#         q = q * self.scale
#         attn = (q @ k.transpose(-2, -1))
#
#         relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
#             self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
#         relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
#         attn = attn + relative_position_bias.unsqueeze(0)
#
#         if mask is not None:
#             nW = mask.shape[0]
#             attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
#             attn = attn.view(-1, self.num_heads, N, N)
#             attn = self.softmax(attn)
#         else:
#             attn = self.softmax(attn)
#
#         attn = self.attn_drop(attn)
#         x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x
#
#
# class SwinTransformerBlock(nn.Module):
#     def __init__(self, dim, num_heads, window_size=7, shift_size=0,
#                  mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
#                  act_layer=nn.GELU, norm_layer=nn.LayerNorm):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.window_size = window_size
#         self.shift_size = shift_size
#         self.mlp_ratio = mlp_ratio
#
#         self.norm1 = norm_layer(dim)
#         self.attn = WindowAttention(
#             dim, window_size=(window_size, window_size), num_heads=num_heads,
#             qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
#
#         self.drop_path = nn.Dropout(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
#
#     def forward(self, x, input_resolution):
#         H, W = input_resolution
#         B, L, C = x.shape
#         assert L == H * W, "input feature has wrong size"
#
#         shortcut = x
#         x = self.norm1(x)
#         x = x.view(B, H, W, C)
#
#         # cyclic shift
#         if self.shift_size > 0:
#             shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
#             # calculate attention mask for SW-MSA
#             img_mask = torch.zeros((1, H, W, 1), device=x.device)  # 1 H W 1
#             h_slices = (slice(0, -self.window_size),
#                         slice(-self.window_size, -self.shift_size),
#                         slice(-self.shift_size, None))
#             w_slices = (slice(0, -self.window_size),
#                         slice(-self.window_size, -self.shift_size),
#                         slice(-self.shift_size, None))
#             cnt = 0
#             for h in h_slices:
#                 for w in w_slices:
#                     img_mask[:, h, w, :] = cnt
#                     cnt += 1
#             mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
#             mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
#             attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
#             attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
#         else:
#             shifted_x = x
#             attn_mask = None
#
#         # partition windows
#         x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
#         x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, window_size*window_size, C
#
#         # W-MSA/SW-MSA
#         attn_windows = self.attn(x_windows, mask=attn_mask)  # nW*B, window_size*window_size, C
#
#         # merge windows
#         attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
#         shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C
#
#         # reverse cyclic shift
#         if self.shift_size > 0:
#             x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
#         else:
#             x = shifted_x
#         x = x.view(B, H * W, C)
#
#         # FFN
#         x = shortcut + self.drop_path(x)
#         x = x + self.drop_path(self.mlp(self.norm2(x)))
#
#         return x
#
#
# class PatchMerging(nn.Module):
#     def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
#         super().__init__()
#         self.input_resolution = input_resolution
#         self.dim = dim
#         self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
#         self.norm = norm_layer(4 * dim)
#
#     def forward(self, x):
#         H, W = self.input_resolution
#         B, L, C = x.shape
#         assert L == H * W, "input feature has wrong size"
#         assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
#
#         x = x.view(B, H, W, C)
#
#         x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
#         x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
#         x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
#         x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
#         x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
#         x = x.view(B, -1, 4 * C)
#
#         x = self.norm(x)
#         x = self.reduction(x)
#
#         return x
#
#
# class BasicLayer(nn.Module):
#     def __init__(self, dim, input_resolution, depth, num_heads, window_size,
#                  mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
#                  drop_path=0., norm_layer=nn.LayerNorm, downsample=None):
#         super().__init__()
#         self.dim = dim
#         self.input_resolution = input_resolution
#         self.depth = depth
#
#         # build blocks
#         self.blocks = nn.ModuleList([
#             SwinTransformerBlock(dim=dim, num_heads=num_heads, window_size=window_size,
#                                  shift_size=0 if (i % 2 == 0) else window_size // 2,
#                                  mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
#                                  drop=drop, attn_drop=attn_drop,
#                                  drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
#                                  norm_layer=norm_layer)
#             for i in range(depth)])
#
#         # patch merging layer
#         if downsample is not None:
#             self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
#         else:
#             self.downsample = None
#
#     def forward(self, x):
#         for blk in self.blocks:
#             x = blk(x, self.input_resolution)
#         if self.downsample is not None:
#             x = self.downsample(x)
#         return x
#
#
# # -----------------------------------------------------------------------
# # SwinLip Backbone
# # -----------------------------------------------------------------------
#
# class SwinLipBackbone(nn.Module):
#     """
#     Swin Transformer backbone adapted for Lip Reading (SwinLip).
#     Input: (B*T, C, H, W) -> where H=W=88 usually.
#     Note: The input C here is 24 (from 3D frontend).
#     """
#
#     def __init__(self, input_size=88, in_chans=24, embed_dim=64, depths=[2, 2, 6], num_heads=[2, 4, 8],
#                  window_size=[4, 4, 2], mlp_ratio=4., qkv_bias=True, qk_scale=None,
#                  drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
#                  norm_layer=nn.LayerNorm, patch_size=11):
#         super().__init__()
#
#         self.num_layers = len(depths)
#         self.embed_dim = embed_dim
#         self.patch_norm = True
#         self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
#         self.mlp_ratio = mlp_ratio
#
#         # Split image into non-overlapping patches
#         self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
#         if self.patch_norm:
#             self.norm = norm_layer(embed_dim)
#         else:
#             self.norm = None
#
#         patches_resolution = [input_size // patch_size, input_size // patch_size]
#         self.patches_resolution = patches_resolution
#
#         # Stochastic depth decay rule
#         dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
#
#         # Build layers
#         self.layers = nn.ModuleList()
#         for i_layer in range(self.num_layers):
#             # resolution decreases at PatchMerging which is at the END of a layer in standard Swin impl,
#             # but in SwinLip, we have Merging -> Block in description?
#             # Actually standard Swin implementation is Block -> Merging (downsample).
#             # We follow standard implementation logic but with SwinLip params.
#
#             layer = BasicLayer(
#                 dim=int(embed_dim * 2 ** i_layer),
#                 input_resolution=(patches_resolution[0] // (2 ** i_layer),
#                                   patches_resolution[1] // (2 ** i_layer)),
#                 depth=depths[i_layer],
#                 num_heads=num_heads[i_layer],
#                 window_size=window_size[i_layer],
#                 mlp_ratio=self.mlp_ratio,
#                 qkv_bias=qkv_bias, qk_scale=qk_scale,
#                 drop=drop_rate, attn_drop=attn_drop_rate,
#                 drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
#                 norm_layer=norm_layer,
#                 # Downsample at the end of layer, except for the last layer
#                 downsample=PatchMerging if (i_layer < self.num_layers - 1) else None
#             )
#             self.layers.append(layer)
#
#         self.final_norm = norm_layer(self.num_features)
#         self.avgpool = nn.AdaptiveAvgPool1d(1)
#
#     def forward(self, x):
#         # x: B*T, C, H, W
#         x = self.patch_embed(x)  # B*T, embed_dim, H/P, W/P
#
#         # Flatten: B*T, embed_dim, num_patches -> B*T, num_patches, embed_dim
#         x = x.flatten(2).transpose(1, 2)
#         if self.norm is not None:
#             x = self.norm(x)
#
#         for layer in self.layers:
#             x = layer(x)
#
#         x = self.final_norm(x)  # B*T, L, C
#
#         # Global Average Pooling as per SwinLip (Stage 4 replacement preparation)
#         # B*T, L, C -> B*T, C, L -> B*T, C, 1
#         x = self.avgpool(x.transpose(1, 2))
#         x = x.flatten(1)  # B*T, C
#
#         return x
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ===============================================================================
# 1. Swin Transformer 基础组件 (Standard Swin Parts)
# ===============================================================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(window_size, window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = nn.Dropout(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, input_resolution):
        H, W = input_resolution
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            img_mask = torch.zeros((1, H, W, 1), device=x.device)
            h_slices = (
            slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            w_slices = (
            slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x, self.input_resolution)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


# ===============================================================================
# 2. Stage 4: 1D Convolutional Attention Module (Conformer-based)
#    Strict implementation of SwinLip (arXiv:2505.04394)
# ===============================================================================

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class ConvModule(nn.Module):
    """
    Conformer-style Convolution Module.
    Structure: LN -> Pointwise(Expand) -> GLU -> Depthwise -> BN -> Swish -> Pointwise(Project) -> Dropout
    Operates strictly on 512 dimensions (when called in Stage 4).
    """

    def __init__(self, dim=512, kernel_size=31, expansion_factor=2, dropout=0.):
        super().__init__()
        inner_dim = dim * expansion_factor  # 512 * 2 = 1024
        self.layer_norm = nn.LayerNorm(dim)

        # 1. Expand channels: 512 -> 2048 (because GLU halves it to 1024)
        self.pointwise_conv1 = nn.Conv1d(dim, inner_dim * 2, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1)  # Output: 1024

        # 2. Depthwise Conv: 1024 -> 1024 (Groups=Input Channels)
        self.depthwise_conv = nn.Conv1d(inner_dim, inner_dim, kernel_size=kernel_size,
                                        stride=1, padding=(kernel_size - 1) // 2, groups=inner_dim, bias=False)
        self.batch_norm = nn.BatchNorm1d(inner_dim)
        self.activation = Swish()

        # 3. Project back: 1024 -> 512
        self.pointwise_conv2 = nn.Conv1d(inner_dim, dim, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Input: (B, T, 512) -> Transpose to (B, 512, T) for Conv1d
        x = self.layer_norm(x)
        x = x.transpose(1, 2)

        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)

        return x.transpose(1, 2)  # Back to (B, T, 512)


class FeedForwardModule(nn.Module):
    """
    Conformer FFN Module (Macaron style)
    Structure: LN -> Linear -> Swish -> Dropout -> Linear -> Dropout
    """

    def __init__(self, dim=512, expansion_factor=4, dropout=0.):
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * expansion_factor)
        self.activation = Swish()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim * expansion_factor, dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, 512)
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class OneDConvolutionalAttentionModule(nn.Module):
    """
    SwinLip Stage 4 Unit
    Structure: Macaron Net (FFN -> MHSA -> Conv -> FFN)
    Input/Output: (B, T, 512)
    """

    def __init__(self, dim=512, num_heads=16, kernel_size=31, dropout=0.1):
        super().__init__()

        # 1. First Half-Step FFN (0.5 * FFN)
        self.ffn1 = FeedForwardModule(dim, expansion_factor=4, dropout=dropout)

        # 2. Multi-Head Self Attention (Residual)
        self.attn_layer_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        # 3. Convolution Module (Residual)
        self.conv_module = ConvModule(dim, kernel_size=kernel_size, expansion_factor=2, dropout=dropout)

        # 4. Second Half-Step FFN (0.5 * FFN)
        self.ffn2 = FeedForwardModule(dim, expansion_factor=4, dropout=dropout)

        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x):
        # Input x: (B, T, 512)

        # 1. FFN (Residual: 0.5)
        x = x + 0.5 * self.ffn1(x)

        # 2. MHSA (Residual: 1.0)
        residual = x
        x_norm = self.attn_layer_norm(x)
        x_attn, _ = self.attn(x_norm, x_norm, x_norm)
        x = residual + x_attn

        # 3. Convolution (Residual: 1.0)
        x = x + self.conv_module(x)

        # 4. FFN (Residual: 0.5)
        x = x + 0.5 * self.ffn2(x)

        x = self.final_layer_norm(x)
        return x


# ===============================================================================
# 3. SwinLip Backbone (Main Integration Class)
# ===============================================================================

class SwinLipBackbone(nn.Module):
    """
    Swin Transformer backbone adapted for Lip Reading (SwinLip).
    Paper: arXiv:2505.04394
    """

    def __init__(self, input_size=88, in_chans=24, embed_dim=64, depths=[2, 2, 6], num_heads=[2, 4, 8],
                 window_size=[4, 4, 2], mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_size=11,
                 use_temporal_module=True, temporal_kernel_size=31):
        super().__init__()

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = True

        # Swin Stage 3 Output (Table 1: C=256)
        # embed_dim=64 * 2^(3-1) = 256
        self.swin_out_dim = int(embed_dim * 2 ** (self.num_layers - 1))

        # Stage 4 Output (Table 1: C=512)
        self.target_dim = 512

        self.use_temporal_module = use_temporal_module
        self.mlp_ratio = mlp_ratio

        # --- Part 1: Swin Spatial Backbone (Stage 1-3) ---
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if self.patch_norm:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

        patches_resolution = [input_size // patch_size, input_size // patch_size]
        self.patches_resolution = patches_resolution

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()

        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(patches_resolution[0] // (2 ** i_layer), patches_resolution[1] // (2 ** i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size[i_layer],
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None
            )
            self.layers.append(layer)

        self.final_norm = norm_layer(self.swin_out_dim)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        # --- Part 2: Stage 4 (Temporal) ---
        if self.use_temporal_module:
            # [Fix 1] 投影层: 256 -> 512 (Changes channel dim before Stage 4)
            # Implied by Table 1 in paper: Stage 3 output is 256, Stage 4 is 512
            self.proj_conv = nn.Conv1d(self.swin_out_dim, self.target_dim, kernel_size=1, bias=False)
            self.proj_bn = nn.BatchNorm1d(self.target_dim)
            self.proj_act = nn.PReLU(self.target_dim)

            # [Fix 2] 模块堆叠: N=2
            # Paper Table 1: Stage 4 has N=2
            self.temporal_layers = nn.ModuleList([
                OneDConvolutionalAttentionModule(
                    dim=self.target_dim,  # 512
                    num_heads=16,  # Head=16 (Table 1)
                    kernel_size=temporal_kernel_size,
                    dropout=drop_rate
                ) for _ in range(2)  # Stack 2 times
            ])
        else:
            self.proj_conv = None

    def forward(self, x, T=None):
        # x: (B*T, C, H, W)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)

        # Stage 1-3
        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        # Spatial Pooling: (B*T, L, 256) -> (B*T, 256)
        x = self.avgpool(x.transpose(1, 2)).flatten(1)

        # Stage 4
        if self.use_temporal_module and T is not None:
            BT, C = x.shape
            B = BT // T

            # Reshape for 1D Conv Projection: (B, 256, T)
            x = x.view(B, T, C).transpose(1, 2)

            # 1. Projection (256 -> 512)
            # This is the "1D conv to change channel number" you mentioned
            x = self.proj_act(self.proj_bn(self.proj_conv(x)))

            # 2. Temporal Modules (Stacked N=2)
            # Input needs to be (B, T, 512) for Attention (batch_first=True)
            x = x.transpose(1, 2)

            for layer in self.temporal_layers:
                x = layer(x)

            # Flatten back to (B*T, 512) for compatibility with downstream code
            x = x.contiguous().view(B * T, -1)

        return x