"""ViT-Tiny for 32x32 images, in 4x4 patches, and variants of it.

Each variant changes one thing, and several can be combined:

- "fixedpos": the position embeddings are fixed 2-D sinusoids.
- "local": every patch attends only to itself and its eight neighbours
  (and the class token), in every block.
- "convstem": the linear patch embedding becomes two strided 3x3
  convolutions.
- "gpsa": the first GPSA_BLOCKS blocks use gated positional self-attention
  (ConViT, d'Ascoli et al. 2021). Each head mixes content attention with a
  learned attention over relative position, which starts local; a learned
  gate per head sets the mix, so training can keep or drop the prior.
- "patch<p>": patches are p x p pixels instead of PATCH_SIZE. With p = 1
  every pixel is a token and nothing is assumed about which pixels belong
  together. Cannot be combined with "convstem", which fixes the stride at 4.
"""

import math
import re

import timm
import torch

IMG_SIZE, PATCH_SIZE = 32, 4
VARIANTS = ("fixedpos", "local", "convstem", "gpsa")
GPSA_BLOCKS = 10  # as in ConViT: 10 of 12 blocks
# Starting locality per head: positional scores are -alpha * distance^2 in
# patches, a Gaussian of width 1 / sqrt(2 alpha): about 0.7, 1.4 and 2.8.
GPSA_ALPHA = (1.0, 0.25, 0.0625)
# Pretrained starts: ImageNet-21k weights, and DeiT-Tiny's from ImageNet-1k.
WEIGHTS = {
    "imagenet": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    "imagenet1k": "deit_tiny_patch16_224.fb_in1k",
}


def vit_tiny(
    num_classes: int, weights: str | None = None, patch_size: int = PATCH_SIZE
) -> torch.nn.Module:
    """Builds a ViT-Tiny (192 wide, 12 blocks, 3 heads).

    With weights set, timm resamples the 16-pixel patch embedding to
    patch_size and interpolates the position embeddings to the new grid.
    The head is new.

    Args:
        num_classes: Output classes.
        weights: None for random weights, or a key of WEIGHTS.
        patch_size: Side of a patch in pixels; must divide IMG_SIZE.

    Returns:
        The model.
    """
    model: torch.nn.Module = timm.create_model(
        WEIGHTS[weights] if weights else "vit_tiny_patch16_224",
        pretrained=weights is not None,
        num_classes=num_classes,
        img_size=IMG_SIZE,
        patch_size=patch_size,
    )
    return model


def sincos_2d(side: int, dim: int) -> torch.Tensor:
    """Returns fixed 2-D sinusoidal position embeddings.

    Args:
        side: Patches per side of the square grid.
        dim: Embedding width, divisible by 4.

    Returns:
        A (side * side, dim) tensor: half the width encodes the row and
        half the column.
    """
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim // 4) / (dim // 4))
    angles = torch.arange(side)[:, None] * freqs[None, :]
    one_axis = torch.cat([angles.sin(), angles.cos()], dim=1)
    rows = one_axis[:, None, :].expand(side, side, -1)
    cols = one_axis[None, :, :].expand(side, side, -1)
    return torch.cat([rows, cols], dim=2).reshape(side * side, dim)


def neighbour_mask(side: int) -> torch.Tensor:
    """Returns which tokens may attend to which under local attention.

    Args:
        side: Patches per side of the square grid.

    Returns:
        A boolean (1 + side * side) square matrix, True where attention is
        allowed. Token 0 is the class token, which sees and is seen by all.
    """
    rows, cols = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    rows, cols = rows.reshape(-1), cols.reshape(-1)
    near = ((rows[:, None] - rows[None, :]).abs() <= 1) & (
        (cols[:, None] - cols[None, :]).abs() <= 1
    )
    mask = torch.ones(1 + side * side, 1 + side * side, dtype=torch.bool)
    mask[1:, 1:] = near
    return mask


class GPSA(torch.nn.Module):
    """Gated positional self-attention in place of a timm Attention.

    Each head's attention is (1 - g) * softmax(q k / sqrt(d)) + g * P, where
    P is a softmax over keys of v . (|delta|^2, delta_row, delta_col) for the
    offset delta between query and key patches, and g = sigmoid(gate). The
    class token attends uniformly in P and receives no positional attention.
    The content part runs through the fused kernel unless explicit is set;
    explicit mode sends the mixed attention through attn_drop so hooks on it
    see the whole attention.
    """

    def __init__(self, attn: torch.nn.Module, side: int) -> None:
        """Takes over attn's projections for a side x side patch grid.

        Args:
            attn: The timm Attention being replaced.
            side: Patches per side.
        """
        super().__init__()
        self.num_heads: int = attn.num_heads  # type: ignore[assignment]
        self.scale: float = attn.scale  # type: ignore[assignment]
        self.qkv = attn.get_submodule("qkv")
        self.proj = attn.get_submodule("proj")
        self.attn_drop = torch.nn.Dropout(0.0)
        self.explicit = False
        rows, cols = torch.meshgrid(
            torch.arange(side), torch.arange(side), indexing="ij"
        )
        rows, cols = rows.reshape(-1).float(), cols.reshape(-1).float()
        d_row, d_col = rows[None, :] - rows[:, None], cols[None, :] - cols[:, None]
        self.rel: torch.Tensor
        self.register_buffer(
            "rel",
            torch.stack([d_row**2 + d_col**2, d_row, d_col], -1),
            persistent=False,
        )
        alpha = torch.tensor(GPSA_ALPHA[: self.num_heads])
        self.pos_weight = torch.nn.Parameter(
            torch.stack([-alpha, torch.zeros_like(alpha), torch.zeros_like(alpha)], 1)
        )
        self.gate = torch.nn.Parameter(torch.ones(self.num_heads))

    def positional(self) -> torch.Tensor:
        """Returns the positional attention, (heads, 1 + n, 1 + n)."""
        n = self.rel.shape[0]
        scores = torch.einsum("ijc,hc->hij", self.rel, self.pos_weight.float())
        full = torch.zeros(self.num_heads, n + 1, n + 1, device=scores.device)
        full[:, 0] = 1.0 / (n + 1)
        full[:, 1:, 1:] = scores.softmax(-1)
        return full

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """Attends as in the class docstring.

        Args:
            x: Tokens, (batch, 1 + n, width).
            attn_mask: Must be None.
            is_causal: Must be False.

        Returns:
            The attended tokens.

        Raises:
            ValueError: If a mask or causal attention is asked for.
        """
        if attn_mask is not None or is_causal:
            raise ValueError("GPSA takes no attention mask")
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        g = torch.sigmoid(self.gate).view(1, -1, 1, 1)
        pos = self.positional().to(v.dtype)
        if self.explicit:
            content = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1)
            out = self.attn_drop((1 - g) * content + g * pos) @ v
        else:
            content_out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            out = (1 - g) * content_out + g * (pos @ v)
        out_proj: torch.Tensor = self.proj(out.transpose(1, 2).reshape(b, n, c))
        return out_proj


class _LocalViT(torch.nn.Module):
    """A ViT whose patches attend only to their 3x3 neighbourhood."""

    def __init__(self, vit: torch.nn.Module, side: int) -> None:
        super().__init__()
        self.vit = vit
        self.mask: torch.Tensor
        self.register_buffer("mask", neighbour_mask(side), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.vit.forward_features(x, attn_mask=self.mask)  # type: ignore[operator]
        out: torch.Tensor = self.vit.forward_head(features)  # type: ignore[operator]
        return out


def vit_tiny_variant(variant: str, num_classes: int) -> torch.nn.Module:
    """Builds a ViT-Tiny variant from random weights.

    Args:
        variant: One of VARIANTS or "patch<p>", or several joined by "+".
        num_classes: Output classes.

    Returns:
        The model.

    Raises:
        ValueError: If the variant is unknown, p does not divide IMG_SIZE,
          or "patch<p>" is combined with "convstem".
    """
    parts = set(variant.split("+"))
    sizes = [
        int(m[1]) for part in parts if (m := re.fullmatch(r"patch([1-9]\d*)", part))
    ]
    parts -= {f"patch{p}" for p in sizes}
    if not parts <= set(VARIANTS) or len(sizes) > 1:
        raise ValueError(f"unknown ViT variant: {variant=}")
    patch = sizes[0] if sizes else PATCH_SIZE
    if IMG_SIZE % patch or (sizes and "convstem" in parts):
        raise ValueError(f"unsupported patch size: {variant=}")
    model = vit_tiny(num_classes, patch_size=patch)
    side = IMG_SIZE // patch
    pos = model.get_parameter("pos_embed")
    width = pos.shape[-1]
    if "fixedpos" in parts:
        with torch.no_grad():
            pos.zero_()
            pos[0, 1:] = sincos_2d(side, width)
        pos.requires_grad_(False)
    if "convstem" in parts:
        model.get_submodule("patch_embed").proj = torch.nn.Sequential(
            torch.nn.Conv2d(3, width // 4, 3, stride=2, padding=1, bias=False),
            torch.nn.BatchNorm2d(width // 4),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width // 4, width // 2, 3, stride=2, padding=1, bias=False),
            torch.nn.BatchNorm2d(width // 2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width // 2, width, 1),
        )
    if "gpsa" in parts:
        blocks = list(model.get_submodule("blocks").children())
        for block in blocks[:GPSA_BLOCKS]:
            block.attn = GPSA(block.get_submodule("attn"), side)
    return _LocalViT(model, side) if "local" in parts else model
