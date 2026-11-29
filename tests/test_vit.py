from typing import Any

import pytest
import torch

from bias.models import registry, vit


def test_neighbour_mask_allows_the_3x3_neighbourhood_and_the_class_token() -> None:
    mask = vit.neighbour_mask(8)
    assert mask[0].all()
    assert mask[:, 0].all()
    corner, centre = mask[1, 1:].view(8, 8), mask[1 + 3 * 8 + 3, 1:].view(8, 8)
    assert corner.sum() == 4
    assert corner[:2, :2].all()
    assert centre.sum() == 9
    assert centre[2:5, 2:5].all()


def test_fixed_positions_differ_for_every_patch_and_are_not_trained() -> None:
    model = registry.build("vit_fixedpos")
    pos = model.get_parameter("pos_embed")
    assert not pos.requires_grad
    assert len(torch.unique(pos[0, 1:], dim=0)) == 64


@pytest.mark.parametrize("name", ["vit_local", "vit_convstem", "vit_fixedpos+local"])
def test_variants_classify_a_batch(name: str) -> None:
    model = registry.build(name).eval()
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)


def test_one_local_block_spreads_a_change_by_one_patch() -> None:
    torch.manual_seed(0)
    model = registry.build("vit_local").eval()
    inner: Any = model.get_submodule("vit")

    def tokens(images: torch.Tensor) -> torch.Tensor:
        embedded = inner._pos_embed(inner.patch_embed(images))
        out: torch.Tensor = inner.blocks[0](embedded, attn_mask=model.mask)
        return out[:, 1:].view(8, 8, -1)

    x = torch.randn(1, 3, 32, 32)
    moved = x.clone()
    moved[:, :, 28:, 28:] += 1.0
    with torch.no_grad():
        before, after = tokens(x), tokens(moved)
    changed = (before != after).any(-1)
    assert changed[6:, 6:].all()
    assert not changed[:6].any()
    assert not changed[:, :6].any()


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown ViT variant"):
        registry.build("vit_global")


@pytest.mark.parametrize(("patch", "tokens"), [(1, 1024), (2, 256), (8, 16)])
def test_patch_size_sets_the_number_of_tokens(patch: int, tokens: int) -> None:
    model = registry.build(f"vit_patch{patch}").eval()
    assert model.get_parameter("pos_embed").shape[1] == 1 + tokens
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 100)


def test_pixel_tokens_are_blind_to_a_fixed_pixel_permutation() -> None:
    torch.manual_seed(0)
    model = registry.build("vit_patch1").eval()
    permuted = registry.build("vit_patch1").eval()
    permuted.load_state_dict(model.state_dict())
    source = torch.randperm(1024)
    with torch.no_grad():
        # Token i of the permuted image shows pixel source[i], so it takes
        # that pixel's position vector.
        pos = permuted.get_parameter("pos_embed")
        pos[0, 1:] = model.get_parameter("pos_embed")[0, 1:][source]
        x = torch.randn(2, 3, 32, 32)
        shuffled = x.flatten(2)[:, :, source].reshape(x.shape)
        torch.testing.assert_close(permuted(shuffled), model(x))


@pytest.mark.parametrize(
    "name", ["vit_patch3", "vit_patch2+convstem", "vit_patch2+patch4"]
)
def test_bad_patch_variants_are_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        registry.build(name)


def test_gpsa_starts_local_and_its_fused_path_matches_the_explicit_one() -> None:
    model = registry.build("vit_patch1+gpsa").eval()
    gpsa = model.get_submodule("blocks.0.attn")
    assert isinstance(gpsa, vit.GPSA)
    assert not isinstance(model.get_submodule("blocks.11.attn"), vit.GPSA)
    pos = gpsa.positional()
    torch.testing.assert_close(pos.sum(-1), torch.ones(3, 1025))
    # The sharpest head puts most of a pixel's positional attention on its
    # 3x3 neighbourhood.
    centre = 1 + 16 * 32 + 16
    near = [centre + 32 * dr + dc for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    assert pos[0, centre, near].sum() > 0.9
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        fused = model(x)
        for module in model.modules():
            if isinstance(module, vit.GPSA):
                module.explicit = True
        torch.testing.assert_close(model(x), fused, atol=1e-4, rtol=1e-4)
