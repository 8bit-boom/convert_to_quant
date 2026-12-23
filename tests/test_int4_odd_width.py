"""INT4 ConvRot keeps a layer whose width is not a multiple of 64 instead of aborting the run."""
import torch
from safetensors.torch import load_file, save_file

from convert_to_quant.cli.main import get_parser, run_conversion


def _run(tmp_path, *extra):
    src, out = tmp_path / "m.safetensors", tmp_path / "o.safetensors"
    torch.manual_seed(0)
    save_file({"blocks.0.attn.wq.weight": torch.randn(64, 512), "blocks.0.odd.weight": torch.randn(64, 300)}, str(src))
    run_conversion(get_parser().parse_args(
        ["-i", str(src), "-o", str(out), "--int4", "--comfy_quant", "--simple", "--device", "cpu", *extra]))
    return load_file(str(src)), load_file(str(out))


def _check(before, after):
    assert after["blocks.0.odd.weight"].shape == (64, 300)
    assert torch.equal(after["blocks.0.odd.weight"].float(), before["blocks.0.odd.weight"].to(after["blocks.0.odd.weight"].dtype).float())
    assert "blocks.0.odd.comfy_quant" not in after


def test_plain_int4_skips_odd_width(tmp_path):
    before, after = _run(tmp_path)
    _check(before, after)
    assert after["blocks.0.attn.wq.weight"].shape == (64, 256)


def test_mixed_int4_skips_odd_width(tmp_path):
    before, after = _run(tmp_path, "--custom-layers", "attn", "--custom-type", "int8",
                         "--custom-scaling-mode", "row", "--custom-simple")
    _check(before, after)
