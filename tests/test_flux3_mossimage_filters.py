"""--flux3 and --mossimage keep the layers ComfyUI names as inputs, timing, modulation and outputs."""

from convert_to_quant.cli.main import get_parser
from convert_to_quant.constants import build_exclusion_patterns


def _skipped(name, key):
    patterns, _, _ = build_exclusion_patterns({name: True})
    return any(p in key for p in patterns)


def test_flags_are_registered():
    args = get_parser().parse_args(["-i", "model.safetensors", "--flux3", "--mossimage"])
    assert args.flux3 and args.mossimage


def test_flux3_layers():
    for key in ("emb_in.image.weight", "txt_in.weight", "ref_time_in.in_layer.weight",
                "single_stream_modulations.txt.lin.weight", "final_layer.image.linear.weight"):
        assert _skipped("flux3", key), key
    for key in ("content_mode_blocks.image.0.attn_out.weight", "single_blocks.3.mlp_in.weight"):
        assert not _skipped("flux3", key), key


def test_mossimage_layers():
    for key in ("video_embedder.weight", "text_embedder.proj.weight", "time_embedding.0.weight",
                "shared_block_modulation.weight", "video_head_modulation.weight", "final_linear_video.weight"):
        assert _skipped("mossimage", key), key
    for key in ("layers.0.proj.qkv.weight", "layers.0.proj.ffn_down.weight", "text_embedder.blocks.0.proj.weight"):
        assert not _skipped("mossimage", key), key
