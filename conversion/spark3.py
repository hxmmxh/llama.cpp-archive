from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Iterable

from .base import MmprojModel, ModelBase, TextModel, gguf

if TYPE_CHECKING:
    from torch import Tensor


@ModelBase.register("Spark3ForCausalLM")
class Spark3Model(TextModel):
    model_arch = gguf.MODEL_ARCH.SPARK3

    def __init__(self, dir_model, *args, **kwargs):
        raw = kwargs.pop("hparams", None) or ModelBase.load_hparams(dir_model, False)
        hparams = {**(raw.get("text_config") or {}), **raw}
        hparams.pop("text_config", None)

        self.layer_types = hparams.get("layer_types")
        n_layers = hparams["num_hidden_layers"]
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                for i in range(n_layers)
            ]
        if len(self.layer_types) != n_layers or set(self.layer_types) - {"full_attention", "sliding_attention"}:
            raise ValueError("Spark3 requires one full/sliding attention type per layer")

        source = hparams.get("kv_source_layer_ids")
        if isinstance(source, list):
            if len(source) != 1:
                raise ValueError("Spark3 CED requires exactly one source layer")
            source = source[0]
        if source is not None and (
            type(source) is not int or not 0 <= source < n_layers or self.layer_types[source] != "full_attention"
        ):
            raise ValueError("Spark3 CED source must be a valid full-attention layer")
        self.kv_source = source
        self.kv_consumers = {
            i for i, layer in enumerate(self.layer_types)
            if source is not None and i > source and layer == "full_attention"
        }
        if hparams.get("kv_consumer_layers") is not None and set(hparams["kv_consumer_layers"]) != self.kv_consumers:
            raise ValueError("Spark3 CED consumers must be all full-attention layers after the source")

        rank = hparams.get("q_lora_rank")
        if hparams.get("apply_q_lora", True) is not True or type(rank) is not int or rank <= 0:
            raise ValueError("Spark3 requires factorized Q with a positive q_lora_rank")
        if hparams.get("hidden_act", "gelu") != "gelu" or hparams.get("gate_attn_act_mode", "sigmoid") != "sigmoid":
            raise ValueError("Spark3 requires GELU and sigmoid gating")
        if hparams.get("attention_bias") or hparams.get("mlp_bias"):
            raise ValueError("Spark3 requires bias-free text projections")
        if any(hparams.get("indexer_" + name) is not None for name in (
            "n_heads", "kv_heads", "head_dim", "budget", "compress_ratio",
        )):
            raise ValueError("Spark3 QSA is unsupported")

        rope = hparams.get("rope_parameters") or hparams.get("rope_scaling")
        if rope is None:
            rope = {
                "full_attention": {"rope_theta": 5_000_000, "partial_rotary_factor": 0.25},
                "sliding_attention": {"rope_theta": 10_000, "partial_rotary_factor": 1.0},
            }
        if "full_attention" not in rope and "sliding_attention" not in rope:
            rope = {kind: rope for kind in set(self.layer_types)}
        if set(self.layer_types) - rope.keys():
            raise ValueError("Spark3 is missing RoPE parameters for an attention type")

        self.rope = {}
        for kind in ("full_attention", "sliding_attention"):
            if kind not in rope:
                continue
            params = rope[kind]
            rope_type = params.get("rope_type", params.get("type", "default"))
            if rope_type not in ("default", "mrope"):
                raise ValueError(f"Unsupported Spark3 RoPE type for {kind}")
            theta = float(params.get("rope_theta", 10_000))
            dims = int(hparams["head_dim"] * params.get("partial_rotary_factor", 1.0))
            sections = params.get("mrope_section")
            interleaved = params.get("mrope_interleaved", False)
            if not math.isfinite(theta) or theta <= 0 or not 0 < dims <= hparams["head_dim"] or dims % 2:
                raise ValueError(f"Invalid Spark3 RoPE dimensions or frequency base for {kind}")
            if type(interleaved) is not bool:
                raise ValueError(f"Invalid Spark3 mRoPE interleaving flag for {kind}")
            if sections is not None and (
                not isinstance(sections, (list, tuple)) or len(sections) != 3
                or any(type(n) is not int or n <= 0 for n in sections) or 2 * sum(sections) != dims
            ):
                raise ValueError(f"Invalid Spark3 mRoPE sections for {kind}")
            if sections is None and (interleaved or rope_type == "mrope"):
                raise ValueError(f"Missing Spark3 mRoPE sections for {kind}")
            self.rope[kind] = theta, dims, sections, interleaved
        # Use the resolved RoPE configuration below, including its separate SWA settings.
        hparams.pop("rope_scaling", None)
        hparams["rope_parameters"] = {"full_attention": {}, "sliding_attention": {}}
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)

        if not hparams.get("tie_word_embeddings", False) and "lm_head.weight" not in self.model_tensors:
            raise ValueError("Spark3 untied checkpoint requires lm_head.weight")
        if hparams.get("headwise_attn_output_gate", True):
            for i in range(n_layers):
                if f"model.layers.{i}.self_attn.g_proj.weight" not in self.model_tensors:
                    raise ValueError(f"Spark3 layer {i} is missing its attention gate")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        if item[0].startswith("draft_model.") or item[0].endswith("rotary_emb.inv_freq"):
            return None
        return super().filter_tensors(item)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        writer = self.gguf_writer
        writer.add_vocab_size(self.hparams["vocab_size"])
        writer.add_q_lora_rank(self.hparams["q_lora_rank"])
        writer.add_sliding_window(self.hparams.get("sliding_window", 512))
        writer.add_sliding_window_pattern([kind == "sliding_attention" for kind in self.layer_types])
        if self.kv_source is not None:
            writer.add_int32(gguf.Keys.Attention.KV_SOURCE_LAYER.format(arch=writer.arch), self.kv_source)

        for kind, (theta, dims, sections, interleaved) in self.rope.items():
            if kind == "sliding_attention":
                sections_key = gguf.Keys.Rope.DIMENSION_SECTIONS_SWA
                interleaved_key = gguf.Keys.Rope.INTERLEAVED_SWA
                writer.add_rope_freq_base_swa(theta)
                writer.add_rope_dimension_count_swa(dims)
            else:
                sections_key = gguf.Keys.Rope.DIMENSION_SECTIONS
                interleaved_key = gguf.Keys.Rope.INTERLEAVED
                writer.add_rope_freq_base(theta)
                writer.add_rope_dimension_count(dims)
            if sections is not None:
                writer.add_array(sections_key.format(arch=writer.arch), [*sections, 0])
                writer.add_bool(interleaved_key.format(arch=writer.arch), interleaved)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if bid in self.kv_consumers and name.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
            return
        if name == "lm_head.weight" and self.hparams.get("tie_word_embeddings", False):
            return
        if name.endswith(".self_attn.g_proj.weight") and not self.hparams.get("headwise_attn_output_gate", True):
            return
        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("Spark3ForCausalLM")
class Spark3VisionModel(MmprojModel):
    def __init__(self, dir_model, *args, **kwargs):
        raw = kwargs.pop("hparams", None) or ModelBase.load_hparams(dir_model, False)
        hparams = {**(raw.get("text_config") or {}), **raw}
        hparams.pop("text_config", None)
        vision = hparams.get("vision_config")
        if not vision:
            raise ValueError("Spark3 mmproj conversion requires vision_config")

        patch = vision["patch_size"]
        n_positions = vision["num_position_embeddings"]
        grid = math.isqrt(n_positions)
        if grid <= 0 or grid * grid != n_positions or tuple(vision.get("base_grid") or (grid, grid)) != (grid, grid):
            raise ValueError("Spark3 mmproj requires a square base position grid")
        if vision.get("spatial_merge_size", 2) != 2 or vision.get("in_channels", 3) != 3:
            raise ValueError("Spark3 mmproj requires 2x2 merge and RGB input")
        if vision.get("out_hidden_size", hparams["hidden_size"]) != hparams["hidden_size"]:
            raise ValueError("Spark3 vision projection size must match the text embedding size")
        if vision.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise ValueError("Spark3 vision requires tanh GELU")
        hparams["vision_config"] = {**vision, "image_size": patch * grid}
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)

        proc = self.preprocessor_config
        for field, expected in (
            ("patch_size", patch),
            ("temporal_patch_size", vision.get("temporal_patch_size", 2)),
            ("merge_size", 2),
        ):
            if proc.get(field, expected) != expected:
                raise ValueError(f"Spark3 processor {field} must match vision_config")
        if not proc.get("do_resize", True) or proc.get("resample", 3) != 3:
            raise ValueError("Spark3 mmproj requires bicubic image resizing")

        scale = 255 * proc.get("rescale_factor", 1 / 255) if proc.get("do_rescale", True) else 255
        mean = proc.get("image_mean", [0.5] * 3) if proc.get("do_normalize", True) else [0.0] * 3
        std = proc.get("image_std", [0.5] * 3) if proc.get("do_normalize", True) else [1.0] * 3
        if len(mean) != 3 or len(std) != 3 or not math.isfinite(scale) or scale <= 0 or any(
            not math.isfinite(m) or not math.isfinite(s) or s <= 0 for m, s in zip(mean, std)
        ):
            raise ValueError("Invalid Spark3 image normalization")
        proc["image_mean"] = [m / scale for m in mean]
        proc["image_std"] = [s / scale for s in std]

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        name = name.removeprefix("model.")
        if not name.startswith("visual."):
            return None
        return super().filter_tensors((name, gen))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        writer = self.gguf_writer
        writer.add_clip_projector_type(gguf.VisionProjectorType.SPARK3)
        writer.add_vision_use_gelu(True)
        writer.add_vision_spatial_merge_size(2)
        writer.add_vision_attention_layernorm_eps(self.hparams.get("layer_norm_eps", 1e-6))
        writer.add_float32("clip.vision.rope.freq_base", self.hparams.get("rope_theta", 10000.0))
        writer.add_float32("clip.vision.rope.freq_scale", self.hparams.get("rope_alpha", 1.0))

        proc = self.preprocessor_config
        size = proc.get("size") or {}
        min_pixels = proc.get("min_pixels", size.get("shortest_edge", 56 * 56))
        max_pixels = proc.get("max_pixels", size.get("longest_edge", 28 * 28 * 1280))
        if not 0 < min_pixels <= max_pixels <= 0x7fffffff:
            raise ValueError("Invalid Spark3 image pixel bounds")
        writer.add_vision_min_pixels(min_pixels)
        writer.add_vision_max_pixels(max_pixels)

        for kind in ("start", "end"):
            token_id = self.global_config.get(f"vision_{kind}_token_id")
            if token_id is not None:
                if not 0 <= token_id < self.global_config["vocab_size"]:
                    raise ValueError(f"Invalid Spark3 vision {kind} token ID")
                writer.add_uint32(f"clip.vision.{kind}_token_id", token_id)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name == "v.patch_embd.weight":
            return gguf.GGMLQuantizationType.F16
        if new_name == "v.position_embd.weight":
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "visual.patch_embed.proj.weight":
            patch = self.hparams["patch_size"]
            data_torch = data_torch.reshape(self.hparams["hidden_size"], 3, patch, patch)
        elif name == "visual.pos_embed.weight":
            data_torch = data_torch.reshape(self.hparams["num_position_embeddings"], self.hparams["hidden_size"])
        elif name.startswith("visual.merger.linear_fc"):
            src, suffix = name.rsplit(".", 1)
            index = {"visual.merger.linear_fc1": 0, "visual.merger.linear_fc2": 2}[src]
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_MMPROJ, index, suffix=f".{suffix}"), data_torch
            return
        yield from super().modify_tensors(data_torch, name, bid)
