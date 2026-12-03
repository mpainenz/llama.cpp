import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))

import gguf
import numpy as np

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(700)
tensors = {}


def tensor(name, dims, fill=None):
    shape = tuple(reversed(dims))
    tensors[name] = (
        rng.normal(0, 0.15, shape).astype(np.float32)
        if fill is None else np.full(shape, fill, dtype=np.float32)
    )


tensor("token_embd.weight", (32, 24))
tensor("output_norm.weight", (32,), 1)
tensor("output.weight", (32, 24))
for i in range(4):
    names = {
        "attn_norm": (32,),
        "attn_q_a_norm": (16,),
        "attn_kv_a_norm": (16,),
        "attn_q_a": (32, 16),
        "attn_q_b": (16, 80),
        "attn_kv_a_mqa": (32, 48),
        "attn_k_b": (8, 16, 2),
        "attn_v_b": (16, 8, 2),
        "attn_output": (16, 32),
        "ffn_norm": (32,),
    }
    if i % 2 == 0:
        names.update({
            "indexer.k_norm": (64,),
            "indexer.proj": (32, 2),
            "indexer.attn_k": (32, 64),
            "indexer.attn_q_b": (16, 128),
        })
    if i < 2:
        names.update({"ffn_gate": (32, 48), "ffn_up": (32, 48), "ffn_down": (48, 32)})
    else:
        names.update({
            "ffn_gate_inp": (32, 2),
            "ffn_gate_exps": (32, 16, 2),
            "ffn_up_exps": (32, 16, 2),
            "ffn_down_exps": (16, 32, 2),
            "ffn_gate_shexp": (32, 16),
            "ffn_up_shexp": (32, 16),
            "ffn_down_shexp": (16, 32),
        })
    for name, dims in names.items():
        tensor(f"blk.{i}.{name}.weight", dims, 1 if name.endswith("norm") else None)


def write(name, span=None, stage_index=None, omit=None, *, layout=(True, False, True, False), indexer_width=64):
    writer = gguf.GGUFWriter(root / f"{name}.gguf", "glm-dsa")
    writer.add_name("GLM DSA mixed-indexer stage fixture")
    writer.add_context_length(1048576 if layout is None else 512)
    writer.add_embedding_length(32)
    writer.add_block_count(5)
    writer.add_nextn_predict_layers(1)
    writer.add_feed_forward_length(48)
    writer.add_head_count(2)
    writer.add_head_count_kv(1)
    writer.add_key_length(48)
    writer.add_value_length(16)
    writer.add_key_length_mla(40)
    writer.add_value_length_mla(8)
    writer.add_q_lora_rank(16)
    writer.add_kv_lora_rank(16)
    writer.add_rope_dimension_count(32)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_expert_feed_forward_length(16)
    writer.add_expert_count(2)
    writer.add_expert_used_count(1)
    writer.add_expert_shared_count(1)
    writer.add_leading_dense_block_count(2)
    writer.add_indexer_head_count(2)
    writer.add_indexer_key_length(indexer_width)
    writer.add_indexer_top_k(2)
    if layout is not None:
        writer.add_indexer_types(list(layout))
    writer.add_tokenizer_model("llama")
    writer.add_token_list(["<unk>", "<s>", "</s>"] + [chr(97 + i) for i in range(21)])
    writer.add_token_scores([0.0] * 24)
    writer.add_token_types([2, 3, 3] + [1] * 21)
    if span is not None:
        first, last = span
        writer.add_bool("tensorrelay.stage", True)
        writer.add_uint32("tensorrelay.stage.index", stage_index)
        writer.add_uint32("tensorrelay.stage.count", 2)
        writer.add_uint32("tensorrelay.stage.first_layer", first)
        writer.add_uint32("tensorrelay.stage.last_layer_exclusive", last)
    for key, value in tensors.items():
        if key == omit:
            continue
        if span is not None:
            if key.startswith("blk."):
                if not first <= int(key.split(".")[1]) < last:
                    continue
            elif stage_index == 0 and key.startswith("output"):
                continue
            elif stage_index == 1 and key.startswith("token_embd"):
                continue
        writer.add_tensor(key, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


write("full")
write("first", (0, 2), 0)
write("last", (2, 4), 1)
write("shared-cut", (1, 4), 1)
write("nextn-overrun", (2, 5), 1)
write("missing-indexer", (2, 4), 1, "blk.2.indexer.attn_k.weight")

write("short-indexer-layout", (2, 4), 1, layout=(True, False, True))
write("bad-indexer-width", (2, 4), 1, indexer_width=32)

# The implicit 1M-context layout begins with three fresh indexers. This
# miniature model retains the actual source schedule for its four layers.
for name in ("k_norm", "proj", "attn_k", "attn_q_b"):
    tensors[f"blk.1.indexer.{name}.weight"] = tensors[f"blk.0.indexer.{name}.weight"].copy()
write("fallback-full", layout=None)
write("fallback-first", (0, 2), 0, layout=None)
write("fallback-last", (2, 4), 1, layout=None)
write("fallback-shared-cut", (3, 4), 1, layout=None)
