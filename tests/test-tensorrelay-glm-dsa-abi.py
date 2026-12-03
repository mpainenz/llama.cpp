"""Exercise ordinary GLM-DSA through the shipped stage-executor ABI."""
import argparse
import ctypes as c
import json
import struct
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci" / "tensorrelay-harness"))

from smoke_stage_executor import (
    ABI_VERSION, INPUT_FLAG_TOKEN_IDS, BatchCall, LoadParams, SamplerParams,
    SlotInput, SlotOutput, _bind, _check, _last_error,
)

INPUT_FLAG_ACTIVATIONS = 1 << 3
OUTPUT_FLAG_ACTIVATIONS = 1 << 1
OUTPUT_FLAG_TOKEN_ID = 1 << 2


class Executor:
    def __init__(self, library):
        self.library = library
        self.handle = c.c_void_p()
        _check(library, None, library.tr_stage_executor_create(c.byref(self.handle)), "create")

    def load(self, shard, stage, count, expect=None):
        library = self.library
        path = str(shard).encode()
        path_buf = c.create_string_buffer(path)
        cache = c.create_string_buffer(b"f16")
        params = LoadParams(
            abi_version=ABI_VERSION, stage_index=stage, split_count=count, slot_count=2, context_length=512,
            shard_path_ptr=c.addressof(path_buf), shard_path_len=len(path),
            cache_type_k_ptr=c.addressof(cache), cache_type_k_len=3,
            cache_type_v_ptr=c.addressof(cache), cache_type_v_len=3,
        )
        result = library.tr_stage_executor_load(self.handle, c.byref(params))
        if expect is not None:
            error = _last_error(library, self.handle)
            assert result != 0 and expect in error, (shard, result, error)
            return
        _check(library, self.handle, result, "load")
        _check(library, self.handle, library.tr_stage_executor_alloc_slots(self.handle, 2), "alloc_slots")
        caps = self.document(library.tr_stage_executor_capabilities_json)
        assert caps["split_graph_execution"] and caps["architecture"] == "glm-dsa"
        assert caps["token_input"] == (stage == 0)
        assert caps["activation_input"] == (stage != 0)
        assert caps["activation_output"] == (stage != count - 1)
        assert caps["sampled_token_output"] == (stage == count - 1)
        assert caps["cache_type_k"] == caps["cache_type_v"] == "f16"

    def document(self, function, *args):
        length = function(self.handle, *args, None, 0)
        buffer = c.create_string_buffer(length)
        written = function(self.handle, *args, buffer, length)
        return json.loads(buffer.raw[:written])

    def sampler(self, slot, epoch):
        params = SamplerParams(abi_version=ABI_VERSION, slot_id=slot, request_epoch=epoch, temperature=0.0)
        _check(self.library, self.handle, self.library.tr_stage_executor_configure_slot_sampler(self.handle, c.byref(params)), "sampler")

    def batch(self, inputs, activations=False):
        payload = bytearray()
        slots = (SlotInput * len(inputs))()
        for index, (slot, epoch, position, n_tokens, data) in enumerate(inputs):
            offset = len(payload)
            slots[index] = SlotInput(
                slot_id=slot, request_epoch=epoch, position_start=position, token_count=n_tokens,
                token_offset=0 if activations else offset, activation_offset=offset if activations else 0,
                activation_len=len(data) if activations else 0,
                flags=INPUT_FLAG_ACTIVATIONS if activations else INPUT_FLAG_TOKEN_IDS,
            )
            payload.extend(data)
        input_buffer = c.create_string_buffer(bytes(payload))
        output_buffer = c.create_string_buffer(65536)
        outputs = (SlotOutput * len(inputs))()
        call = BatchCall(
            abi_version=ABI_VERSION, input_count=len(inputs),
            inputs_ptr=c.addressof(slots), input_bytes_ptr=c.addressof(input_buffer), input_bytes_len=len(payload),
            output_bytes_ptr=c.addressof(output_buffer), output_bytes_len=len(output_buffer),
            outputs_ptr=c.addressof(outputs), outputs_len=len(outputs),
        )
        _check(self.library, self.handle, self.library.tr_stage_executor_execute_batch(self.handle, c.byref(call)), "execute_batch")
        return [(o, output_buffer.raw[o.activation_offset:o.activation_offset + o.activation_len]) for o in outputs]

    def release(self, slot, epoch):
        _check(self.library, self.handle, self.library.tr_stage_executor_release_slot(self.handle, slot, epoch), "release_slot")

    def close(self):
        self.library.tr_stage_executor_destroy(self.handle)


def token_input(slot, epoch, position, seq):
    return slot, epoch, position, len(seq), struct.pack(f"<{len(seq)}i", *seq)


def verify(library, root, prefix):
    with ExitStack() as stack:
        executors = []
        for name, stage, count in (("full", 0, 1), ("first", 0, 2), ("last", 1, 2)):
            executor = Executor(library)
            stack.callback(executor.close)
            executor.load(root / f"{prefix}{name}.gguf", stage, count)
            executors.append(executor)
        full, first, last = executors
        descriptor = library.tr_stage_executor_activation_descriptor_json
        a, b = first.document(descriptor, 0, 1), last.document(descriptor, 0, 1)
        assert a == b and a["shape"] == [0, 32] and a["encoding"] == "raw_fp16"

        def compare(inputs):
            expected = full.batch(inputs)
            hidden = first.batch(inputs)
            for source, (out, data) in zip(inputs, hidden):
                assert (out.slot_id, out.request_epoch) == source[:2]
                assert out.flags == OUTPUT_FLAG_ACTIVATIONS and out.sampled_token_id == -1
                assert len(data) == source[3] * 32 * 2 and any(data)
            forwarded = [(*source[:4], data) for source, (_, data) in zip(inputs, hidden)]
            generated = last.batch(forwarded, activations=True)
            for (expected_out, expected_text), (actual, text) in zip(expected, generated):
                assert actual.flags & OUTPUT_FLAG_TOKEN_ID and not actual.flags & OUTPUT_FLAG_ACTIVATIONS
                assert (actual.slot_id, actual.request_epoch, actual.sampled_token_id, actual.flags, text) == (
                    expected_out.slot_id, expected_out.request_epoch, expected_out.sampled_token_id, expected_out.flags, expected_text,
                )
            return [out.sampled_token_id for out, _ in generated]

        for executor in executors:
            for slot in (0, 1):
                executor.sampler(slot, 1)
        ids = compare([token_input(0, 1, 0, [1, 3, 4, 8, 11]), token_input(1, 1, 0, [1, 9, 6, 5, 12])])
        transcript = [ids]
        for pos in range(5, 8):
            ids = compare([token_input(slot, 1, pos, [token]) for slot, token in enumerate(ids)])
            transcript.append(ids)
        for executor in executors:
            executor.release(0, 1)
            executor.sampler(0, 2)
        transcript.append(compare([token_input(0, 2, 0, [1, 15, 16]), token_input(1, 1, 8, [ids[1]])]))
        return transcript


def verify_chat_tokenizer_failure(library, root):
    executor = Executor(library)
    try:
        executor.load(root / "full.gguf", 0, 1)
        # This numeric-token fixture has no SentencePiece byte fallback
        # vocabulary for the text produced by the default chat template.
        request = json.dumps({"messages": [{"role": "user", "content": "a b c d e"}]}).encode()
        tokens = (c.c_int32 * 128)()
        state = c.create_string_buffer(4096)
        for token_buffer, state_buffer in ((None, None), (tokens, state)):
            token_count, state_len = c.c_size_t(1), c.c_size_t(1)
            rc = library.tr_stage_executor_chat_begin(
                executor.handle, request, len(request),
                token_buffer, len(tokens) if token_buffer is not None else 0, c.byref(token_count),
                state_buffer, len(state) if state_buffer is not None else 0, c.byref(state_len),
            )
            assert rc == -1 and (token_count.value, state_len.value) == (0, 0)
            assert "failed to tokenize rendered prompt" in _last_error(library, executor.handle)
    finally:
        executor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    library = c.CDLL(str(args.library))
    _bind(library)
    assert library.tr_stage_executor_abi_version() == ABI_VERSION
    descriptor = library.tr_stage_executor_activation_descriptor_json
    descriptor.argtypes = [c.c_void_p, c.c_int32, c.c_int32, c.c_void_p, c.c_size_t]
    descriptor.restype = c.c_size_t

    verify_chat_tokenizer_failure(library, args.fixture)

    for prefix, layout in (("", "explicit mixed"), ("fallback-", "implicit 1M-context")):
        print(f"{layout}: ordinary ABI tokens match split/unsplit:", verify(library, args.fixture, prefix))

    for name, reason in (
        ("shared-cut", "must start at a fresh indexer"),
        ("fallback-shared-cut", "must start at a fresh indexer"),
        ("nextn-overrun", "only ordinary decoder layers"),
        ("missing-indexer", "missing required tensor"),
        ("short-indexer-layout", "one boolean for every ordinary decoder layer"),
        ("bad-indexer-width", "equal rotary and non-rotary halves"),
    ):
        executor = Executor(library)
        try:
            executor.load(args.fixture / f"{name}.gguf", 1, 2, expect=reason)
        finally:
            executor.close()


if __name__ == "__main__":
    main()
