# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from tests.model_executor.models.qwen3_tts.test_time_major_decoder import _make_decoder
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import StreamingCodecDecoder

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]

# 48 requests x 25 frames x 1920 samples per frame is past 65535 grid blocks of 32 rows.
SLOTS = 48
FRAMES = 25


def _streaming_decoder() -> StreamingCodecDecoder:
    decoder = _make_decoder().to(device="cuda", dtype=torch.bfloat16)
    decoder.config.head_dim = decoder.config.hidden_size // decoder.config.num_attention_heads
    return StreamingCodecDecoder(decoder, SLOTS)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_batch_past_grid_limit_matches_split_batches():
    whole = _streaming_decoder()
    split = _streaming_decoder()
    assert SLOTS * FRAMES * whole.spf > 65535 * 32
    torch.manual_seed(7)
    codes = torch.randint(0, 32, (SLOTS, FRAMES, 2), device="cuda", dtype=torch.int32)
    slots = torch.arange(SLOTS, device="cuda", dtype=torch.int32)
    pos = torch.zeros(SLOTS, device="cuda", dtype=torch.int32)

    actual = whole(codes, slots, pos)

    half = SLOTS // 2
    expected = torch.cat([split(codes[:half], slots[:half], pos[:half]), split(codes[half:], slots[half:], pos[half:])])
    torch.accelerator.synchronize()
    assert actual.shape == (SLOTS, FRAMES * whole.spf)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
