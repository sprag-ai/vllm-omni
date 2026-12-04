# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch
from vllm.utils.import_utils import PlaceholderModule

from vllm_omni.config.watermarking import WatermarkConfig
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.output_modality import OutputModalityNames
from vllm_omni.watermarking import AudioSealWatermarker, AudioTensor, AudioWatermarkerBase, audio_seal
from vllm_omni.watermarking.utils import watermark_outputs, watermark_payload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
TEST_SAMPLE_RATE = 16_000


class _RecordingAudioWatermarker(AudioWatermarkerBase[object]):
    """Record audio layouts received by an implementation."""

    supports_stereo = True

    def __init__(self) -> None:
        super().__init__()
        self.to_wm_shapes: list[torch.Size] = []
        self.verify_wm_shapes: list[torch.Size] = []
        self.watermarked: set[int] = set()

    def _new_audio_state(self, data: AudioTensor) -> object:
        return object()

    def _watermark_audio(self, data: AudioTensor, state: object) -> AudioTensor:
        self.to_wm_shapes.append(data.samples.shape)
        watermarked = data.samples.clone()
        self.watermarked.add(self._tensor_hash(watermarked))
        return AudioTensor(watermarked, data.sample_rate)

    def _is_audio_watermarked(self, data: AudioTensor) -> bool:
        self.verify_wm_shapes.append(data.samples.shape)
        return self._tensor_hash(data.samples) in self.watermarked

    @staticmethod
    def _tensor_hash(tensor: torch.Tensor) -> int:
        """Hash tensor storage so views retain identity."""
        return hash(tensor.untyped_storage())


@pytest.mark.parametrize(
    ("input_shape", "implementation_shape"),
    [
        ((100,), (1, 1, 100)),
        ((1, 100), (1, 1, 100)),
        ((2, 100), (1, 2, 100)),
        ((1, 2, 100), (1, 2, 100)),
    ],
)
def test_audio_base_round_trips_common_layouts(
    input_shape: tuple[int, ...],
    implementation_shape: tuple[int, ...],
) -> None:
    """Ensure watermarking round-trips common layouts through canonical audio."""
    watermarker = _RecordingAudioWatermarker()
    samples = torch.randn(input_shape)
    audio = AudioTensor(samples, TEST_SAMPLE_RATE)

    wm_audio = watermarker.watermark_output("request", audio.samples, {"sr": audio.sample_rate})
    assert wm_audio.shape == input_shape
    assert not watermarker.is_watermarked(audio)
    assert watermarker.is_watermarked(AudioTensor(wm_audio, audio.sample_rate))

    assert watermarker.to_wm_shapes == [implementation_shape]
    assert watermarker.verify_wm_shapes == [implementation_shape, implementation_shape]
    assert audio.samples.shape == input_shape
    watermarker.close()


@pytest.mark.parametrize("bad_sampling_rate", [None, 24_000.0])
def test_audio_output_requires_integer_sample_rate(bad_sampling_rate: object) -> None:
    """Ensure audio output rejects missing or non-integer sample rates."""
    watermarker = _RecordingAudioWatermarker()

    with pytest.raises(TypeError, match="integer 'sr'"):
        watermarker.watermark_output("request", torch.zeros(100), {"sr": bad_sampling_rate})


def test_watermark_payload_preserves_numpy_audio_output() -> None:
    watermarker = _RecordingAudioWatermarker()
    samples = np.zeros(100, dtype=np.float32)
    payload: dict[str, object] = {"audio": samples, "audio_sample_rate": TEST_SAMPLE_RATE}

    try:
        watermark_payload("request", OutputModalityNames.AUDIO, watermarker, payload)
    finally:
        watermarker.close()

    output = payload["audio"]
    assert isinstance(output, np.ndarray)
    assert output.shape == samples.shape


def test_watermark_outputs_handles_diffusion_audio() -> None:
    watermarker = _RecordingAudioWatermarker()
    samples = np.zeros(100, dtype=np.float32)
    output = OmniRequestOutput.from_diffusion(
        request_id="request",
        images=[],
        multimodal_output={"audio": samples, "audio_sample_rate": TEST_SAMPLE_RATE},
        final_output_type="audio",
    )

    watermark_outputs([output], {"audio": watermarker})

    assert isinstance(output.multimodal_output["audio"], np.ndarray)
    assert watermarker.to_wm_shapes == [torch.Size((1, 1, 100))]


def test_watermark_outputs_reports_failed_requests() -> None:
    """Ensure failed watermarking on requests are returned by ID."""
    watermarker = _RecordingAudioWatermarker()
    # Create two requests, where one is valid, but the other isn't since it has no sampling rate
    outputs = [
        OmniRequestOutput.from_diffusion(
            request_id=request_id,
            images=[],
            multimodal_output={"audio": np.zeros(100, dtype=np.float32), "audio_sample_rate": sample_rate},
            final_output_type="audio",
        )
        for request_id, sample_rate in (("bad", None), ("good", TEST_SAMPLE_RATE))
    ]

    assert watermark_outputs(outputs, {"audio": watermarker}) == {"bad"}
    assert watermarker.to_wm_shapes == [torch.Size((1, 1, 100))]


def test_missing_audioseal_names_install_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure missing AudioSeal reports the required install extra."""
    monkeypatch.setattr(audio_seal, "loader", PlaceholderModule("audioseal"))

    with pytest.raises(ImportError, match=r"vllm-omni\[watermarking\]"):
        AudioSealWatermarker()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_rejects_unsupported_channel_layout() -> None:
    """Ensure AudioSeal rejects unsupported channel layouts."""
    pytest.importorskip("audioseal")
    watermarker = AudioSealWatermarker()

    with pytest.raises(ValueError, match="channel dimension must be axis 1"):
        watermarker.watermark(
            "request",
            AudioTensor(torch.zeros((1, 100, 2)), TEST_SAMPLE_RATE),
        )

    watermarker.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
@pytest.mark.parametrize(
    ("channels", "chunk_samples", "noise_std"),
    [
        pytest.param(1, None, 0.05, id="mono-whole"),
        pytest.param(1, 8_000, 0.05, id="mono-streaming"),
        pytest.param(1, 8_000, 0.95, id="mono-streaming-loud"),
        pytest.param(2, 8_000, 0.05, id="stereo-streaming"),
        pytest.param(2, 8_000, 0.95, id="stereo-streaming-loud"),
    ],
)
def test_audioseal_survives_pcm16_wav_encoding(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    channels: int,
    chunk_samples: int | None,
    noise_std: float,
) -> None:
    """Ensure mono and stereo watermarks survive PCM16 quantization."""
    pytest.importorskip("audioseal")
    sample_rate = TEST_SAMPLE_RATE
    generator = torch.Generator().manual_seed(0)
    source = (torch.randn((1, channels, sample_rate * 2), generator=generator) * noise_std).clamp_(-1, 1)
    if noise_std == 0.95:
        assert (source.abs() == 1).any()
    watermarker = AudioSealWatermarker()
    rng_state = torch.random.get_rng_state()
    chunk_samples = chunk_samples or source.shape[-1]

    chunks = [
        watermarker.watermark("request", AudioTensor(chunk, sample_rate)).samples
        for chunk in source.split(chunk_samples, dim=-1)
    ]
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert ("does not support stereo" in caplog.text) == (channels == 2)

    path = tmp_path / f"watermarked-{sample_rate}hz-{channels}ch.wav"
    watermarked = torch.cat(chunks, dim=-1).squeeze(0)
    assert watermarked.shape == source.squeeze(0).shape
    assert watermarked.abs().amax() <= 1
    if channels == 2:
        torch.testing.assert_close(
            watermarked[0] - watermarked[1],
            source[0, 0] - source[0, 1],
        )
    soundfile.write(path, watermarked.T.cpu().numpy(), sample_rate, subtype="PCM_16")
    assert soundfile.info(path).subtype == "PCM_16"
    encoded, encoded_rate = soundfile.read(path, dtype="float32", always_2d=True)

    assert encoded_rate == sample_rate
    reloaded = torch.from_numpy(encoded.T.copy()).unsqueeze(0)
    assert watermarker.is_watermarked(AudioTensor(reloaded, encoded_rate))
    watermarker.discard_request_state("request")
    watermarker.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
@pytest.mark.parametrize(
    ("sample_rate", "chunk_samples"),
    [
        pytest.param(8_000, 8_000, id="8khz-streaming"),
        pytest.param(22_050, 11_025, id="22.05khz-streaming"),
        pytest.param(24_000, None, id="24khz-whole"),
        pytest.param(48_000, 24_000, id="48khz-streaming"),
    ],
)
def test_audioseal_watermarks_native_sample_rates(
    sample_rate: int,
    chunk_samples: int | None,
) -> None:
    """Ensure native-rate whole and streamed audio remains detectable."""
    pytest.importorskip("audioseal")
    source = (
        torch.randn(
            (1, 1, sample_rate * 2),
            generator=torch.Generator().manual_seed(0),
        )
        * 0.05
    )
    watermarker = AudioSealWatermarker()

    try:
        chunk_samples = chunk_samples or source.shape[-1]
        chunks = [
            watermarker.watermark("request", AudioTensor(chunk, sample_rate))
            for chunk in source.split(chunk_samples, dim=-1)
        ]
        watermarked = AudioTensor(
            torch.cat([chunk.samples for chunk in chunks], dim=-1),
            sample_rate,
        )

        assert watermarked.samples.shape == source.shape
        assert all(chunk.sample_rate == sample_rate for chunk in chunks)
        assert watermarker.is_watermarked(watermarked)
    finally:
        watermarker.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_is_deterministic_across_interleaved_requests() -> None:
    """Ensure interleaved requests remain isolated and deterministic."""
    pytest.importorskip("audioseal")
    sample_rate = TEST_SAMPLE_RATE
    sources = {
        request_id: torch.randn((1, 1, sample_rate), generator=torch.Generator().manual_seed(seed)) * 0.05
        for request_id, seed in (("request-1", 1), ("request-2", 2))
    }

    rng_state = torch.random.get_rng_state()
    watermarker = AudioSealWatermarker()
    chunks = {request_id: source.split(sample_rate // 2, dim=-1) for request_id, source in sources.items()}
    expected = {}
    for request_id, request_chunks in chunks.items():
        expected[request_id] = torch.cat(
            [
                watermarker.watermark(f"expected-{request_id}", AudioTensor(chunk, sample_rate)).samples
                for chunk in request_chunks
            ],
            dim=-1,
        )
        watermarker.discard_request_state(f"expected-{request_id}")

    interleaved: dict[str, list[torch.Tensor]] = {"request-1": [], "request-2": []}
    for chunk_index in range(len(next(iter(chunks.values())))):
        for request_id in interleaved:
            data = AudioTensor(chunks[request_id][chunk_index], sample_rate)
            interleaved[request_id].append(watermarker.watermark(request_id, data).samples)

    assert all(torch.equal(torch.cat(interleaved[request_id], dim=-1), expected[request_id]) for request_id in sources)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    watermarker.close()


class _BatchRecordingAudioWatermarker(_RecordingAudioWatermarker):
    """Record which chunks each batched call receives."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_lengths: list[list[int]] = []

    def _watermark_audio_batch(self, data, states):
        self.batch_lengths.append([chunk.samples.shape[-1] for chunk in data])
        return super()._watermark_audio_batch(data, states)


def test_audio_watermark_batch_keeps_each_request_in_order() -> None:
    """Ensure repeated request ids are split across rounds and results keep the input order."""
    watermarker = _BatchRecordingAudioWatermarker()
    items = [
        ("request-1", AudioTensor(torch.zeros(10), TEST_SAMPLE_RATE)),
        ("request-2", AudioTensor(torch.zeros(20), TEST_SAMPLE_RATE)),
        ("request-1", AudioTensor(torch.zeros(30), TEST_SAMPLE_RATE)),
    ]

    results = watermarker.watermark_batch(items)

    assert [result.samples.shape for result in results] == [(10,), (20,), (30,)]
    assert watermarker.batch_lengths == [[10, 20], [30]]
    watermarker.close()


def test_watermark_outputs_batches_one_step_across_requests() -> None:
    """Ensure every audio payload of one step reaches the watermarker in a single batched call."""
    watermarker = _BatchRecordingAudioWatermarker()
    outputs = [
        OmniRequestOutput.from_diffusion(
            request_id=f"request-{length}",
            images=[],
            multimodal_output={"audio": np.zeros(length, dtype=np.float32), "audio_sample_rate": TEST_SAMPLE_RATE},
            final_output_type="audio",
        )
        for length in (100, 200, 300)
    ]

    assert watermark_outputs(outputs, {"audio": watermarker}) == set()
    assert watermarker.batch_lengths == [[100, 200, 300]]
    assert [output.multimodal_output["audio"].shape for output in outputs] == [(100,), (200,), (300,)]


def test_watermark_config_validates_algorithm_options() -> None:
    """Ensure modality options must be constructor arguments of the algorithm's watermarker."""
    config = WatermarkConfig({"audio": {"algorithm": "audioseal", "device": "cuda"}})
    assert config.modalities["audio"]["device"] == "cuda"

    with pytest.raises(ValueError, match="unsupported options devcie"):
        WatermarkConfig({"audio": {"algorithm": "audioseal", "devcie": "cuda"}})


def _batched_matches_sequential(device: str) -> None:
    """Watermark interleaved requests with mixed chunk lengths batched and one chunk at a time; compare."""
    sample_rate = 24_000
    # One codec frame, then a longer chunk, then a remainder: the Qwen3-TTS streaming pattern.
    frame = 1_920
    plans = {f"request-{seed}": [frame, 5 * frame, (seed + 1) * frame] for seed in range(2)}
    plans["request-short"] = [frame, 2 * frame]
    sources = {
        request_id: torch.randn((1, 1, sum(sizes)), generator=torch.Generator().manual_seed(index)) * 0.05
        for index, (request_id, sizes) in enumerate(plans.items())
    }
    chunks = {request_id: sources[request_id].split(plans[request_id], dim=-1) for request_id in plans}
    steps = [
        [
            (request_id, AudioTensor(chunks[request_id][step], sample_rate))
            for request_id in plans
            if step < len(chunks[request_id])
        ]
        for step in range(max(map(len, chunks.values())))
    ]

    sequential = AudioSealWatermarker(device=device)
    batched = AudioSealWatermarker(device=device)
    try:
        expected = {request_id: [] for request_id in plans}
        actual = {request_id: [] for request_id in plans}
        for step in steps:
            for request_id, data in step:
                expected[request_id].append(sequential.watermark(request_id, data).samples)
            for (request_id, _), result in zip(step, batched.watermark_batch(step), strict=True):
                assert not isinstance(result, Exception), result
                actual[request_id].append(result.samples)
        for request_id in plans:
            watermarked = torch.cat(actual[request_id], dim=-1)
            assert watermarked.device == sources[request_id].device
            torch.testing.assert_close(watermarked, torch.cat(expected[request_id], dim=-1), atol=1e-3, rtol=0)
        assert batched.is_watermarked(AudioTensor(torch.cat(actual["request-0"], dim=-1), sample_rate))
    finally:
        sequential.close()
        batched.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_batched_matches_sequential_on_cpu() -> None:
    """Ensure batching streams across requests leaves every request's watermark unchanged."""
    pytest.importorskip("audioseal")
    _batched_matches_sequential("cpu")


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_audioseal_batched_matches_sequential_on_cuda() -> None:
    """Ensure the generator on CUDA returns CPU audio that matches per-chunk watermarking."""
    pytest.importorskip("audioseal")
    _batched_matches_sequential("cuda")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_batch_samples": 0}, "max_batch_samples must be a positive integer"),
        ({"max_batch_items": True}, "max_batch_items must be a positive integer"),
        ({"max_batch_samples": 319}, "max_batch_samples must be at least 320"),
    ],
)
def test_audioseal_rejects_invalid_batch_limits(options: dict[str, object], message: str) -> None:
    """Ensure batch limits are validated before the generator loads."""
    pytest.importorskip("audioseal")
    with pytest.raises(ValueError, match=message):
        AudioSealWatermarker(**options)


def _steps(request_count: int, lengths: list[int], sample_rate: int = 24_000) -> list[list[tuple[str, AudioTensor]]]:
    """One step per chunk length, each carrying the next chunk of every request."""
    generator = torch.Generator().manual_seed(0)
    return [
        [
            (f"request-{index}", AudioTensor(torch.randn((1, 1, length), generator=generator) * 0.05, sample_rate))
            for index in range(request_count)
        ]
        for length in lengths
    ]


def _record_groups(watermarker: AudioSealWatermarker, monkeypatch: pytest.MonkeyPatch, fail_above: int | None = None):
    """Record the chunk count of every generator forward; optionally run out of memory above a count."""
    sizes: list[int] = []
    forward = watermarker._watermark_group

    def recording(chunks, states):
        sizes.append(len(chunks))
        if fail_above is not None and len(chunks) > fail_above:
            raise torch.OutOfMemoryError("simulated")
        return forward(chunks, states)

    monkeypatch.setattr(watermarker, "_watermark_group", recording)
    return sizes


def _assert_matches_unbatched(steps, results_by_step) -> None:
    reference = AudioSealWatermarker()
    try:
        for step, results in zip(steps, results_by_step, strict=True):
            for (request_id, data), result in zip(step, results, strict=True):
                assert not isinstance(result, Exception), result
                expected = reference.watermark(request_id, data).samples
                torch.testing.assert_close(result.samples, expected, atol=1e-3, rtol=0)
    finally:
        reference.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_splits_groups_at_batch_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure one forward never exceeds max_batch_items chunks or max_batch_samples samples."""
    pytest.importorskip("audioseal")
    watermarker = AudioSealWatermarker(max_batch_samples=3 * 1_920, max_batch_items=2)
    sizes = _record_groups(watermarker, monkeypatch)
    steps = _steps(5, [1_920, 3_840])
    try:
        results = [watermarker.watermark_batch(step) for step in steps]
    finally:
        watermarker.close()

    # 1,920-sample chunks are limited by items (2 per forward), 3,840-sample chunks by samples (1 per forward).
    assert sizes == [2, 2, 1, 1, 1, 1, 1, 1]
    _assert_matches_unbatched(steps, results)


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_retries_out_of_memory_in_halves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure a forward that runs out of memory is retried in halves without advancing state twice."""
    pytest.importorskip("audioseal")
    watermarker = AudioSealWatermarker()
    sizes = _record_groups(watermarker, monkeypatch, fail_above=1)
    steps = _steps(4, [1_920, 1_920])
    try:
        results = [watermarker.watermark_batch(step) for step in steps]
    finally:
        watermarker.close()

    assert sizes == [4, 2, 1, 1, 2, 1, 1] * 2
    _assert_matches_unbatched(steps, results)


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_streams_oversized_chunk_in_pieces() -> None:
    """Ensure a chunk longer than max_batch_samples streams through as several forwards and stays watermarked.

    AudioSeal's streaming output depends on where chunks are cut, so pieces are checked by detection rather
    than against the whole chunk.
    """
    pytest.importorskip("audioseal")
    watermarker = AudioSealWatermarker(max_batch_samples=9_600)
    forwards: list[int] = []
    watermarker._model.register_forward_pre_hook(lambda _module, args: forwards.append(args[0].shape[-1]))
    source = torch.randn((1, 1, 5 * 9_600 + 640), generator=torch.Generator().manual_seed(0)) * 0.05
    try:
        watermarked = watermarker.watermark("request", AudioTensor(source, 24_000))
        assert forwards == [9_600] * 5 + [640]
        assert watermarked.samples.shape == source.shape
        assert watermarker.is_watermarked(watermarked)
    finally:
        watermarker.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
def test_audioseal_state_owns_its_storage() -> None:
    """Ensure retained streaming state does not pin the forward's activation buffers between chunks."""
    pytest.importorskip("audioseal")
    watermarker = AudioSealWatermarker()
    try:
        watermarker.watermark("single", AudioTensor(torch.randn(1, 1, 9_600) * 0.05, 24_000))
        watermarker.watermark_batch(_steps(3, [9_600])[0])
        for request_id, state in watermarker._request_states.items():
            for module_state in state.audio_state.streaming_state.values():
                for value in vars(module_state).values():
                    if isinstance(value, torch.Tensor):
                        assert value.untyped_storage().nbytes() == value.numel() * value.element_size(), request_id
    finally:
        watermarker.close()


@pytest.mark.local_model
@pytest.mark.slow
@pytest.mark.tts
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_audioseal_cuda_memory_stays_under_profiled_ceiling() -> None:
    """Ensure mixed-shape steps on CUDA stay under the ceiling profiled at startup, which close releases."""
    pytest.importorskip("audioseal")
    watermarker = AudioSealWatermarker(device="cuda", max_batch_samples=65_536, max_batch_items=8)
    device = watermarker._device
    try:
        assert watermarker._ceiling is not None
        torch.accelerator.reset_peak_memory_stats(device)
        for request_count, length in ((20, 1_920), (11, 9_600), (3, 48_000), (20, 320)):
            for step in _steps(request_count, [length, length]):
                assert all(not isinstance(result, Exception) for result in watermarker.watermark_batch(step))
        assert torch.accelerator.max_memory_allocated(device) <= watermarker._ceiling
        assert audio_seal._CUDA_CEILINGS[device.index] == [watermarker._ceiling]
    finally:
        watermarker.close()
    assert audio_seal._CUDA_CEILINGS[device.index] == []
