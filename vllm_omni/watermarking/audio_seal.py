# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from vllm.logger import init_logger
from vllm.utils.import_utils import PlaceholderModule

from vllm_omni.watermarking.base import ITEM_ERRORS, AudioWatermarkerBase
from vllm_omni.watermarking.types import AudioTensor

logger = init_logger(__name__)

if TYPE_CHECKING:
    from audioseal.models import AudioSealDetector, AudioSealWM

try:
    import audioseal.loader as loader
except ImportError:
    loader = PlaceholderModule("audioseal")  # type: ignore[assignment]

_GENERATOR_CARD = "audioseal_wm_streaming"
# Torch-compiled AudioSeal streams chunks in multiples of this many samples.
_CHUNK_QUANTUM = 320
# Headroom over the profiled peak for allocator fragmentation across chunk shapes.
_MEMORY_MARGIN = 1.25
# Memory ceilings of every AudioSeal generator in this process, by CUDA device index.
_CUDA_CEILINGS: dict[int, list[int]] = {}
_PROFILE_SAMPLE_RATE = 24_000
# Streaming-state fields laid out [layers, batch, hidden]; every other tensor field is batch-first.
_LSTM_STATE_FIELDS = frozenset({"previous_h", "previous_c"})


@dataclass
class _AudioSealState:
    """Hold state retained between chunks of one AudioSeal stream."""

    batch_size: int
    sample_rate: int
    message: torch.Tensor
    streaming_state: dict[str, object] | None = None


class AudioSealWatermarker(AudioWatermarkerBase[_AudioSealState]):
    """Watermark audio with Meta AudioSeal."""

    supports_stereo = False

    def __init__(self, device: str = "cpu", max_batch_samples: int = 1_048_576, max_batch_items: int = 64) -> None:
        """Load the streaming AudioSeal generator onto ``device``, any value ``torch.device`` accepts.

        One forward watermarks at most ``max_batch_items`` chunks totalling at most ``max_batch_samples``
        samples; larger groups run as several forwards. Activation memory grows with both, about 3 KiB per
        sample and 1.3 MiB per chunk. On CUDA the generator profiles its largest forward at startup and caps
        this process's allocations on the device at that peak plus headroom, and fails if the device lacks the
        free memory. A forward that still runs out of memory is retried in halves.
        """
        super().__init__()
        if isinstance(loader, PlaceholderModule):
            raise ImportError("Audio watermarking requires `pip install 'vllm-omni[watermarking]'`")
        if not isinstance(device, str):
            raise TypeError(f"AudioSeal device must be a string, got {type(device).__name__}")
        for name, value in (("max_batch_samples", max_batch_samples), ("max_batch_items", max_batch_items)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"AudioSeal {name} must be a positive integer, got {value!r}")
        if max_batch_samples < _CHUNK_QUANTUM:
            raise ValueError(f"AudioSeal max_batch_samples must be at least {_CHUNK_QUANTUM}")
        self._device = torch.device(device)
        self._max_batch_samples = max_batch_samples
        self._max_batch_items = max_batch_items
        logger.info("Loading AudioSeal watermark generator on %s", self._device)
        self._model = self._load_generator().to(self._device)
        # Get the message bit length from the model card; this is usually 16
        card = loader.load_local_model_config(_GENERATOR_CARD)
        if card is None:
            raise loader.ModelLoadError(f"AudioSeal model card {_GENERATOR_CARD} not found")
        self._message_bits = card.nbits
        # Detector isn't needed at inference time, but is convenient for testing etc, so we defer loading
        self._detector: AudioSealDetector | None = None
        self._ceiling: int | None = None
        if self._device.type == "cuda":
            self._reserve_cuda_memory()

    def _reserve_cuda_memory(self) -> None:
        """Profile the largest forward the batch limits allow and cap this process's allocations to fit it.

        Peak memory is roughly linear in samples and chunks, so it peaks where both limits bind; a grid of
        chunk lengths covers the per-length variation around that point.
        """
        device = (
            self._device
            if self._device.index is not None
            else torch.device("cuda", torch.accelerator.current_device_index())
        )
        self._device = device
        saturating = max(
            _CHUNK_QUANTUM, self._max_batch_samples // self._max_batch_items // _CHUNK_QUANTUM * _CHUNK_QUANTUM
        )
        lengths = {saturating, self._max_batch_samples // _CHUNK_QUANTUM * _CHUNK_QUANTUM}
        length = _CHUNK_QUANTUM
        while length <= self._max_batch_samples:
            lengths.add(length)
            length *= 2
        torch.accelerator.synchronize(device)
        torch.accelerator.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for length in sorted(lengths):
                count = max(1, min(self._max_batch_items, self._max_batch_samples // length))
                chunks = [AudioTensor(torch.zeros(1, 1, length), _PROFILE_SAMPLE_RATE)] * count
                states = [self._new_audio_state(chunks[0]) for _ in range(count)]
                # The second forward runs with stacked streaming state, as every chunk after a stream's first does.
                for _ in range(2):
                    self._watermark_group(chunks, states)
        torch.accelerator.synchronize(device)
        peak = torch.accelerator.max_memory_allocated(device)
        ceiling = int(peak * _MEMORY_MARGIN)
        # Profiling leaves cache fragmented across shapes; the ceiling only bounds reservations made after it.
        torch.accelerator.empty_cache()
        free, _ = torch.accelerator.get_memory_info(device)
        needed = ceiling - torch.accelerator.memory_reserved(device)
        if needed > free:
            raise RuntimeError(
                f"AudioSeal needs {needed / 2**30:.2f} GiB more on {device} but {free / 2**30:.2f} GiB is free; "
                "lower max_batch_samples or max_batch_items, or lower the stages' gpu_memory_utilization"
            )
        self._ceiling = ceiling
        ceilings = _CUDA_CEILINGS.setdefault(device.index, [])
        ceilings.append(ceiling)
        _apply_ceiling(device)
        logger.info(
            "AudioSeal on %s: profiled peak %.2f GiB, process memory ceiling %.2f GiB "
            "(max_batch_samples=%d, max_batch_items=%d)",
            device,
            peak / 2**30,
            sum(_CUDA_CEILINGS[device.index]) / 2**30,
            self._max_batch_samples,
            self._max_batch_items,
        )

    def _watermark_audio(self, data: AudioTensor, state: _AudioSealState) -> AudioTensor:
        """Watermark one chunk using retained AudioSeal state."""
        self._validate_audioseal_input(data)
        if data.samples.shape[0] != state.batch_size or data.sample_rate != state.sample_rate:
            raise ValueError("audio batch size and sample rate must remain stable within a stream")
        if data.samples.shape[-1] == 0:
            return data

        original_device = data.samples.device
        original_dtype = data.samples.dtype
        message = state.message.to(self._device)
        # A chunk over the batch limit streams through in pieces, so one forward never exceeds the profiled peak.
        step = max(_CHUNK_QUANTUM, self._max_batch_samples // state.batch_size // _CHUNK_QUANTUM * _CHUNK_QUANTUM)
        pieces = []
        for piece in data.samples.split(step, dim=-1):
            source = piece.to(device=self._device, dtype=torch.float32)
            # NOTE: AudioSeal >=0.2 accepts native-rate audio; we avoid resampling here to
            # avoid potential boundary artifacts across streamed chunks.
            # Furthermore, streaming handles whole / chunked output with comparable measured throughput
            with self._model.streaming(state.batch_size):
                if state.streaming_state is not None:
                    self._model.encoder.set_streaming_state(state.streaming_state)  # type: ignore[attr-defined]
                watermarked = self._model(source, message=message)
                state.streaming_state = _own_state(self._model.encoder.get_streaming_state())  # type: ignore[attr-defined]
            watermarked = self._add_residual_with_headroom(source, watermarked - source)
            pieces.append(watermarked.to(device=original_device, dtype=original_dtype))

        return AudioTensor(samples=torch.cat(pieces, dim=-1), sample_rate=data.sample_rate)

    def _watermark_audio_batch(
        self,
        data: Sequence[AudioTensor],
        states: Sequence[_AudioSealState],
    ) -> list[AudioTensor | Exception]:
        """Run one generator forward per group of chunks whose length and streaming state can be stacked.

        Per-call overhead dominates AudioSeal on short chunks, so a step's chunks from many requests share
        one forward. A group's output equals watermarking each chunk on its own, up to float rounding.
        """
        results: list[AudioTensor | Exception | None] = [None] * len(data)
        groups: dict[tuple[object, ...], list[int]] = {}
        for index, (chunk, state) in enumerate(zip(data, states, strict=True)):
            try:
                self._validate_audioseal_input(chunk)
                if chunk.samples.shape[0] != state.batch_size or chunk.sample_rate != state.sample_rate:
                    raise ValueError("audio batch size and sample rate must remain stable within a stream")
            except ITEM_ERRORS as error:
                results[index] = error
                continue
            if state.batch_size != 1 or chunk.samples.shape[-1] == 0:
                groups[("single", index)] = [index]
                continue
            signature = None if state.streaming_state is None else _state_signature(state.streaming_state)
            groups.setdefault((chunk.samples.shape[-1], chunk.sample_rate, signature), []).append(index)

        for indices in groups.values():
            if len(indices) == 1:
                index = indices[0]
                try:
                    results[index] = self._watermark_audio(data[index], states[index])
                except ITEM_ERRORS as error:
                    results[index] = error
                continue
            length = data[indices[0]].samples.shape[-1]
            per_forward = max(1, min(self._max_batch_items, self._max_batch_samples // length))
            for start in range(0, len(indices), per_forward):
                batch = indices[start : start + per_forward]
                try:
                    marked = self._watermark_bounded(
                        [data[index] for index in batch], [states[index] for index in batch]
                    )
                except ITEM_ERRORS as error:
                    for index in batch:
                        results[index] = error
                    continue
                for index, samples in zip(batch, marked, strict=True):
                    results[index] = AudioTensor(samples, data[index].sample_rate)
        return results  # type: ignore[return-value]

    def _watermark_bounded(
        self, chunks: Sequence[AudioTensor], states: Sequence[_AudioSealState]
    ) -> list[torch.Tensor]:
        """Watermark a group in one forward, retrying in halves when the device runs out of memory."""
        try:
            return self._watermark_group(chunks, states)
        except torch.OutOfMemoryError:
            if len(chunks) == 1:
                raise
        # Retried outside the handler: the traceback would keep the failed forward's activations alive.
        logger.warning(
            "AudioSeal ran out of memory on %d chunks of %d samples; retrying in halves",
            len(chunks),
            chunks[0].samples.shape[-1],
        )
        half = len(chunks) // 2
        return self._watermark_bounded(chunks[:half], states[:half]) + self._watermark_bounded(
            chunks[half:], states[half:]
        )

    def _watermark_group(self, chunks: Sequence[AudioTensor], states: Sequence[_AudioSealState]) -> list[torch.Tensor]:
        """Watermark equal-length mono chunks with stackable streaming states in one forward."""
        source = torch.cat([chunk.samples for chunk in chunks]).to(device=self._device, dtype=torch.float32)
        message = torch.cat([state.message for state in states]).to(self._device)
        with self._model.streaming(len(chunks)):
            if states[0].streaming_state is not None:
                stacked = _stack_states([cast(dict[str, object], state.streaming_state) for state in states])
                self._model.encoder.set_streaming_state(stacked)  # type: ignore[attr-defined]
            watermarked = self._model(source, message=message)
            new_states = _split_state(self._model.encoder.get_streaming_state(), len(chunks))  # type: ignore[attr-defined]
        watermarked = self._add_residual_with_headroom(source, watermarked - source)
        # States advance only once the whole group has succeeded.
        for state, new_state in zip(states, new_states, strict=True):
            state.streaming_state = new_state
        return [
            watermarked[index : index + 1].to(device=chunk.samples.device, dtype=chunk.samples.dtype)
            for index, chunk in enumerate(chunks)
        ]

    def _new_audio_state(self, data: AudioTensor) -> _AudioSealState:
        """Create a deterministic random message for an AudioSeal stream."""
        self._validate_audioseal_input(data)
        batch_size = data.samples.shape[0]
        # Use a local generator and generate a random binary payload
        generator = torch.Generator().manual_seed(0)
        message = torch.randint(0, 2, (batch_size, self._message_bits), generator=generator)
        return _AudioSealState(batch_size, data.sample_rate, message)

    @staticmethod
    def _load_generator() -> AudioSealWM:
        """Load the AudioSeal generator without changing global RNG state."""
        with torch.random.fork_rng(devices=[]):
            generator = cast(
                "AudioSealWM",
                loader.AudioSeal.load_generator(
                    _GENERATOR_CARD,
                    device=torch.device("cpu"),
                ),
            )
        generator.eval()
        return generator

    def _validate_audioseal_input(self, data: AudioTensor) -> None:
        """Validate AudioSeal channel requirements."""
        if data.samples.shape[1] != 1:
            raise ValueError("AudioSeal implementation requires mono audio")

    def _close(self) -> None:
        """Return this generator's share of the process memory ceiling."""
        if self._ceiling is not None:
            _CUDA_CEILINGS[self._device.index].remove(self._ceiling)
            _apply_ceiling(self._device)
            self._ceiling = None

    def _close_audio_state(self, state: _AudioSealState) -> None:
        """Discard retained AudioSeal streaming state."""
        state.streaming_state = None

    ### Related to detection / verifying existing watermarks
    def _is_audio_watermarked(self, data: AudioTensor) -> bool:
        """Detect an AudioSeal watermark in audio."""
        self._validate_audioseal_input(data)
        if data.samples.shape[-1] == 0:
            return False
        detector = self._detector
        if detector is None:
            logger.info("Loading AudioSeal watermark detector on CPU")
            detector = self._load_detector()
            self._detector = detector
        samples = data.samples.to(device="cpu", dtype=torch.float32)
        probability, _ = detector.detect_watermark(samples)
        return torch.as_tensor(probability).min().item() > 0.5

    @staticmethod
    def _load_detector() -> AudioSealDetector:
        """Load the AudioSeal detector without changing global RNG state."""
        with torch.random.fork_rng(devices=[]):
            detector = cast(
                "AudioSealDetector",
                loader.AudioSeal.load_detector(
                    "audioseal_detector_streaming",
                    device=torch.device("cpu"),
                ),
            )
        detector.eval()
        return detector


def _apply_ceiling(device: torch.device) -> None:
    """Cap this process's allocations on ``device`` at the summed ceilings of its AudioSeal generators."""
    ceilings = _CUDA_CEILINGS.get(device.index) or []
    _, total = torch.accelerator.get_memory_info(device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, sum(ceilings) / total) if ceilings else 1.0, device)


def _batch_dim(field: str) -> int:
    return 1 if field in _LSTM_STATE_FIELDS else 0


def _state_signature(state: dict[str, object]) -> tuple[object, ...]:
    """What must match for streaming states to stack: tensor shapes off the batch dim and scalar fields."""
    signature: list[object] = []
    for prefix in sorted(state):
        for field, value in sorted(vars(state[prefix]).items()):
            if isinstance(value, torch.Tensor):
                shape = list(value.shape)
                shape.pop(_batch_dim(field))
                signature.append((prefix, field, tuple(shape), value.dtype))
            else:
                signature.append((prefix, field, value))
    return tuple(signature)


def _stack_states(states: Sequence[dict[str, object]]) -> dict[str, object]:
    """Concatenate per-request streaming states along each field's batch dim."""
    stacked: dict[str, object] = {}
    for prefix, first in states[0].items():
        merged = type(first).__new__(type(first))
        for field, value in vars(first).items():
            if isinstance(value, torch.Tensor):
                value = torch.cat([vars(state[prefix])[field] for state in states], dim=_batch_dim(field))
            setattr(merged, field, value)
        stacked[prefix] = merged
    return stacked


def _own_state(state: dict[str, object]) -> dict[str, object]:
    """Copy streaming-state tensors out of the forward's activation buffers.

    ``get_streaming_state`` returns views; retaining them pins the chunk's whole activation storage, tens of MiB
    per request, between chunks.
    """
    owned: dict[str, object] = {}
    for prefix, module_state in state.items():
        item = type(module_state).__new__(type(module_state))
        for field, value in vars(module_state).items():
            setattr(item, field, value.clone() if isinstance(value, torch.Tensor) else value)
        owned[prefix] = item
    return owned


def _split_state(state: dict[str, object], count: int) -> list[dict[str, object]]:
    """Invert ``_stack_states`` for ``count`` single-item states, each owning its storage."""
    parts: list[dict[str, object]] = [{} for _ in range(count)]
    for prefix, merged in state.items():
        for index, part in enumerate(parts):
            item = type(merged).__new__(type(merged))
            for field, value in vars(merged).items():
                if isinstance(value, torch.Tensor):
                    value = value.narrow(_batch_dim(field), index, 1).clone()
                setattr(item, field, value)
            part[prefix] = item
    return parts
