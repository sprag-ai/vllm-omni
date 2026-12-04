# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from vllm.logger import init_logger
from vllm.outputs import RequestOutput

from vllm_omni.config.watermarking import TEXT_MODALITY, WatermarkConfig
from vllm_omni.engine import OmniEngineCoreOutput
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload
from vllm_omni.outputs.output_modality import OutputModalityNames
from vllm_omni.watermarking.base import REQUEST_FAILURES, Watermarker, WatermarkFailureError
from vllm_omni.watermarking.converters import (
    MEDIA_CONVERTERS,
    media_to_tensor,
    restore_media,
)

logger = init_logger(__name__)

OutputPayload = MultimodalPayload | dict[str, object]


def _media_tensor(modality: OutputModalityNames, data: object) -> torch.Tensor:
    """Convert one media value to the tensor a watermarker takes."""
    # NOTE: This is to avoid double watermarking on cumulative semantics.
    if modality == OutputModalityNames.AUDIO and isinstance(data, list):
        raise TypeError("audio chunk lists must be watermarked per chunk before accumulation")
    return media_to_tensor(data, MEDIA_CONVERTERS[modality].to_tensor)


def _payload_metadata(modality: OutputModalityNames, payload: OutputPayload) -> Mapping[str, object]:
    if modality == OutputModalityNames.AUDIO and payload.get("sr") is None:
        return {"sr": payload.get("audio_sample_rate")}
    return payload


def _store_result(modality: OutputModalityNames, payload: OutputPayload, result: object) -> None:
    """Write a watermarked value back into its payload."""
    modality_key = modality.value
    if not isinstance(payload, MultimodalPayload):
        payload[modality_key] = result
    elif modality_key not in payload.tensors:
        payload.metadata[modality_key] = result
    elif isinstance(result, torch.Tensor):
        payload.tensors[modality_key] = result
    else:
        raise WatermarkFailureError("tensor payload must remain a tensor")


def watermark_media(
    request_id: str,
    modality: OutputModalityNames,
    watermarker: Watermarker,
    data: object,
    metadata: Mapping[str, object],
) -> object:
    """Watermark one media value and restore its output type.

    This is needed since current watermarkers assume torch tensors as inputs.
    """
    try:
        watermarked = watermarker.watermark_output(request_id, _media_tensor(modality, data), metadata)
        return restore_media(watermarked, data, MEDIA_CONVERTERS[modality].restore)
    except REQUEST_FAILURES as error:
        raise WatermarkFailureError(f"invalid {modality.value} output") from error


def watermark_payload(
    request_id: str,
    modality: OutputModalityNames,
    watermarker: Watermarker,
    payload: OutputPayload,
) -> None:
    """Watermark one modality payload in place."""
    data = payload.get(modality.value)
    if data is None or isinstance(data, list) and not data:
        return
    metadata = _payload_metadata(modality, payload)
    _store_result(modality, payload, watermark_media(request_id, modality, watermarker, data, metadata))


@dataclass
class _PayloadJob:
    """One modality payload of one output, awaiting its watermark."""

    request_id: str
    modality: OutputModalityNames
    payload: OutputPayload
    data: object
    tensor: torch.Tensor
    metadata: Mapping[str, object]


def _output_payloads(
    output: object,
    watermarkers: Mapping[str, Watermarker],
) -> list[tuple[OutputModalityNames, OutputPayload]]:
    """List the payloads of an output that a configured watermarker covers, in watermarking order."""
    if isinstance(output, OmniEngineCoreOutput):
        if output.multimodal_output is None:
            return []
        found = []
        for modality_key in watermarkers:
            modality = OutputModalityNames(modality_key)
            payload = MultimodalPayload.from_raw(output.multimodal_output, modality.value)
            if payload is None:
                continue
            output.multimodal_output = payload  # type: ignore[assignment]
            found.append((modality, payload))
        return found
    if isinstance(output, RequestOutput):
        payloads: list[OutputPayload] = [
            completion.multimodal_output
            for completion in output.outputs
            if isinstance(completion, MultimodalCompletionOutput) and completion.multimodal_output is not None
        ]
        if isinstance(output, OmniRequestOutput) and not output.outputs:
            if isinstance(output.multimodal_output, dict):
                payloads.append(output.multimodal_output)
        return [(OutputModalityNames(key), payload) for payload in payloads for key in watermarkers]
    # Output type is unhandled for watermarking; this should not happen
    raise TypeError(f"[watermark] unsupported output type: {type(output).__name__}")


def _handle_watermark_failure(
    request_id: str,
    watermarkers: Mapping[str, Watermarker],
    error: BaseException,
) -> None:
    """Log a watermark failure and discard any active state for this request.

    NOTE: Whether it's strict / not strict doesn't matter here, since we don't handle it in utils.
    """
    for watermarker in watermarkers.values():
        watermarker.discard_request_state(request_id)
    logger.error("Failed to watermark %s output for request %s", ", ".join(watermarkers), request_id, exc_info=error)


def watermark_outputs(
    outputs: Sequence[OmniEngineCoreOutput | RequestOutput],
    watermarkers: Mapping[str, Watermarker],
) -> set[str]:
    """Watermark outputs in place; returns the request ids whose outputs failed watermarking.

    Each watermarker receives every payload of its modality in one ``watermark_output_batch`` call, so an
    implementation can share work across the requests of one engine step.
    """
    failures: dict[str, BaseException] = {}
    jobs: dict[str, list[_PayloadJob]] = {key: [] for key in watermarkers}
    for output in outputs:
        for modality, payload in _output_payloads(output, watermarkers):
            data = payload.get(modality.value)
            if data is None or isinstance(data, list) and not data:
                continue
            try:
                tensor = _media_tensor(modality, data)
            except REQUEST_FAILURES as error:
                failures.setdefault(output.request_id, error)
                continue
            metadata = _payload_metadata(modality, payload)
            jobs[modality.value].append(_PayloadJob(output.request_id, modality, payload, data, tensor, metadata))

    for modality_key, modality_jobs in jobs.items():
        modality_jobs = [job for job in modality_jobs if job.request_id not in failures]
        if not modality_jobs:
            continue
        results = watermarkers[modality_key].watermark_output_batch(
            [(job.request_id, job.tensor, job.metadata) for job in modality_jobs]
        )
        for job, result in zip(modality_jobs, results, strict=True):
            if job.request_id in failures:
                continue
            try:
                if isinstance(result, Exception):
                    raise result
                _store_result(
                    job.modality, job.payload, restore_media(result, job.data, MEDIA_CONVERTERS[job.modality].restore)
                )
            except (*REQUEST_FAILURES, WatermarkFailureError) as error:
                failures[job.request_id] = error

    for request_id, error in failures.items():
        _handle_watermark_failure(request_id, watermarkers, error)

    for output in outputs:
        if isinstance(output, RequestOutput) and output.finished:
            for watermarker in watermarkers.values():
                watermarker.discard_request_state(output.request_id)
    return set(failures)


def to_vllm_watermark_config(
    watermark_config: WatermarkConfig | None,
    final_output_type: str | None,
    use_v2_model_runner: bool,
) -> dict[str, object] | None:
    """Select vLLM's text watermark config for a stage that outputs text."""
    text_config = None if watermark_config is None else watermark_config.modalities.get(TEXT_MODALITY)
    if text_config is None or final_output_type != TEXT_MODALITY:
        return None

    # vLLM only supports watermarking text through model runner v2
    if not use_v2_model_runner:
        logger.warning("Text output will not be watermarked; vLLM watermarking requires model_runner v2")
        return None

    # Validation is left to vLLM since we need to pass it to the vLLM Config initializer anyway
    return dict(text_config)
