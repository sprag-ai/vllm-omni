# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest

# isort: off
import vllm_omni  # noqa: F401 - import for request patches
from vllm.v1.core.sched.scheduler import Scheduler
# isort: on

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("scheduler_cls", [OmniARScheduler, OmniGenerationScheduler])
def test_make_stats_publishes_the_idle_snapshot_inside_the_interval(monkeypatch, scheduler_cls):
    state = {"busy": True}
    monkeypatch.setattr(Scheduler, "make_stats", lambda self, *args, **kwargs: object())
    monkeypatch.setattr(scheduler_cls, "get_request_counts", lambda self: (0, 1) if state["busy"] else (0, 0))
    scheduler = scheduler_cls.__new__(scheduler_cls)

    assert scheduler.make_stats() is not None
    assert scheduler.make_stats() is None

    state["busy"] = False
    assert scheduler.make_stats() is not None
    assert scheduler.make_stats() is None

    state["busy"] = True
    assert scheduler.make_stats() is None

    state["busy"] = False
    assert scheduler.make_stats() is not None
