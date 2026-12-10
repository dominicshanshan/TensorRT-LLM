# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SpecSampler.update_requests appends the logprobs of the tokens a step adds to a request."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)
from tensorrt_llm.executor.logprobs import Logprob

pytestmark = pytest.mark.cpu_only

DRAFT_LEN = 3
MAX_SEQ_LEN = 64
END_ID = 5


def _request(slot, *, return_log_probs=True, simple_format=True, max_new_tokens=32):
    request = LlmRequest(
        request_id=slot,
        seq_slot=slot,
        max_new_tokens=max_new_tokens,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=END_ID,
        return_log_probs=return_log_probs,
        num_logprobs=0,
        logprobs_simple_format=simple_format and return_log_probs,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    return request


def _sampler():
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = MAX_SEQ_LEN
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = DRAFT_LEN + 1
    return sampler


def _state(requests, tokens, lens, logprobs, ranks, num_slots):
    """``tokens`` / ``logprobs`` / ``ranks``: per request, its accepted-token row."""
    new_tokens = torch.zeros(DRAFT_LEN + 1, num_slots, 1, dtype=torch.int32)
    new_tokens_lens = torch.zeros(num_slots, dtype=torch.int32)
    for request, row, n in zip(requests, tokens, lens):
        new_tokens[: len(row), request.py_seq_slot, 0] = torch.tensor(row, dtype=torch.int32)
        new_tokens_lens[request.py_seq_slot] = n
    host = SampleStateTensorsSpec(
        new_tokens=new_tokens,
        new_tokens_lens=new_tokens_lens,
        next_draft_tokens=torch.zeros(num_slots, DRAFT_LEN, dtype=torch.int32),
        new_tokens_logprobs=torch.tensor(logprobs, dtype=torch.float32),
        new_tokens_logprob_ranks=torch.tensor(ranks, dtype=torch.int32),
    )
    return SampleStateSpec(
        requests=requests,
        device=host,
        host=host,
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=DRAFT_LEN,
        draft_lens=[DRAFT_LEN] * len(requests),
    )


def _exact(values):
    """float32 round trip, as the host copy holds them."""
    return torch.tensor(values, dtype=torch.float32).tolist()


def test_update_requests_appends_the_added_tokens_logprobs():
    # Slots out of request order: rows follow the requests, tokens follow the slots.
    full = _request(4)
    stopped = _request(1)
    no_logprobs = _request(2, return_log_probs=False)
    dict_format = _request(0, simple_format=False)
    length_cap = _request(3, max_new_tokens=2)
    requests = [full, stopped, no_logprobs, dict_format, length_cap]
    tokens = [
        [7, 8, 9, 10],
        [7, END_ID, 9, 10],
        [7, 8, 9, 10],
        [11, 12, 13, 14],
        [7, 8, 9, 10],
    ]
    lens = [4, 4, 4, 2, 4]
    logprobs = [[-0.5 - 0.1 * i - r for i in range(DRAFT_LEN + 1)] for r in range(len(requests))]
    ranks = [[i + r for i in range(DRAFT_LEN + 1)] for r in range(len(requests))]
    sampler = _sampler()
    sampler.update_requests(_state(requests, tokens, lens, logprobs, ranks, num_slots=5))

    assert full.py_result.log_probs == [_exact(logprobs[0])]
    # The end id finishes the request after its second token.
    assert stopped.state == LlmRequestState.GENERATION_COMPLETE
    assert stopped.py_result.log_probs == [_exact(logprobs[1][:2])]
    assert no_logprobs.py_result.log_probs is None
    # The format TorchSampler returns without top logprobs: 1-based ranks.
    want = [{11: Logprob(_exact(logprobs[3])[0], 4)}, {12: Logprob(_exact(logprobs[3])[1], 5)}]
    assert dict_format.py_result.log_probs == [want]
    # max_new_tokens leaves room for two of the four accepted tokens.
    assert length_cap.state == LlmRequestState.GENERATION_COMPLETE
    assert length_cap.py_result.log_probs == [_exact(logprobs[4][:2])]
    for request in requests:
        if request.py_return_log_probs:
            generated = request.get_tokens(0)[3:]
            assert len(request.py_result.log_probs[0]) == len(generated)

    # The next step extends the running request's logprobs.
    sampler.update_requests(
        _state([full], [[20, 21, 22, 23]], [3], [[-1.0, -2.0, -3.0, -4.0]], [[0] * 4], 5)
    )
    assert full.py_result.log_probs == [_exact(logprobs[0]) + [-1.0, -2.0, -3.0]]
    assert len(full.get_tokens(0)) == 3 + 4 + 3


def test_update_requests_without_logprobs_state_appends_nothing():
    request = _request(0)
    sampler = _sampler()
    state = _state([request], [[7, 8, 9, 10]], [2], [[0.0] * 4], [[0] * 4], 1)
    state.host.new_tokens_logprobs = None
    state.host.new_tokens_logprob_ranks = None
    sampler.update_requests(state)
    assert request.get_tokens(0) == [1, 2, 3, 7, 8]
    assert request.py_result.log_probs is None
