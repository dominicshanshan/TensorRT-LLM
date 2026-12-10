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
"""The accepted tokens' logprobs of one-model speculative decoding: the verify step's
computation, the worker outputs that carry it, and the sampler's host copy and update."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.sampler.sampler import TorchSampler
from tensorrt_llm._torch.speculative import spec_sampler_base as sampler_ops
from tensorrt_llm._torch.speculative.eagle3 import MTPEagleWorker
from tensorrt_llm._torch.speculative.interface import accepted_token_logprobs
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    LOGPROBS_DISABLED_MSG,
    LOGPROBS_NOT_RETURNED_MSG,
    SpecSampler,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _logits(rows, vocab, seed, dtype=torch.float32):
    """Distinct scores spread over 8 nats, so ranks have no ties to break."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    order = torch.randperm(rows * vocab, generator=gen, device="cuda")
    return (order.view(rows, vocab).float() * (8.0 / (rows * vocab))).to(dtype)


def _accepted(batch, width, vocab, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    return torch.randint(0, vocab, (batch, width), generator=gen, device="cuda", dtype=torch.int32)


def _reference(logits, accepted, num_contexts):
    """log_softmax at each token's row: the context's last row, a generation request's row j."""
    batch, width = accepted.shape
    rows = torch.tensor(
        [
            [
                b if b < num_contexts else num_contexts + (b - num_contexts) * width + j
                for j in range(width)
            ]
            for b in range(batch)
        ],
        dtype=torch.int64,
        device=logits.device,
    )
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    tokens = accepted.clamp(0, logits.shape[-1] - 1).long()
    values = logprobs[rows, tokens]
    scores = logits.float()[rows]
    ranks = (scores > scores.gather(-1, tokens.unsqueeze(-1))).sum(-1)
    return values, ranks


@pytest.mark.parametrize("vocab", [1000, 32000], ids=["one_tile", "tiled"])
@pytest.mark.parametrize(
    "num_contexts,num_gens,width",
    [(0, 3, 4), (2, 3, 4), (3, 0, 2), (1, 2, 1)],
    ids=["generation", "mixed", "context", "no_drafts"],
)
def test_accepted_token_logprobs_are_log_softmax_at_each_tokens_row(
    vocab, num_contexts, num_gens, width
):
    batch = num_contexts + num_gens
    logits = _logits(num_contexts + num_gens * width, vocab, seed=width)
    accepted = _accepted(batch, width, vocab, seed=width)
    # Entries past a request's accepted tokens may hold anything.
    accepted[0, -1] = -3
    accepted[-1, -1] = vocab + 7

    values, ranks = accepted_token_logprobs(logits, accepted, num_contexts)

    want_values, want_ranks = _reference(logits, accepted, num_contexts)
    assert values.dtype == torch.float32 and ranks.dtype == torch.int32
    assert values.shape == ranks.shape == accepted.shape
    torch.testing.assert_close(values, want_values, atol=1e-4, rtol=0)
    assert torch.equal(ranks.long(), want_ranks)


def test_accepted_token_logprobs_read_bf16_and_strided_logits():
    num_contexts, num_gens, width, vocab = 1, 2, 3, 5000
    logits = _logits(num_contexts + num_gens * width, vocab, seed=3)
    accepted = _accepted(num_contexts + num_gens, width, vocab, seed=3)

    bf16 = logits.to(torch.bfloat16)
    values, _ = accepted_token_logprobs(bf16, accepted, num_contexts)
    torch.testing.assert_close(
        values, _reference(bf16, accepted, num_contexts)[0], atol=1e-4, rtol=0
    )

    wide = torch.zeros(logits.shape[0], 2 * vocab, device="cuda")
    wide[:, ::2] = logits
    values, ranks = accepted_token_logprobs(wide[:, ::2], accepted, num_contexts)
    want_values, want_ranks = _reference(logits, accepted, num_contexts)
    torch.testing.assert_close(values, want_values, atol=1e-4, rtol=0)
    assert torch.equal(ranks.long(), want_ranks)


def test_accepted_token_logprobs_reject_a_layout_they_do_not_read():
    accepted = torch.zeros(2, 4, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="do not match"):
        accepted_token_logprobs(torch.zeros(6, 100, device="cuda"), accepted, 1)
    with pytest.raises(TypeError):
        accepted_token_logprobs(SimpleNamespace(), accepted, 1)


def test_accepted_token_logprobs_replay_in_a_cuda_graph():
    num_contexts, num_gens, width, vocab = 1, 3, 4, 32000
    rows, batch = num_contexts + num_gens * width, num_contexts + num_gens
    static_logits = _logits(rows, vocab, seed=0)
    static_accepted = _accepted(batch, width, vocab, seed=0)
    # The eager pass compiles the kernels, as the engine's warmup does before capture.
    accepted_token_logprobs(static_logits, static_accepted, num_contexts)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values, ranks = accepted_token_logprobs(static_logits, static_accepted, num_contexts)
    for seed in (1, 2):
        static_logits.copy_(_logits(rows, vocab, seed=seed))
        static_accepted.copy_(_accepted(batch, width, vocab, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        want_values, want_ranks = _reference(static_logits, static_accepted, num_contexts)
        torch.testing.assert_close(values, want_values, atol=1e-4, rtol=0)
        assert torch.equal(ranks.long(), want_ranks)


def _forward_impl(logits, accepted, num_accepted, num_contexts, return_logprobs):
    """Eagle3OneModelWorker._forward_impl with acceptance and drafting stubbed out."""
    batch = accepted.shape[0]
    worker = object.__new__(MTPEagleWorker)
    worker._execute_guided_decoder_if_present = lambda logits: None
    worker.sample_and_accept_draft_tokens = lambda *args: (accepted, num_accepted)
    worker.sa_enhancer = None
    worker._uses_external_shared_target_kv = True
    worker._forward_external_shared_target_kv_draft_loop = lambda **kwargs: accepted[:, 1:]
    worker._prepare_next_new_tokens = lambda *args: accepted
    worker._auxiliary_state_handlers = []
    spec_metadata = SimpleNamespace(
        runtime_draft_len=accepted.shape[1] - 1,
        spec_resource_manager=None,
        batch_indices_cuda=torch.arange(batch, device="cuda"),
        sharded_target_logits=False,
        return_logprobs=return_logprobs,
    )
    attn_metadata = SimpleNamespace(
        num_seqs=batch, num_contexts=num_contexts, kv_cache_manager=None
    )
    tokens = logits.shape[0]
    return worker._forward_impl(
        torch.zeros(tokens, dtype=torch.int32, device="cuda"),
        torch.arange(tokens, device="cuda"),
        torch.zeros(tokens, 8, device="cuda"),
        logits,
        attn_metadata,
        spec_metadata,
        draft_model=None,
    )


@pytest.mark.parametrize("return_logprobs", [True, False])
def test_forward_returns_the_accepted_tokens_logprobs(return_logprobs):
    num_contexts, num_gens, width, vocab = 1, 2, 4, 32000
    logits = _logits(num_contexts + num_gens * width, vocab, seed=5)
    accepted = _accepted(num_contexts + num_gens, width, vocab, seed=5)
    num_accepted = torch.tensor([1, 4, 2], dtype=torch.int32, device="cuda")

    out = _forward_impl(logits, accepted, num_accepted, num_contexts, return_logprobs)

    if not return_logprobs:
        assert "new_tokens_logprobs" not in out and "new_tokens_logprob_ranks" not in out
        return
    want_values, want_ranks = _reference(logits, accepted, num_contexts)
    torch.testing.assert_close(out["new_tokens_logprobs"], want_values, atol=1e-4, rtol=0)
    assert torch.equal(out["new_tokens_logprob_ranks"].long(), want_ranks)


def test_skip_drafting_returns_the_sampled_tokens_logprobs():
    num_contexts, batch, vocab = 1, 3, 32000
    logits = _logits(batch, vocab, seed=7)
    worker = object.__new__(MTPEagleWorker)
    worker.guided_decoder = None
    worker._sample_tokens_for_batch = lambda logits, *args: logits.argmax(-1).to(torch.int32)
    out = worker.skip_drafting(
        None,
        None,
        None,
        logits,
        SimpleNamespace(num_seqs=batch, num_contexts=num_contexts, kv_cache_manager=None),
        SimpleNamespace(enable_penalty=False, return_logprobs=True),
        None,
    )
    tokens = logits.argmax(-1)
    want = torch.log_softmax(logits, dim=-1)[torch.arange(batch, device="cuda"), tokens]
    torch.testing.assert_close(out["new_tokens_logprobs"][:, 0], want, atol=1e-4, rtol=0)
    assert torch.equal(out["new_tokens_logprob_ranks"], torch.zeros_like(out["new_tokens"]))


DRAFT, SLOTS = 3, 8


def _sampler(monkeypatch, logprobs_unsupported=None):
    monkeypatch.setattr(sampler_ops, "get_draft_token_length", lambda request: DRAFT)
    args = TorchSampler.Args(
        max_seq_len=128,
        max_draft_len=DRAFT,
        max_num_sequences=SLOTS,
        max_beam_width=1,
        max_total_draft_tokens=DRAFT,
    )
    return SpecSampler(args, logprobs_unsupported=logprobs_unsupported)


def _request(slot, *, return_log_probs=True):
    request = LlmRequest(
        request_id=slot,
        seq_slot=slot,
        max_new_tokens=64,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=None,
        return_log_probs=return_log_probs,
        num_logprobs=0,
        logprobs_simple_format=return_log_probs,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    return request


def _step(requests, num_skip, lens, with_logprobs=True):
    rows = num_skip + len(requests)
    tokens = torch.arange(rows * (DRAFT + 1), dtype=torch.int32, device="cuda").view(rows, -1)
    outputs = {
        "new_tokens": tokens + 100,
        "new_tokens_lens": torch.tensor([1] * num_skip + lens, dtype=torch.int32, device="cuda"),
        "next_draft_tokens": tokens[:, :DRAFT] + 500,
        "next_new_tokens": tokens + 100,
        "native_uniform_verify": True,
    }
    if with_logprobs:
        outputs["new_tokens_logprobs"] = -(tokens.float() + 1) / 16
        outputs["new_tokens_logprob_ranks"] = tokens
    return outputs


def test_sample_async_copies_the_logprobs_that_update_requests_appends(monkeypatch):
    sampler = _sampler(monkeypatch)
    finished_context = _request(6)
    generation = [_request(1), _request(4, return_log_probs=False), _request(2)]
    requests = [finished_context] + generation
    # One context chunk ahead of them takes the first output row.
    scheduled = SimpleNamespace(
        context_requests_chunking=[SimpleNamespace()],
        context_requests_last_chunk=[finished_context],
        generation_requests=generation,
    )
    lens = [1, 4, 2, 3]
    outputs = _step(requests, num_skip=1, lens=lens)

    state = sampler.sample_async(scheduled, outputs, [])
    sampler.update_requests(state)

    host_logprobs = outputs["new_tokens_logprobs"][1:].cpu()
    for index, (request, n) in enumerate(zip(requests, lens)):
        added = request.get_tokens(0)[3:]
        assert added == outputs["new_tokens"][1 + index, :n].tolist()
        if request.py_return_log_probs:
            assert request.py_result.log_probs == [host_logprobs[index, :n].tolist()]
        else:
            assert request.py_result.log_probs is None


def test_sample_async_requires_the_workers_logprobs(monkeypatch):
    requests = [_request(1)]
    scheduled = SimpleNamespace(
        context_requests_chunking=[], context_requests_last_chunk=[], generation_requests=requests
    )
    with pytest.raises(RuntimeError) as excinfo:
        _sampler(monkeypatch).sample_async(
            scheduled, _step(requests, 0, [2], with_logprobs=False), []
        )
    assert str(excinfo.value) == LOGPROBS_NOT_RETURNED_MSG

    # A deploy that does not return logprobs reads none.
    sampler = _sampler(monkeypatch, logprobs_unsupported=LOGPROBS_DISABLED_MSG)
    state = sampler.sample_async(scheduled, _step(requests, 0, [2]), [])
    assert state.host.new_tokens_logprobs is None
    state.sampler_event.synchronize()
