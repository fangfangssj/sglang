"""Ascend Mamba2 regressions using Nemotron Super TP=8 rank-local shapes."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
)
class TestAscendNemotronMamba2(unittest.TestCase):
    def setUp(self):
        from sglang.kernels.ops.mamba.triton_ops import ssu_dispatch

        self.dispatch = ssu_dispatch
        self.addCleanup(
            setattr, ssu_dispatch, "_mamba_ssu_backend", ssu_dispatch._mamba_ssu_backend
        )
        self.generator = torch.Generator().manual_seed(32)

    def rand(self, *shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=self.generator) * 0.2).to(dtype).npu()

    def select_backend(self, name):
        self.dispatch.initialize_mamba_selective_state_update_backend(
            SimpleNamespace(
                mamba_backend=name,
                device="npu",
                enable_mamba_cache_stochastic_rounding=False,
                mamba_cache_philox_rounds=0,
            )
        )
        return self.dispatch._mamba_ssu_backend

    def test_packed_ssd_cold_and_warm(self):
        from sglang.kernels.ops.mamba.triton_ops import mamba_chunk_scan_combined
        from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata

        heads, dim, state = 16, 64, 128
        bounds = torch.tensor([0, 59, 151, 197], dtype=torch.int32)
        total = int(bounds[-1])
        chunk_indices, chunk_offsets = (
            Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(bounds, 128, total)
        )
        inputs = (
            self.rand(1, total, heads, dim),
            self.rand(1, total, heads, dtype=torch.float32),
            -self.rand(heads, dtype=torch.float32).abs(),
            self.rand(1, total, 1, state),
            self.rand(1, total, 1, state),
            128,
        )
        options = dict(
            seq_idx=torch.repeat_interleave(
                torch.arange(3, dtype=torch.int32), bounds.diff()
            )[None].npu(),
            chunk_indices=chunk_indices.npu(),
            chunk_offsets=chunk_offsets.npu(),
            cu_seqlens=bounds.npu(),
            dt_softplus=True,
            return_varlen_states=True,
            return_track_states=True,
            track_seq_idx=torch.arange(3).npu(),
            track_end_locs=torch.tensor([21, 133, 170]).npu(),
            state_dtype=torch.float32,
        )

        def run(initial):
            out = torch.empty_like(inputs[0])
            _, final, tracked = mamba_chunk_scan_combined(
                *inputs, initial_states=initial, out=out, **options
            )
            return tuple(value.cpu() for value in (out, final, tracked))

        for warm in (False, True):
            with self.subTest(warm=warm):
                initial = (
                    self.rand(3, heads, dim, state, dtype=torch.float32)
                    if warm
                    else None
                )
                self.select_backend("triton")
                expected = run(initial)
                backend = self.select_backend("sgl_kernel_npu")
                backend.ssd_kernels = tuple(
                    Mock(wraps=op) for op in backend.ssd_kernels
                )
                actual = run(initial)
                self.assertEqual(
                    tuple(op.call_count for op in backend.ssd_kernels), (1, 1, 2)
                )
                torch.testing.assert_close(actual, expected, atol=5e-3, rtol=1e-2)

    def test_linear_ssu_verify_and_commit(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendHybridLinearAttnBackend,
            AscendMamba2AttnBackend,
        )

        batch, heads, dim, state, draft, history = 3, 16, 64, 128, 4, 3
        from_context = SimpleNamespace(topk=1, pad_slot_id=-1)
        channels = heads * dim + 2 * state
        slots = torch.tensor([3, 1, 2], dtype=torch.int32).npu()
        committed = (1, 2, draft)  # Mandatory target token plus 0, 1, or 3 drafts.
        steps = torch.tensor([0, 1, draft - 1], dtype=torch.int32).npu()
        before = self.rand(4, heads, dim, state, dtype=torch.float32)
        temporal = before.clone()
        snapshots = torch.empty((batch, draft, heads, dim, state), device="npu")
        backend = self.select_backend("sgl_kernel_npu")
        backend._npu_kernel = Mock(wraps=backend._npu_kernel)
        x = self.rand(batch, draft, heads, dim)
        dt = self.rand(batch, draft, heads, 1, dtype=torch.float32).expand_as(x)
        a = -self.rand(heads, 1, 1, dtype=torch.float32).abs().expand(heads, dim, state)
        b = self.rand(batch, draft, 1, state)
        c = self.rand(batch, draft, 1, state)
        out = torch.empty_like(x)
        self.dispatch.selective_state_update(
            temporal,
            x,
            dt,
            a,
            b,
            c,
            dt_softplus=True,
            state_batch_indices=slots,
            out=out,
            disable_state_update=True,
            intermediate_states_buffer=snapshots,
            intermediate_state_indices=torch.arange(batch, dtype=torch.int32).npu(),
            cache_steps=draft,
        )
        backend._npu_kernel.assert_called_once()
        torch.testing.assert_close(temporal.cpu(), before.cpu(), atol=0, rtol=0)
        self.assertTrue(torch.isfinite(out.cpu()).all().item())

        conv = self.rand(4, history + draft - 1, channels)
        initial_conv = conv.cpu().clone()
        draft_input = self.rand(batch, draft, channels)
        AscendMamba2AttnBackend.verify_causal_conv(
            from_context,
            draft_input.flatten(0, 1),
            conv,
            self.rand(channels, history + 1),
            None,
            "silu",
            SimpleNamespace(
                mamba_cache_indices=slots,
                num_decodes=batch,
                draft_token_num=draft,
                query_start_loc=torch.arange(
                    0, (batch + 1) * draft, draft, dtype=torch.int32
                ).npu(),
            ),
        )
        cache = SimpleNamespace(
            conv=[conv[None]], temporal=temporal[None], intermediate_ssm=snapshots[None]
        )
        hybrid = SimpleNamespace(
            linear_attn_backend=SimpleNamespace(
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: cache
                )
            )
        )
        AscendHybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
            hybrid, steps, None, None, None, state_slots=SimpleNamespace(working=slots)
        )
        expected_state = before.cpu()
        expected_conv = initial_conv
        for row, (slot, length) in enumerate(zip(slots.cpu().tolist(), committed)):
            expected_state[slot] = snapshots[row, length - 1].cpu()
            sequence = torch.cat(
                (initial_conv[slot, -history:], draft_input[row, :length].cpu())
            )
            expected_conv[slot, -history:] = sequence[-history:]
        torch.testing.assert_close(temporal.cpu(), expected_state, atol=0, rtol=0)
        torch.testing.assert_close(
            conv.cpu()[:, -history:], expected_conv[:, -history:], atol=0, rtol=0
        )
