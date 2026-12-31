"""BF16 ERNIE 5.5 Flash on Ascend: compressed HCA and full-context sparse MLA."""

from contextlib import contextmanager
from dataclasses import replace

import torch
from sgl_kernel_npu.operators.attention import (
    append_window_to_topk,
    sparse_mla_with_sink,
)

from sglang.srt.hardware_backend.npu.attention.ascend_backend import ForwardMetadata
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)


class ErnieMlaAscendBackend(AttentionBackend):
    prefill_attention_backend_str = decode_attention_backend_str = "ascend"
    is_draft_worker = False

    def __init__(self, pool, req_pool, window):
        self.token_to_kv_pool = pool
        self.req_to_token_pool = req_pool
        self.indexer_window = window

    def uses_dcp_partial_attention(self, forward_batch):
        return False

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_idle():
            return
        # Learnable sinks and the output gate are sharded by head, not token.
        forward_batch.npu_dsa_token_shard_plan = None
        kv_lens = forward_batch.seq_lens.to(torch.int32)
        if forward_batch.forward_mode.is_decode():
            q_ends = torch.arange(
                1, kv_lens.numel() + 1, dtype=torch.int32, device=kv_lens.device
            )
        elif forward_batch.forward_mode.is_extend() and forward_batch.spec_info is None:
            q_ends = forward_batch.extend_seq_lens.cumsum(0, dtype=torch.int32)
        else:
            raise NotImplementedError(
                "ERNIE Ascend MLA supports eager prefill and decode"
            )
        page = self.token_to_kv_pool.page_size
        slots = self.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices, ::page
        ]
        self.forward_metadata = ForwardMetadata(
            block_tables=(slots // page).to(torch.int32),
            seq_lens=kv_lens,
            actual_seq_lengths_q=q_ends,
        )
        self.row_lengths = forward_batch.positions.to(torch.int32) + 1
        self.logical_offsets = torch.zeros_like(self.row_lengths)

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        q_rope,
        k_rope,
        topk_indices,
        sinks,
    ):
        pool = self.token_to_kv_pool
        if save_kv_cache:
            pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, k_rope)
        key, key_rope = pool.get_kv_buffer(layer.layer_id)
        meta = self.forward_metadata
        # Keep prefix and window request-local. Only sparse MLA translates pages.
        indices, lengths = append_window_to_topk(
            topk_indices,
            self.row_lengths,
            meta.block_tables,
            window=self.indexer_window,
            page_size=pool.page_size,
            alignment=128,
            ragged_offsets=self.logical_offsets,
        )
        return sparse_mla_with_sink(
            q,
            key,
            q_rope,
            key_rope,
            indices,
            lengths,
            sinks,
            layer.scaling,
            actual_seq_lengths_query=meta.actual_seq_lengths_q,
            actual_seq_lengths_kv=meta.seq_lens,
            block_table=meta.block_tables,
        )

    forward_decode = forward_extend


class ErnieAscendBackend(DeepseekV4AscendAttnBackend):
    def __init__(self, runner):
        super().__init__(runner)
        self.mla_attn_backend = ErnieMlaAscendBackend(
            runner.token_to_kv_pool.mla_kv_pool,
            runner.req_to_token_pool,
            runner.model_config.hf_config.sliding_window,
        )

    def init_forward_metadata(self, forward_batch):
        super().init_forward_metadata(forward_batch)
        self.mla_attn_backend.init_forward_metadata(forward_batch)

    @contextmanager
    def mla_layer_context(self):
        with forward_context(
            replace(get_forward_context(), attn_backend=self.mla_attn_backend)
        ):
            yield
