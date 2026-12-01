"""题目一 Indexer TopK Transform —— PyTorch 参考实现（题目给出的 baseline 语义）。

用于在 CPU 上作为正确性基准。结果按集合校验：同分边界允许任选成员，
因此与待测实现比较时使用集合相等 + 长度校验，而非逐元素相等。
"""
import torch


def baseline(scores, lengths, page_table, offsets, row_starts, out, topk, page_size, mode):
    out.fill_(-1)
    B = scores.shape[0]
    for b in range(B):
        L, start = int(lengths[b]), int(row_starts[b])
        k = min(topk, L)
        if k == 0:
            continue
        if L <= topk:
            raw = torch.arange(L, device=scores.device, dtype=torch.int32)
        else:
            raw = torch.topk(scores[b, start:start + L], topk, sorted=False).indices.to(torch.int32)
        if mode == 0:
            transformed = page_table[b, raw // page_size] * page_size + raw % page_size
        else:
            transformed = raw + offsets[b]
        out[b, :k] = transformed[:k]
    return out
