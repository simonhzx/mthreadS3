"""题目一 Indexer TopK Transform —— 与 TileLang kernel 同逻辑的纯 PyTorch(CPU) 实现。

用于在无 MUSA 硬件的环境下验证算法逻辑的正确性。
核心 top-k 采用“迭代选全局最大值”策略（与 TileLang 提交版中的选择逻辑一致）：
重复 topk 轮，每轮在未选元素中选出分数最大者，标记为已选，避免重复。

注意：
- 同分边界下，argmax 取第一个出现的最大值；题目允许任选同分成员，
  因此与参考实现比较时按集合校验，不要求逐元素一致。
- 严格大于第 k 大分数的成员一定不会被漏选（每轮都选当前全局最大）。
"""
import torch


def _select_topk_indices(window: torch.Tensor, L: int, topk: int) -> torch.Tensor:
    """在 window 的前 L 个元素中选出分数最大的 topk 个的 raw 索引（int32）。"""
    if L <= topk:
        return torch.arange(L, dtype=torch.int32)
    tmp = window[:L].clone()
    raw = torch.empty(topk, dtype=torch.int32)
    for t in range(topk):
        idx = int(torch.argmax(tmp))
        raw[t] = idx
        tmp[idx] = float('-inf')
    return raw


def run_kernel_cpu(scores, lengths, page_table, offsets, row_starts, out,
                   topk: int, page_size: int, mode: int):
    B = scores.shape[0]
    out.fill_(-1)
    for b in range(B):
        L = int(lengths[b])
        start = int(row_starts[b])
        k = min(topk, L)
        if k == 0:
            continue
        window = scores[b, start:start + L]          # PyTorch 自动处理非连续 stride
        raw = _select_topk_indices(window, L, topk)[:k]
        if mode == 0:
            transformed = page_table[b, raw // page_size] * page_size + raw % page_size
        else:
            transformed = raw + offsets[b]
        out[b, :k] = transformed
    return out
