"""题目一 Indexer TopK Transform —— GPU kernel 选择逻辑的 CPU 镜像。

本文件用纯 PyTorch(CPU) 复刻 ``problem1_solution.py`` 中 TileLang kernel 的
**并行选 top-k** 行为，用于在无 MUSA 硬件时验证 kernel 的选择逻辑与已通过校验的
``problem1_algorithm_cpu`` 逐元素一致（同分均取最小 raw 索引）。

GPU kernel 的每一轮选择（对应 TileLang 中一个 block 的 BLOCK 个线程）：
  1. 将窗口 [0, L) 按跨步 BLOCK 分给 BLOCK 条“线程”：线程 t 负责位置
     ``t, t+BLOCK, t+2*BLOCK, ...``；
  2. 每条线程在自己负责的位置中选出局部最优：分数最大；同分取最小 raw 索引；
  3. 单线程（t==0）归约 BLOCK 个局部候选，得到全局最优：分数最大；同分取最小
     raw 索引；
  4. 在临时缓冲中将该位置标记为 -inf（已选），避免重复；
  5. 重复 topk 轮。

由于“全局最大分数 + 同分最小索引”与 ``torch.argmax``（取首个出现的最大值）完全
等价，本模型的输出应与 ``problem1_algorithm_cpu.run_kernel_cpu`` **逐元素相同**
（不只是集合相同）。
"""
import torch


def _select_topk_indices_parallel(window: torch.Tensor, L: int, topk: int,
                                  block: int = 256) -> torch.Tensor:
    """复刻 GPU kernel 的并行选择，返回 raw 索引（int32），同分取最小索引。"""
    if L <= topk:
        return torch.arange(L, dtype=torch.int32)
    tmp = window[:L].clone().tolist()  # 标记已选用 -inf
    raw = torch.empty(topk, dtype=torch.int32)
    neg_inf = float('-inf')
    for r in range(topk):
        # 每条线程的局部最优
        best_val = [neg_inf] * block
        best_idx = [L] * block  # sentinel
        for t in range(block):
            i = t
            while i < L:
                v = tmp[i]
                if v > best_val[t] or (v == best_val[t] and i < best_idx[t]):
                    best_val[t] = v
                    best_idx[t] = i
                i += block
        # 单线程归约 BLOCK 个候选
        gv, gi = neg_inf, L
        for t in range(block):
            if best_val[t] > gv or (best_val[t] == gv and best_idx[t] < gi):
                gv = best_val[t]
                gi = best_idx[t]
        raw[r] = gi
        tmp[gi] = neg_inf
    return raw


def run_kernel_parallel_cpu(scores, lengths, page_table, offsets, row_starts, out,
                            topk: int, page_size: int, mode: int, block: int = 256):
    B = scores.shape[0]
    out.fill_(-1)
    for b in range(B):
        L = int(lengths[b])
        start = int(row_starts[b])
        k = min(topk, L)
        if k == 0:
            continue
        window = scores[b, start:start + L]
        raw = _select_topk_indices_parallel(window, L, topk, block=block)[:k]
        if mode == 0:
            transformed = page_table[b, raw // page_size] * page_size + raw % page_size
        else:
            transformed = raw + offsets[b]
        out[b, :k] = transformed
    return out
