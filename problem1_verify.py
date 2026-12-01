"""题目一 Indexer TopK Transform —— 正确性验证脚本。

在 CPU 上对比：
  - problem1_algorithm_cpu.run_kernel_cpu  （与 TileLang 提交版同逻辑的纯 PyTorch 实现）
  - problem1_reference.baseline            （题目给出的参考语义）

校验规则（按题目“集合校验”要求，而非逐元素相等）：
  1. 每行非 -1 元素个数 == min(topk, L)，其余全为 -1；
  2. 非 -1 元素无重复；
  3. 每个输出值都能反推到合法 raw（PAGED 经页表、RAGGED 经偏移），且转换一致；
  4. 选中 raw 对应的分数多重集 与参考实现选中的分数多重集 一致（同分任选不影响分数多重集）；
  5. 不漏选分数严格高于第 k 大的成员。

覆盖边界：L=0 / 0<L<=topk / L>topk / 同分 / PAGED / RAGGED / 非零起点 / 行间额外步长 / page_size=1 与 >1。
"""
import torch

from problem1_reference import baseline
from problem1_algorithm_cpu import run_kernel_cpu


def check_correctness(out_alg, scores, lengths, page_table, offsets, row_starts,
                      topk, page_size, mode):
    """严格校验 algorithm 输出的语义正确性。返回 (ok, msg)。"""
    B = scores.shape[0]
    if out_alg.shape != (B, topk):
        return False, f"shape mismatch: {out_alg.shape} != {(B, topk)}"
    if out_alg.dtype != torch.int32:
        return False, f"dtype mismatch: {out_alg.dtype}"

    for b in range(B):
        L = int(lengths[b]); start = int(row_starts[b])
        k = min(topk, L)
        row = out_alg[b]
        vals = row.tolist()

        # (1)(2) 非 -1 个数与重复性
        non_neg = [v for v in vals if v != -1]
        if len(non_neg) != k:
            return False, f"b={b}: non(-1) count {len(non_neg)} != k={k} (L={L})"
        if len(set(non_neg)) != len(non_neg):
            return False, f"b={b}: duplicated non(-1) values {non_neg}"
        # -1 必须是后缀之外的全部剩余位置（顺序不限，但非-1恰为k个即已保证其余为-1）
        if any(v == -1 for v in non_neg):
            return False, f"b={b}: -1 leaked into valid region"

        # 建立 raw -> converted 映射以反推（PAGED）
        window = scores[b, start:start + L]
        converted_to_raw = {}
        for raw in range(L):
            if mode == 0:
                c = int(page_table[b, raw // page_size]) * page_size + (raw % page_size)
            else:
                c = raw + int(offsets[b])
            converted_to_raw[c] = raw  # 题设页号不重复 => 映射唯一

        chosen_raw = []
        for v in non_neg:
            if v not in converted_to_raw:
                return False, f"b={b}: out value {v} cannot map back to a valid raw"
            chosen_raw.append(converted_to_raw[v])

        # (3) 转换一致：对每个选中 raw 重新计算应等于 out 值
        for raw, v in zip(chosen_raw, non_neg):
            if mode == 0:
                expect = int(page_table[b, raw // page_size]) * page_size + (raw % page_size)
            else:
                expect = raw + int(offsets[b])
            if expect != v:
                return False, f"b={b}: raw={raw} converted expect {expect}, got {v}"

        # (4) 分数多重集与“第 k 大”校验
        chosen_scores = [float(window[r]) for r in chosen_raw]
        if L > 0:
            kth = float(torch.kthvalue(window, k).values) if k == L else float(torch.topk(window, k).values.min())
            # 等价：第 k 大的值
            sorted_desc = torch.sort(window, descending=True).values
            kth = float(sorted_desc[k - 1])
            # 选中的每个分数 >= 第 k 大
            if any(s < kth - 1e-6 for s in chosen_scores):
                return False, f"b={b}: chosen score < kth({kth})"
            # 严格大于第 k 大的成员数 必须全部被选中
            n_strict_gt = int((window > kth + 1e-6).sum())
            if n_strict_gt > k:
                return False, f"b={b}: more than k strict-gt members (data issue)"
            chosen_strict_gt = sum(1 for s in chosen_scores if s > kth + 1e-6)
            if chosen_strict_gt != n_strict_gt:
                return False, f"b={b}: missed strict-gt members ({chosen_strict_gt}/{n_strict_gt})"
        else:
            if len(chosen_scores) != 0:
                return False, f"b={b}: L=0 but got valid outputs"

    return True, "ok"


def compare_score_multiset(out_alg, out_ref, scores, lengths, page_table, offsets, row_starts,
                           topk, page_size, mode):
    """对比 algorithm 与 reference 选中的分数多重集是否一致（同分允许不同索引）。"""
    B = scores.shape[0]
    for b in range(B):
        L = int(lengths[b]); start = int(row_starts[b]); k = min(topk, L)
        window = scores[b, start:start + L]

        def chosen_scores_of(row):
            out = []
            for v in row.tolist():
                if v == -1:
                    continue
                if mode == 0:
                    raw = None
                    for r in range(L):
                        c = int(page_table[b, r // page_size]) * page_size + (r % page_size)
                        if c == v:
                            raw = r; break
                else:
                    raw = v - int(offsets[b])
                if raw is None or raw < 0 or raw >= L:
                    return None
                out.append(float(window[raw]))
            return out

        a = chosen_scores_of(out_alg[b]); r = chosen_scores_of(out_ref[b])
        if a is None or r is None:
            return False, f"b={b}: failed to map output back to raw"
        if sorted(a) != sorted(r):
            return False, (f"b={b}: score multiset mismatch\n"
                           f"  alg={sorted(a)}\n  ref={sorted(r)}")
    return True, "ok"


def make_case(B, S, topk, mode, page_size, extra_stride=0, tie=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    if extra_stride > 0:
        storage = torch.randn(B, S + extra_stride, generator=g, dtype=torch.float32)
        scores = storage[:, :S]  # 非连续视图：stride(0) = S + extra_stride
    else:
        scores = torch.randn(B, S, generator=g, dtype=torch.float32)
    if tie:
        # 制造同分：把部分元素设成相同值
        for b in range(B):
            n = scores[b, :min(S, 20)].numel()
            if n >= 4:
                scores[b, 0:4] = scores[b, 0]
    lengths = torch.randint(0, S + 1, (B,), generator=g, dtype=torch.int32)
    row_starts = torch.zeros(B, dtype=torch.int32)
    for b in range(B):
        # 保证 start + lengths[b] <= S
        max_start = S - int(lengths[b])
        row_starts[b] = torch.randint(0, max_start + 1, (1,), generator=g).item() if max_start >= 0 else 0
    maxL = int(lengths.max().item())
    P = max(1, (maxL + page_size - 1) // page_size) + 2
    page_table = torch.zeros(B, P, dtype=torch.int32)
    for b in range(B):
        # 有效页号非负且不重复
        pages = torch.randperm(100000, generator=g)[:P].to(torch.int32)
        page_table[b] = pages
    offsets = torch.randint(0, 100000, (B,), generator=g, dtype=torch.int32)
    return scores, lengths, page_table, offsets, row_starts


def run_one(name, B, S, topk, mode, page_size, extra_stride=0, tie=False, seed=0):
    scores, lengths, page_table, offsets, row_starts = make_case(
        B, S, topk, mode, page_size, extra_stride=extra_stride, tie=tie, seed=seed)
    out_alg = torch.full((B, topk), -1, dtype=torch.int32)
    out_ref = torch.full((B, topk), -1, dtype=torch.int32)
    run_kernel_cpu(scores, lengths, page_table, offsets, row_starts, out_alg,
                   topk, page_size, mode)
    baseline(scores, lengths, page_table, offsets, row_starts, out_ref,
             topk, page_size, mode)

    ok1, msg1 = check_correctness(out_alg, scores, lengths, page_table, offsets, row_starts,
                                  topk, page_size, mode)
    ok2, msg2 = compare_score_multiset(out_alg, out_ref, scores, lengths, page_table, offsets,
                                       row_starts, topk, page_size, mode)
    status = "PASS" if (ok1 and ok2) else "FAIL"
    print(f"[{status}] {name}: B={B} S={S} topk={topk} mode={'PAGED' if mode==0 else 'RAGGED'} "
          f"page_size={page_size} stride_extra={extra_stride} tie={tie}")
    if not ok1:
        print(f"   correctness: {msg1}")
    if not ok2:
        print(f"   multiset:    {msg2}")
    return ok1 and ok2


def main():
    all_ok = True
    # 题目官方样例
    s = torch.tensor([[0.1, 0.9, 0.8, 0.2]], dtype=torch.float32)
    L = torch.tensor([4], dtype=torch.int32); rs = torch.tensor([0], dtype=torch.int32)
    out_a = torch.full((1, 2), -1, dtype=torch.int32); out_r = torch.full((1, 2), -1, dtype=torch.int32)
    pt = torch.tensor([[10, 20]], dtype=torch.int32); ofs = torch.tensor([100], dtype=torch.int32)
    run_kernel_cpu(s, L, pt, ofs, rs, out_a, 2, 2, 0)
    baseline(s, L, pt, ofs, rs, out_r, 2, 2, 0)
    ok_a, _ = check_correctness(out_a, s, L, pt, ofs, rs, 2, 2, 0)
    set_a = sorted(v for v in out_a[0].tolist() if v != -1)
    print(f"[{'PASS' if ok_a and set_a==[21,40] else 'FAIL'}] official sample PAGED: out={out_a[0].tolist()} (expect set {{21,40}})")
    all_ok = all_ok and ok_a and set_a == [21, 40]
    out_a2 = torch.full((1, 2), -1, dtype=torch.int32)
    run_kernel_cpu(s, L, pt, ofs, rs, out_a2, 2, 2, 1)
    ok_a2, _ = check_correctness(out_a2, s, L, pt, ofs, rs, 2, 2, 1)
    set_a2 = sorted(v for v in out_a2[0].tolist() if v != -1)
    print(f"[{'PASS' if ok_a2 and set_a2==[101,102] else 'FAIL'}] official sample RAGGED: out={out_a2[0].tolist()} (expect set {{101,102}})")
    all_ok = all_ok and ok_a2 and set_a2 == [101, 102]

    # 小尺寸边界：大量随机
    seed = 1
    for _ in range(300):
        B = int(torch.randint(1, 9, (1,)).item())
        S = int(torch.randint(1, 60, (1,)).item())
        topk = int(torch.randint(1, 9, (1,)).item())
        mode = int(torch.randint(0, 2, (1,)).item())
        page_size = int(torch.randint(1, 9, (1,)).item())
        extra = int(torch.randint(0, 5, (1,)).item())
        tie = bool(torch.randint(0, 2, (1,)).item())
        all_ok &= run_one(f"small#{seed}", B, S, topk, mode, page_size,
                          extra_stride=extra, tie=tie, seed=seed)
        seed += 1

    # 中等尺寸：topk=512, L 跨越阈值
    for seed in range(10):
        B = int(torch.randint(1, 5, (1,)).item())
        S = 1100
        all_ok &= run_one(f"mid#{seed}", B, S, 512, seed % 2, [1, 2, 64][seed % 3],
                          extra_stride=seed % 3, tie=(seed % 2 == 0), seed=1000 + seed)

    # 较大尺寸：topk=2048
    all_ok &= run_one("large#0", B=2, S=5000, topk=2048, mode=0, page_size=64, seed=2000)
    all_ok &= run_one("large#1", B=1, S=5000, topk=2048, mode=1, page_size=1, tie=True, seed=2001)

    # 含 L=0 的行
    all_ok &= run_one("zeroL", B=4, S=20, topk=4, mode=0, page_size=2, seed=3000)
    # 强制某行 L=0
    scores, lengths, pt, ofs, rs = make_case(3, 10, 3, 0, 2, seed=3001)
    lengths[1] = 0
    out_a = torch.full((3, 3), -1, dtype=torch.int32); out_r = torch.full((3, 3), -1, dtype=torch.int32)
    run_kernel_cpu(scores, lengths, pt, ofs, rs, out_a, 3, 2, 0)
    baseline(scores, lengths, pt, ofs, rs, out_r, 3, 2, 0)
    ok, msg = check_correctness(out_a, scores, lengths, pt, ofs, rs, 3, 2, 0)
    ok2, msg2 = compare_score_multiset(out_a, out_r, scores, lengths, pt, ofs, rs, 3, 2, 0)
    print(f"[{'PASS' if ok and ok2 else 'FAIL'}] forced L=0 row: row1={out_a[1].tolist()}")
    if not (ok and ok2):
        print("  ", msg, msg2)
    all_ok = all_ok and ok and ok2

    print()
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
