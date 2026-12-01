"""校验 GPU 并行选择逻辑的 CPU 镜像与已验证串行算法逐元素一致。

``problem1_algorithm_parallel_cpu.run_kernel_parallel_cpu`` 复刻 TileLang kernel 的
并行选 top-k（跨步分块 + 单线程归约候选，同分取最小 raw 索引）。由于该选择规则与
``torch.argmax``（取首个最大值）等价，其输出应与
``problem1_algorithm_cpu.run_kernel_cpu`` **逐元素相同**（不仅是集合相同）。

覆盖：多种 block 大小（含 block > L、block 不整除 L）、同分、非零起点、行间额外步长、
PAGED/RAGGED、page_size 1 与 >1、L=0。
"""
import torch

from problem1_algorithm_cpu import run_kernel_cpu
from problem1_algorithm_parallel_cpu import run_kernel_parallel_cpu
from problem1_verify import make_case, check_correctness


def run_one(name, B, S, topk, mode, page_size, extra_stride=0, tie=False, seed=0,
            blocks=(32, 64, 128, 256, 1024)):
    scores, lengths, page_table, offsets, row_starts = make_case(
        B, S, topk, mode, page_size, extra_stride=extra_stride, tie=tie, seed=seed)
    out_serial = torch.full((B, topk), -1, dtype=torch.int32)
    run_kernel_cpu(scores, lengths, page_table, offsets, row_starts, out_serial,
                   topk, page_size, mode)

    all_ok = True
    for block in blocks:
        out_par = torch.full((B, topk), -1, dtype=torch.int32)
        run_kernel_parallel_cpu(scores, lengths, page_table, offsets, row_starts, out_par,
                                topk, page_size, mode, block=block)
        ok_correct, msg = check_correctness(out_par, scores, lengths, page_table, offsets,
                                            row_starts, topk, page_size, mode)
        ok_exact = torch.equal(out_serial, out_par)
        status = "PASS" if (ok_correct and ok_exact) else "FAIL"
        if not (ok_correct and ok_exact):
            all_ok = False
            print(f"[{status}] {name} block={block}: correct={ok_correct} exact={ok_exact}")
            if not ok_correct:
                print("   ", msg)
            if not ok_exact:
                print("   serial  :", out_serial.tolist())
                print("   parallel:", out_par.tolist())
    if all_ok:
        print(f"[PASS] {name}: B={B} S={S} topk={topk} mode={'PAGED' if mode==0 else 'RAGGED'} "
              f"page_size={page_size} stride_extra={extra_stride} tie={tie} "
              f"(blocks={list(blocks)})")
    return all_ok


def main():
    all_ok = True
    seed = 1
    # 官方样例，逐块大小校验
    s = torch.tensor([[0.1, 0.9, 0.8, 0.2]], dtype=torch.float32)
    L = torch.tensor([4], dtype=torch.int32); rs = torch.tensor([0], dtype=torch.int32)
    pt = torch.tensor([[10, 20]], dtype=torch.int32); ofs = torch.tensor([100], dtype=torch.int32)
    for mode in (0, 1):
        for block in (1, 2, 3, 4, 5, 8, 16, 32, 256):
            a = torch.full((1, 2), -1, dtype=torch.int32)
            b = torch.full((1, 2), -1, dtype=torch.int32)
            run_kernel_cpu(s, L, pt, ofs, rs, a, 2, 2, mode)
            run_kernel_parallel_cpu(s, L, pt, ofs, rs, b, 2, 2, mode, block=block)
            assert torch.equal(a, b), (mode, block, a.tolist(), b.tolist())
    print("[PASS] official sample: parallel == serial for all block sizes")

    # 大量随机小用例
    for _ in range(200):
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

    # 中尺寸，跨越 topk 阈值
    for seed2 in range(8):
        B = int(torch.randint(1, 5, (1,)).item())
        S = 1100
        all_ok &= run_one(f"mid#{seed2}", B, S, 512, seed2 % 2, [1, 2, 64][seed2 % 3],
                          extra_stride=seed2 % 3, tie=(seed2 % 2 == 0), seed=1000 + seed2)

    # 大尺寸 topk=2048
    all_ok &= run_one("large#0", B=2, S=5000, topk=2048, mode=0, page_size=64, seed=2000)
    all_ok &= run_one("large#1", B=1, S=5000, topk=2048, mode=1, page_size=1, tie=True, seed=2001)

    # block 与 L 的边界关系：block > L、block 整除/不整除 L
    scores, lengths, pt, ofs, rs = make_case(3, 40, 8, 0, 2, seed=3000)
    lengths[0] = 1; lengths[1] = 0; lengths[2] = 7
    out_s = torch.full((3, 8), -1, dtype=torch.int32)
    run_kernel_cpu(scores, lengths, pt, ofs, rs, out_s, 8, 2, 0)
    for block in (1, 2, 3, 5, 7, 8, 9, 16, 64, 257):
        out_p = torch.full((3, 8), -1, dtype=torch.int32)
        run_kernel_parallel_cpu(scores, lengths, pt, ofs, rs, out_p, 8, 2, 0, block=block)
        assert torch.equal(out_s, out_p), (block, out_s.tolist(), out_p.tolist())
    print("[PASS] block/L boundary cases: parallel == serial")

    print()
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
