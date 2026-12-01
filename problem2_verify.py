"""题目二 Fused MOE —— 正确性验证（CPU，纯 PyTorch）。

本地没有 MUSA 设备，无法真正执行 TileLang kernel；这里验证两件事：
  1) problem2_solution.py 的 **算法/索引结构** 是否正确：
     用 problem2_reference.kernel_mirror（与 kernel 三个阶段逐行对应的纯 torch 镜像）
     对照题面 baseline。
  2) routing 的选择语义是否与题面一致（选择的专家集合、归一化权重）。

覆盖：题面 12 个用例（全部形状/精度）+ 随机小用例（不同 n_groups/topk_groups/topk、
非 tile 整数倍维度、会改变选择的 bias、bias=0）。

运行：python problem2_verify.py
"""
import torch

from problem2_reference import (CASES, N_GROUPS, TOPK_GROUPS, SCALE, max_err,
                                baseline, baseline_fast, kernel_mirror,
                                routing, routing_kernel_mirror, make_case)


def check_routing(rl, bias, topk, n_groups, topk_groups, scale):
    """比较 kernel 镜像的 routing 与题面 routing：集合一致性 + 权重误差。"""
    ids_a, w_a = routing_kernel_mirror(rl, bias, topk, n_groups, topk_groups, scale)
    ids_b, w_b = routing(rl, bias, topk, n_groups, topk_groups, scale)
    sa = [sorted(r) for r in ids_a.tolist()]
    sb = [sorted(r) for r in ids_b.tolist()]
    if sa != sb:
        return False, f"selected expert sets differ\n  mirror={sa}\n  ref   ={sb}"
    err = (w_a - w_b).abs().max().item()
    if err > 1e-6:
        return False, f"weight max err {err:.3e}"
    return True, "ok"


def run_case(tag, c, ref_fn):
    ok, emax, _ = max_err(ref_fn(c), c["out"])
    rok, rmsg = check_routing(c["router_logits"], c["routing_bias"], c["topk"],
                              c["n_groups"], c["topk_groups"], c["scale"])
    # 至少有一个专家被选中的 token 应产生非零输出
    nonzero = bool((c["out"].float().abs().sum().item() > 0))
    good = ok and rok and nonzero
    print(f"[{'PASS' if good else 'FAIL'}] {tag}  max_err={emax:.3e}  routing={rmsg}")
    return good


def main():
    all_ok = True

    print("=== 题面 12 个用例（对照 baseline_fast）===")
    for i, (M, E, K, N, topk, dtype) in enumerate(CASES):
        c = make_case(M, E, K, N, topk, dtype, seed=100 + i)
        def ref_fn(cc):
            return baseline_fast(cc["x"], cc["w1"], cc["w2"], cc["router_logits"],
                                 cc["routing_bias"], torch.zeros_like(cc["out"]),
                                 cc["topk"], cc["n_groups"], cc["topk_groups"], cc["scale"])
        out = kernel_mirror(c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"],
                            torch.zeros_like(c["out"]), c["topk"], c["n_groups"],
                            c["topk_groups"], c["scale"])
        c["out"] = out
        all_ok &= run_case(f"case{i + 1} M={M} E={E} K={K} N={N} topk={topk} {dtype}", c, ref_fn)

    print("\n=== 随机小用例（对照逐元素 baseline；含非 tile 尺寸 / 不同分组参数 / bias）===")
    import random
    g = random.Random(7)
    for t in range(24):
        M = g.randint(1, 5)
        E = g.choice([8, 16, 32, 64])
        ng = g.choice([1, 2, 4, 8])
        while E % ng != 0 or E // ng < 2:
            ng = ng // 2 if ng > 1 else 1
            if ng == 1:
                break
        tg = g.randint(1, ng)
        topk = g.randint(1, tg * (E // ng))
        K = g.randint(1, 40)
        N = g.randint(1, 24)
        dtype = torch.float16 if t % 2 == 0 else torch.bfloat16
        bias_strength = g.choice([0.0, 0.5, 2.0])
        c = make_case(M, E, K, N, topk, dtype, n_groups=ng, topk_groups=tg,
                      bias_strength=bias_strength, seed=500 + t)

        def ref_fn(cc):
            return baseline(cc["x"], cc["w1"], cc["w2"], cc["router_logits"],
                            cc["routing_bias"], torch.zeros_like(cc["out"]),
                            cc["topk"], cc["n_groups"], cc["topk_groups"], cc["scale"])
        out = kernel_mirror(c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"],
                            torch.zeros_like(c["out"]), c["topk"], c["n_groups"],
                            c["topk_groups"], c["scale"])
        c["out"] = out
        all_ok &= run_case(
            f"rand{t} M={M} E={E} K={K} N={N} topk={topk} ng={ng} tg={tg} "
            f"{str(dtype).split('.')[-1]} bias={bias_strength}", c, ref_fn)

    print("\nALL PASS" if all_ok else "\nSOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
