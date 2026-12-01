"""题目二 Fused MOE —— PyTorch 参考实现（严格按题面语义）与用例生成。

本文件只用于本地（CPU）验证算法语义，不参与提交。文件中包含：
  * routing / baseline           : 与题面给出的参考实现逐行对应的版本
  * baseline_fast                : 按专家分组的高效等价版本（fp32，用于大尺寸用例）
  * routing_kernel_mirror /
    kernel_mirror                : 严格模仿 problem2_solution.py 里 TileLang kernel 的
                                   三个阶段的索引与数值结构（routing → parts[m*topk+t] → reduce），
                                   用于确认 kernel 的"分块/展平/求和"方式没有语义偏差
  * CASES                        : 题面 12 个评测用例
  * make_case                    : 随机用例生成（含会改变专家选择结果的 bias）
"""

import torch
import torch.nn.functional as F

FP16 = torch.float16
BF16 = torch.bfloat16

# 题面评测用例：(M, E, K, N, topk, dtype)
CASES = [
    (1, 32, 16, 8, 6, FP16),
    (3, 32, 17, 13, 6, BF16),
    (3, 32, 32, 16, 8, FP16),
    (9, 64, 32, 16, 8, BF16),
    (9, 64, 33, 17, 10, FP16),
    (17, 64, 64, 32, 10, BF16),
    (1, 64, 4096, 1024, 8, FP16),
    (16, 128, 4096, 1024, 8, BF16),
    (8, 256, 2048, 512, 6, FP16),
    (64, 256, 2048, 1024, 6, BF16),
    (16, 256, 4096, 1024, 10, FP16),
    (256, 256, 2048, 512, 10, BF16),
]

TOL = {FP16: (1e-2, 2e-2), BF16: (2e-2, 3e-2)}
N_GROUPS = 8
TOPK_GROUPS = 4
SCALE = 1.0


# ---------------------------------------------------------------------------
# 题面参考实现
# ---------------------------------------------------------------------------
def routing(router_logits, routing_bias, topk, n_groups, topk_groups, scale):
    M, E = router_logits.shape
    scores = torch.sigmoid(router_logits)
    choice_scores = scores + routing_bias.view(1, E)
    grouped = choice_scores.view(M, n_groups, E // n_groups)
    group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
    selected_groups = group_scores.topk(topk_groups, dim=-1).indices
    mask = torch.zeros((M, n_groups), device=scores.device, dtype=torch.bool)
    mask.scatter_(1, selected_groups, True)
    expert_mask = mask[:, :, None].expand(M, n_groups, E // n_groups).reshape(M, E)
    ids = choice_scores.masked_fill(~expert_mask, float("-inf")).topk(topk, dim=-1).indices
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * scale
    return ids, weights


def baseline(x, w1, w2, router_logits, routing_bias, out, topk, n_groups, topk_groups, scale):
    """题面给定的 baseline（逐 token / 逐专家 Python 循环，FP32 累加）。"""
    ids, weights = routing(router_logits, routing_bias, topk, n_groups, topk_groups, scale)
    fp32 = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for m in range(x.shape[0]):
        for t in range(topk):
            e = int(ids[m, t])
            hidden = x[m].float() @ w1[e].float().T
            gate, up = hidden.chunk(2, dim=-1)
            activated = F.silu(gate) * up
            expert_out = activated @ w2[e].float().T
            fp32[m] += weights[m, t].float() * expert_out
    out.copy_(fp32.to(x.dtype))
    return out


def baseline_fast(x, w1, w2, router_logits, routing_bias, out, topk, n_groups, topk_groups, scale):
    """等价但高效的版本：按专家分组做批量 GEMM（fp32），用于大尺寸用例。"""
    ids, weights = routing(router_logits, routing_bias, topk, n_groups, topk_groups, scale)
    M, K = x.shape
    E = w1.shape[0]
    N = w2.shape[2]
    xf = x.float()
    w1f = w1.float()
    w2f = w2.float()

    ms = torch.arange(M, device=x.device).unsqueeze(1).expand(M, topk).reshape(-1)
    es = ids.reshape(-1)
    ws = weights.reshape(-1)
    acc = torch.zeros((M, K), dtype=torch.float32, device=x.device)
    for e in range(E):
        sel = (es == e).nonzero(as_tuple=False).reshape(-1)
        if sel.numel() == 0:
            continue
        rows = ms[sel]
        ww = ws[sel]
        h = xf[rows] @ w1f[e].T                      # [n_e, 2N]
        a = F.silu(h[:, :N]) * h[:, N:]
        o = a @ w2f[e].T                             # [n_e, K]
        acc.index_add_(0, rows, ww.unsqueeze(1) * o)
    out.copy_(acc.to(x.dtype))
    return out


# ---------------------------------------------------------------------------
# kernel 结构镜像：模仿 TileLang 实现的三阶段（routing → parts → reduce）
# ---------------------------------------------------------------------------
def routing_kernel_mirror(router_logits, routing_bias, topk, n_groups, topk_groups, scale):
    """逐 token 串行：组内 top2 -> 选 topk_groups 组 -> 在选中组内选 topk 专家。

    argmax 取首个最大值，与 kernel 中 `>` 严格比较（保留先出现者）一致。
    """
    M, E = router_logits.shape
    GS = E // n_groups
    scores = torch.sigmoid(router_logits)
    ch = scores + routing_bias.view(1, E)

    # 组内 top1 / top2（与 kernel 的串行比较逻辑等价）
    m1 = torch.full((M, n_groups), float("-inf"), dtype=torch.float32)
    m2 = torch.full((M, n_groups), float("-inf"), dtype=torch.float32)
    gidx = torch.arange(n_groups) * GS
    for j in range(GS):
        v = ch[:, gidx + j]
        new1 = torch.maximum(m1, v)
        new2 = torch.maximum(m2, torch.minimum(m1, v))
        m1, m2 = new1, new2
    gsc = m1 + m2

    rows = torch.arange(M)
    gwork = gsc.clone()
    elig_g = torch.zeros((M, n_groups), dtype=torch.bool)
    for _ in range(topk_groups):
        bi = gwork.argmax(dim=1)
        elig_g[rows, bi] = True
        gwork[rows, bi] = float("-inf")
    elig = elig_g.repeat_interleave(GS, dim=1)      # [M, E]

    chwork = torch.where(elig, ch, torch.full_like(ch, float("-inf")))
    picked = []
    for _ in range(topk):
        bi = chwork.argmax(dim=1)
        picked.append(bi)
        chwork[rows, bi] = float("-inf")
    ids = torch.stack(picked, dim=1)

    w = scores.gather(1, ids)
    w = w / w.sum(dim=1, keepdim=True) * scale
    return ids.to(torch.int32), w


def kernel_mirror(x, w1, w2, router_logits, routing_bias, out, topk, n_groups, topk_groups, scale):
    """镜像 problem2_solution.py：blk = m*topk + t 写 parts[blk]，最后按 t 求和+转 dtype。"""
    ids, w = routing_kernel_mirror(router_logits, routing_bias, topk, n_groups, topk_groups, scale)
    M, K = x.shape
    E, N2, _ = w1.shape
    N = w2.shape[2]
    assert N2 == 2 * N

    xf = x.float()
    w1f = w1.float()
    w2f = w2.float()
    parts = torch.zeros((M * topk, K), dtype=torch.float32)
    for m in range(M):
        for t in range(topk):
            e = int(ids[m, t])
            hidden = xf[m] @ w1f[e].T
            gate, up = hidden[:N], hidden[N:]
            act = F.silu(gate) * up
            parts[m * topk + t] = float(w[m, t]) * (act @ w2f[e].T)
    acc = parts.reshape(M, topk, K).sum(dim=1)
    out.copy_(acc.to(x.dtype))
    return out


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def make_case(M, E, K, N, topk, dtype, n_groups=N_GROUPS, topk_groups=TOPK_GROUPS,
              scale=SCALE, seed=0, device="cpu", bias_strength=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(M, K, generator=g) * 0.5).to(dtype)
    w1 = (torch.randn(E, 2 * N, K, generator=g) * (K ** -0.5)).to(dtype)
    w2 = (torch.randn(E, K, N, generator=g) * (N ** -0.5)).to(dtype)
    router_logits = torch.randn(M, E, generator=g) * 1.5
    routing_bias = torch.randn(E, generator=g) * bias_strength
    out = torch.zeros(M, K, dtype=dtype)
    return dict(x=x.to(device), w1=w1.to(device), w2=w2.to(device),
                router_logits=router_logits.to(device), routing_bias=routing_bias.to(device),
                out=out.to(device), topk=topk, n_groups=n_groups,
                topk_groups=topk_groups, scale=scale)


def max_err(actual, ref):
    """返回 (是否满足容差, 最大绝对误差, 最大容忍误差)。"""
    rtol, atol = TOL[ref.dtype]
    a = actual.float()
    r = ref.float()
    err = (a - r).abs()
    lim = atol + rtol * r.abs()
    return bool((err <= lim).all().item()), float(err.max().item()), float((err - lim).max().item())


if __name__ == "__main__":
    import time

    # 自检：baseline 与 baseline_fast 在小用例上一致
    c = make_case(9, 64, 33, 17, 10, FP16, seed=1)
    o1 = baseline(c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"],
                  torch.zeros_like(c["out"]), c["topk"], c["n_groups"], c["topk_groups"], c["scale"])
    o2 = baseline_fast(c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"],
                       torch.zeros_like(c["out"]), c["topk"], c["n_groups"], c["topk_groups"], c["scale"])
    print("baseline vs baseline_fast:", max_err(o1, o2))

    o3 = kernel_mirror(c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"],
                       torch.zeros_like(c["out"]), c["topk"], c["n_groups"], c["topk_groups"], c["scale"])
    print("baseline vs kernel_mirror:", max_err(o1, o3))

    t0 = time.time()
    c = make_case(256, 256, 2048, 512, 10, BF16, seed=2)
    o4 = baseline_fast(c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"],
                       torch.zeros_like(c["out"]), c["topk"], c["n_groups"], c["topk_groups"], c["scale"])
    print("case12 baseline_fast time: %.2fs" % (time.time() - t0), "| sum abs:", float(o4.float().abs().sum()))
