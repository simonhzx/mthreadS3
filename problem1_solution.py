"""题目一 Indexer TopK Transform —— TileLang-MUSA 提交实现（v2）。

核心计算（top-k 选择 + PAGED/RAGGED 索引变换）全部在 TileLang kernel 内完成，
符合"核心计算须使用 TileLang-MUSA、禁止 muBLAS/muDNN/MUTLASS 直接完成核心计算"。
Python 侧仅做非核心辅助：输出缓冲置 -1、工作缓冲分配、构造一维连续 scores 视图。

================================================================================
v2 相对 v1 的关键修正（v1 提交被判 WA）
================================================================================
1) 编译入口：改用赛事文档明确建议的
       tilelang.compile(program, target="musa", execution_backend="cython")
   v1 用 @tilelang.jit 且未指定 target="musa"，很可能没有真正生成/运行 MUSA
   kernel，导致 out 维持 -1（每行非空数据都错 → WA）。
2) 复合条件：TileLang 前端不支持在 PrimExpr 上用 Python 的 and/or 做短路，
   v1 的 `v > best or (v == best and i < best)` 会出问题。v2 统一改用位运算
   `(a) | ((b) & (c))` 构造 TIR 布尔表达式。
3) 循环结构：所有循环改为 **编译期常量上界 + 运行期 if 守卫**，避免把
   T.Parallel 的迭代变量当作 T.serial 的动态起点这种不稳定写法。
4) 一维 scores 视图长度改为 (B-1)*stride0 + S（保证不越过底层 storage），
   用 torch.as_strided 构造 stride=1 的连续视图，兼容行间额外步长（用例 6/12）。
5) 共享内存合并为 **单个** (2, block) float32 缓冲（值 + 以 float 存放的索引，
   L<2^24 可精确表示），既简化代码也兼容"仅允许一个动态共享分配"的后端。

本地已用上游 tilelang 0.1.16 的 CPU lowering（target="c"）成功编译上述 kernel，
并检查生成的 C 源码，确认选择/同分打破/索引变换逻辑与已验证算法逐行一致；但
CPU 后端无法真正执行（缺 ABI），故运行时正确性仍以 XPUOJ 评测为准。


================================================================================
算法（与已通过 CPU 校验的实现逐行对应）
================================================================================
每个 block 处理一行 b（grid = B），block 内 block 条线程协作：

  L = lengths[b], start = row_starts[b], k = min(topk, L)
  * L == 0        : 不写，out 保持 -1（Python 侧已 fill）。
  * 0 < L <= topk : 直接选 raw = 0..L-1，写变换后的索引。
  * L > topk      : 窗口拷入工作缓冲 buf，迭代 topk 轮：
        gather: 线程 t 负责位置 {t, t+block, ...}，取局部最优
                （分数最大；同分取最小 raw 索引）→ 共享 sm[0,t]/sm[1,t]；
        reduce: 线程 0 归约 block 个候选得全局最优 gi；
        标记 buf[gi] = -inf，并把 gi 变换后写入 out[b, r]。

"同分取最小 raw 索引" 与 torch.argmax（取首个最大值）等价，与参考实现的分数
多重集严格一致；输出按集合校验、顺序不限。

================================================================================
本地无 MUSA：本文件无法在本机编译/运行。逻辑正确性已由以下纯 PyTorch 镜像验证：
  problem1_algorithm_cpu.py / problem1_algorithm_parallel_cpu.py /
  problem1_verify.py（313 用例集合校验）/ problem1_verify_parallel.py（逐元素一致）。
最终编译与性能验证须在 XPUOJ 评测机或模力方舟 MUSA 环境进行。
"""

import torch

try:
    import tilelang
    import tilelang.language as T
    _HAS_TILELANG = True
except Exception:  # 本地无 tilelang 时仍可被 import（仅在真正调用时报错）
    tilelang = None
    T = None
    _HAS_TILELANG = False

_BLOCK = 256  # 每 block 线程数

_kernel_cache: dict = {}
_buf_cache: dict = {}


def _build_program(B, P, N, M, K, stride0, S, page_size, mode, block):
    """构造特化的 @T.prim_func（所有形状/标量作为编译期常量烘焙进 TIR）。"""

    @T.prim_func
    def program(
        scores_flat: T.Tensor((N,), "float32"),
        lengths: T.Tensor((B,), "int32"),
        page_table: T.Tensor((B, P), "int32"),
        offsets: T.Tensor((B,), "int32"),
        row_starts: T.Tensor((B,), "int32"),
        buf: T.Tensor((M,), "float32"),
        out: T.Tensor((B, K), "int32"),
    ):
        with T.Kernel(B, threads=block) as b:
            # 单一共享缓冲：sm[0, t] 存局部最优分数，sm[1, t] 存对应 raw 索引
            # （以 float32 存放；L < 2^24 可精确表示，本题 L <= 65536）。
            sm = T.alloc_shared((2, block), "float32")
            lv = T.alloc_var("float32")   # 局部/全局最优分数
            li = T.alloc_var("int32")     # 局部/全局最优 raw 索引
            lif = T.alloc_var("float32")  # 归约阶段的索引（float 形式）

            Lv = lengths[b]
            start = row_starts[b]
            bssc = b * stride0 + start   # scores_flat 中该行窗口起点
            bsbuf = b * S                # buf 中该行窗口起点

            if Lv <= K:
                # 0 < L <= topk：选全部 raw=0..L-1；L=0 时整行保持 -1。
                for i in T.Parallel(K):
                    if i < Lv:
                        if mode == 0:
                            out[b, i] = page_table[b, i // page_size] * page_size + (i % page_size)
                        else:
                            out[b, i] = i + offsets[b]
            else:
                # L > topk：窗口拷入工作缓冲。
                for i in T.Parallel(S):
                    if i < Lv:
                        buf[bsbuf + i] = scores_flat[bssc + i]
                T.sync_threads()

                for r in T.serial(K):
                    # gather：线程 t 在跨步分块内找局部最优（同分取最小索引）。
                    for t in T.Parallel(block):
                        lv = -T.infinity("float32")
                        li = Lv
                        for j in T.serial(T.ceildiv(Lv, block)):
                            idx = j * block + t
                            if idx < Lv:
                                v = buf[bsbuf + idx]
                                if (v > lv) | ((v == lv) & (idx < li)):
                                    lv = v
                                    li = idx
                        sm[0, t] = lv
                        sm[1, t] = T.Cast("float32", li)
                    T.sync_threads()

                    # reduce：仅线程 0 归约 block 个候选（同分取最小索引）。
                    for t in T.Parallel(block):
                        if t == 0:
                            lv = -T.infinity("float32")
                            lif = T.Cast("float32", Lv)
                            for tt in T.serial(block):
                                if (sm[0, tt] > lv) | ((sm[0, tt] == lv) & (sm[1, tt] < lif)):
                                    lv = sm[0, tt]
                                    lif = sm[1, tt]
                            li = T.Cast("int32", lif)
                            if li < Lv:
                                buf[bsbuf + li] = -T.infinity("float32")
                                if mode == 0:
                                    out[b, r] = page_table[b, li // page_size] * page_size + (li % page_size)
                                else:
                                    out[b, r] = li + offsets[b]
                    T.sync_threads()

    return program


def _compile(program):
    """用赛事建议的入口编译到 MUSA；对 target/backend/pass_configs 做兼容回退。"""
    pcfg = None
    try:
        pcfg = {tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True}
    except Exception:
        pcfg = None

    attempts = []
    if pcfg is not None:
        attempts.append(dict(target="musa", execution_backend="cython", pass_configs=pcfg))
    attempts += [
        dict(target="musa", execution_backend="cython"),
        dict(target="musa"),
        dict(execution_backend="cython"),  # 让 tilelang 自动探测 musa
        dict(),
    ]
    last = None
    for kw in attempts:
        try:
            return tilelang.compile(program, **kw)
        except Exception as e:  # noqa
            last = e
    raise last


def run_kernel(scores, lengths, page_table, offsets, row_starts,
               out, topk: int, page_size: int, mode: int):
    """题目要求的接口：原地写入 out 并返回引用同一存储的 Tensor。"""
    if not _HAS_TILELANG:
        raise RuntimeError("未找到 tilelang（TileLang-MUSA）。请在 MUSA 评测环境运行。")

    # 每次调用必须覆盖 out 全部元素。
    out.fill_(-1)

    B = scores.shape[0]
    S = scores.shape[1]
    stride0 = scores.stride(0)

    # 与 scores 共享存储的一维连续视图（stride=1），长度取 (B-1)*stride0 + S，
    # 保证不越过底层 storage：
    #   scores_flat[b*stride0 + start + i] == scores[b, start + i]
    n_flat = (B - 1) * stride0 + S
    scores_flat = torch.as_strided(
        scores, (n_flat,), (1,), storage_offset=scores.storage_offset()
    )

    K = topk
    P = page_table.shape[1]
    N = n_flat
    buf_elems = B * S
    buf_key = (str(scores.device), buf_elems)
    buf = _buf_cache.get(buf_key)
    if buf is None:
        buf = torch.empty(buf_elems, dtype=torch.float32, device=scores.device)
        _buf_cache[buf_key] = buf
    M = buf.shape[0]

    key = (B, P, N, M, K, stride0, S, page_size, mode, _BLOCK)
    kernel = _kernel_cache.get(key)
    if kernel is None:
        kernel = _compile(_build_program(B, P, N, M, K, stride0, S, page_size, mode, _BLOCK))
        _kernel_cache[key] = kernel

    kernel(scores_flat, lengths, page_table, offsets, row_starts, buf, out)
    return out


# ---------------------------------------------------------------------------
# MUSA 环境下的自测（对照 PyTorch 参考实现，按集合校验）。本地无 MUSA 时跳过。
# 在 XPUOJ 评测时不会执行本段；在你自己的 MUSA 机器上可直接 `python problem1_solution.py`。
# ---------------------------------------------------------------------------
def _self_test():
    import random
    dev = "musa"

    def baseline(scores, lengths, page_table, offsets, row_starts, out, topk, page_size, mode):
        out.fill_(-1)
        for b in range(scores.shape[0]):
            L, start = int(lengths[b]), int(row_starts[b])
            k = min(topk, L)
            if k == 0:
                continue
            raw = (torch.arange(L, device=scores.device, dtype=torch.int32) if L <= topk else
                   torch.topk(scores[b, start:start + L], topk, sorted=False).indices.to(torch.int32))
            transformed = (page_table[b, raw // page_size] * page_size + raw % page_size if mode == 0
                           else raw + offsets[b])
            out[b, :k] = transformed[:k]

    def check(tag, scores, lengths, pt, ofs, rs, topk, page_size, mode):
        a = torch.full((scores.shape[0], topk), -1, dtype=torch.int32, device=dev)
        b = torch.full((scores.shape[0], topk), -1, dtype=torch.int32, device=dev)
        baseline(scores, lengths, pt, ofs, rs, a, topk, page_size, mode)
        run_kernel(scores, lengths, pt, ofs, rs, b, topk, page_size, mode)
        B = scores.shape[0]
        ok = True
        for i in range(B):
            L = int(lengths[i]); k = min(topk, L)
            ga = sorted(int(x) for x in a[i, :k].tolist())
            gb = sorted(int(x) for x in b[i, :k].tolist())
            if ga != gb or len(set(gb)) != k or (b[i, k:] != -1).any().item():
                ok = False
        print(f"[{'PASS' if ok else 'FAIL'}] {tag}")
        if not ok:
            print("   ref:", a.tolist())
            print("   got:", b.tolist())
        return ok

    all_ok = True
    # 官方样例
    s = torch.tensor([[0.1, 0.9, 0.8, 0.2]], dtype=torch.float32, device=dev)
    L = torch.tensor([4], dtype=torch.int32, device=dev); rs = torch.tensor([0], dtype=torch.int32, device=dev)
    pt = torch.tensor([[10, 20]], dtype=torch.int32, device=dev); ofs = torch.tensor([100], dtype=torch.int32, device=dev)
    all_ok &= check("official PAGED", s, L, pt, ofs, rs, 2, 2, 0)
    all_ok &= check("official RAGGED", s, L, pt, ofs, rs, 2, 2, 1)

    # 随机用例（含非零起点、行间额外步长、L=0、L<=topk、L>topk）
    random.seed(0)
    for t in range(30):
        B = random.randint(1, 6); S = random.randint(1, 80)
        topk = random.randint(1, 16); mode = random.randint(0, 1)
        page_size = random.randint(1, 8); extra = random.randint(0, 5)
        stride0 = S + extra
        base = torch.randn(B, stride0, dtype=torch.float32, device=dev)
        scores = base[:, :S]
        lengths = torch.tensor([random.randint(0, S) for _ in range(B)], dtype=torch.int32, device=dev)
        row_starts = torch.tensor([random.randint(0, S - int(lengths[i])) for i in range(B)],
                                  dtype=torch.int32, device=dev)
        maxp = max(int(lengths.max()), 1)
        P = (maxp + page_size - 1) // page_size
        pt = torch.randint(0, 1000, (B, max(P, 1)), dtype=torch.int32, device=dev)
        ofs = torch.randint(0, 1000, (B,), dtype=torch.int32, device=dev)
        all_ok &= check(f"random#{t}", scores, lengths, pt, ofs, row_starts, topk, page_size, mode)

    print("ALL PASS" if all_ok else "SOME FAILED")


if __name__ == "__main__":
    try:
        import torch_musa  # noqa: F401
        ok = hasattr(torch, "musa") and torch.musa.is_available()
    except Exception:
        ok = False
    if ok:
        _self_test()
    else:
        print("[skip] 无 MUSA 环境；请在 MUSA 评测机或模力方舟运行自测。")
