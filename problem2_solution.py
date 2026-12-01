"""题目二 Fused MOE —— TileLang-MUSA 提交实现。

题目要求：核心计算（group-limited routing、两段专家 GEMM、SwiGLU、top-k 加权聚合）
必须用 TileLang-MUSA 在 MTT S5000 上完成；禁止 muBLAS / muDNN / MUTLASS 等现成算子库
直接完成核心计算。本实现中所有计算都在 TileLang kernel 内完成，Python 侧仅做
"按形状缓存 kernel / 缓存工作缓冲区" 这类非核心辅助，不参与任何数值计算。

================================================================================
三个 kernel（每次 run_kernel 依次 launch，全部为 TileLang）
================================================================================
1) routing_kernel  grid = M，线程数 THR
   * scores = sigmoid(router_logits)                       （FP32，逐元素并行）
   * choice = scores + routing_bias          （bias 只影响选择，不进入聚合权重）
   * 组内 top-2 choice 之和 → group score（每 token 串行 computed，n_groups 个组并行）
   * 取 group score 最大的 topk_groups 个组（串行 argmax + 置 -inf 标记已选）
   * 在选中组内按 choice 取 topk 个专家（串行 argmax + 置 0 标记已用）
   * 权重 = scores[ids]，在 topk 内归一化后乘 routed_scaling_factor
   输出 ids[M,topk] (int32)、wgt[M,topk] (float32)

2) moe_kernel      grid = M*topk，线程数 THR（blk = m*topk + t）
   * hidden[2N] = x[m] @ w1[e]^T          （FP32 累加，线程按输出列划分）
   * act[j] = silu(hidden[j]) * hidden[j+N]                 （SwiGLU）
   * out_vec[K] = act @ w2[e]^T           （FP32 累加，线程按输出列划分）
   * parts[blk, k] = wgt[m,t] * out_vec[k]
   不用原子加：每个 (m,t) 写自己的一段 parts，随后由第 3 个 kernel 归约，结果确定。

3) reduce_kernel   grid = M，线程数 THR
   * out[m,k] = cast(sum_t parts[m*topk+t, k])  → 写出 x.dtype

核心计算全部是手写 FMA 循环（没有调用任何 BLAS/NN 库），符合题目约束。

================================================================================
实现细节 / 已知的 TileLang 坑（与题目一相同的经验）
================================================================================
* 复合条件用位运算：`(a) | ((b) & (c))`，不能用 Python 的 and/or。
* 可变量用 T.alloc_var；所有循环上界取编译期常量，运行期用 if 守卫（
  这样 dynamic 边界不会破坏 lowering）。
* 只有一个动态共享内存分配（每个 kernel 一个 f32 buffer），兼容 CPU 后端的限制，
  也让生成代码更简单。
* 编译入口用 tilelang.compile(..., target="musa", execution_backend="cython")，
  并对参数做兼容回退。
* 形状（M/E/K/N/topk/...）与 dtype 都作为编译期常量烘焙进 TIR（按用例特化），
  与题目一的实现方式一致。

本地无 MUSA 设备：本文件在本机只能做 target="c" 的前端+lowering 编译校验
（见 problem2_tilelang_cpu_test.py）；数值语义已由 problem2_verify.py 中
与 kernel 结构逐行对应的纯 PyTorch 镜像和题面 baseline 对比通过。
运行期正确性与性能必须在 XPUOJ / 模力方舟 MUSA 环境验证。
"""

import torch

try:
    import tilelang
    import tilelang.language as T
    _HAS_TILELANG = True
except Exception:  # 本地无 tilelang 时仍可 import（仅在真正调用时报错）
    tilelang = None
    T = None
    _HAS_TILELANG = False

_THR = 256   # 每 block 线程数
_CK = 32     # 第一段 GEMM 的 k 方向内层块（保证 warp 内连续读取 64B）
_CJ = 32     # 第二段 GEMM 的 j 方向内层块

_KERNEL_CACHE = {}
_BUF_CACHE = {}

_DT = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}


def _dtname(dt):
    if isinstance(dt, str):
        return dt
    if dt not in _DT:
        raise TypeError(f"仅支持 fp16/bf16，收到 {dt}")
    return _DT[dt]


# ---------------------------------------------------------------------------
# Kernel 1: routing
# ---------------------------------------------------------------------------
def _build_routing(M, E, topk, n_groups, topk_groups, scale, thr=_THR):
    GS = E // n_groups                 # 每组专家数（>=2）
    NSH = 3 * E + n_groups + topk      # 单一 f32 共享缓冲
    O_CH = E                           # choice
    O_EL = 2 * E                       # 选中组的专家掩码（1.0 = 可选）
    O_GS = 3 * E                       # group score
    O_SEL = 3 * E + n_groups           # 已选中的专家 id（以 f32 存放，<2^24 精确）
    n_par = max(1, (E + thr - 1) // thr)

    @T.prim_func
    def program(
        router_logits: T.Tensor((M, E), "float32"),
        routing_bias: T.Tensor((E,), "float32"),
        ids: T.Tensor((M, topk), "int32"),
        wgt: T.Tensor((M, topk), "float32"),
    ):
        with T.Kernel(M, threads=thr) as bm:
            sb = T.alloc_shared((NSH,), "float32")
            m1 = T.alloc_var("float32")
            m2 = T.alloc_var("float32")
            bv = T.alloc_var("float32")
            bi = T.alloc_var("int32")
            tot = T.alloc_var("float32")

            # (1) sigmoid + choice：逐元素并行
            for i in T.Parallel(n_par * thr):
                if i < E:
                    s = 1.0 / (1.0 + T.exp(-router_logits[bm, i]))
                    sb[i] = s
                    sb[O_CH + i] = s + routing_bias[i]
            T.sync_threads()

            # (2) 组内 top-2 之和（每组一个线程）
            for g in T.Parallel(n_groups):
                m1 = -T.infinity("float32")
                m2 = -T.infinity("float32")
                for j in T.serial(GS):
                    v = sb[O_CH + g * GS + j]
                    if v > m1:
                        m2 = m1
                        m1 = v
                    else:
                        if v > m2:
                            m2 = v
                sb[O_GS + g] = m1 + m2
            T.sync_threads()

            # (3) 专家掩码清零
            for i in T.Parallel(n_par * thr):
                if i < E:
                    sb[O_EL + i] = 0.0
            T.sync_threads()

            # (4) 选组 + 选专家 + 归一化权重（单线程串行，E <= 256 规模很小）
            for q in T.Parallel(thr):
                if q == 0:
                    for r in T.serial(topk_groups):
                        bv = -T.infinity("float32")
                        bi = 0
                        for g in T.serial(n_groups):
                            if sb[O_GS + g] > bv:
                                bv = sb[O_GS + g]
                                bi = g
                        sb[O_GS + bi] = -T.infinity("float32")   # 标记该组已选
                        for j in T.serial(GS):
                            sb[O_EL + bi * GS + j] = 1.0
                    for r in T.serial(topk):
                        bv = -T.infinity("float32")
                        bi = 0
                        for e in T.serial(E):
                            if sb[O_EL + e] > 0.0:
                                if sb[O_CH + e] > bv:
                                    bv = sb[O_CH + e]
                                    bi = e
                        sb[O_EL + bi] = 0.0                      # 标记该专家已用
                        sb[O_SEL + r] = T.Cast("float32", bi)
                    tot = 0.0
                    for r in T.serial(topk):
                        tot = tot + sb[T.Cast("int32", sb[O_SEL + r])]
                    for r in T.serial(topk):
                        ii = T.Cast("int32", sb[O_SEL + r])
                        ids[bm, r] = ii
                        wgt[bm, r] = sb[ii] / tot * scale
            T.sync_threads()

    return program


# ---------------------------------------------------------------------------
# Kernel 2: 两段专家 GEMM + SwiGLU + 加权，写 parts[blk]
# ---------------------------------------------------------------------------
def _build_moe(M, K, N, E, topk, dt, thr=_THR):
    N2 = 2 * N
    NG1 = max(1, (N2 + thr - 1) // thr)      # 第一段：每线程负责 ceil(2N/thr) 列
    NGA = max(1, (N + thr - 1) // thr)       # SwiGLU
    NG2 = max(1, (K + thr - 1) // thr)       # 第二段：每线程负责 ceil(K/thr) 列
    KC = max(1, (K + _CK - 1) // _CK)
    NC = max(1, (N + _CJ - 1) // _CJ)
    NSH = 3 * N                              # h[0,2N) + act[2N,3N)

    @T.prim_func
    def program(
        x: T.Tensor((M, K), dt),
        w1: T.Tensor((E, N2, K), dt),
        w2: T.Tensor((E, K, N), dt),
        ids: T.Tensor((M, topk), "int32"),
        wgt: T.Tensor((M, topk), "float32"),
        parts: T.Tensor((M * topk, K), "float32"),
    ):
        with T.Kernel(M * topk, threads=thr) as blk:
            sb = T.alloc_shared((NSH,), "float32")
            acc = T.alloc_var("float32")
            gv = T.alloc_var("float32")
            uv = T.alloc_var("float32")
            bm = blk // topk
            tt = blk % topk
            e = ids[bm, tt]
            w = wgt[bm, tt]
            # 告诉编译器 ids 一定落在 [0, E)：避免在热点循环里生成越界判断/选择
            T.assume(e >= 0)
            T.assume(e < E)

            # (1) hidden = x[m] @ w1[e].T   （FP32 累加；x 为广播读，w1 按行连续读）
            for jg in T.serial(NG1):
                j = jg * thr + T.get_thread_binding()
                acc = 0.0
                if j < N2:
                    for kt in T.serial(KC):
                        for kk in T.serial(_CK):
                            k = kt * _CK + kk
                            if k < K:
                                acc = acc + T.Cast("float32", w1[e, j, k]) * T.Cast("float32", x[bm, k])
                    sb[j] = acc
            T.sync_threads()

            # (2) act = silu(gate) * up
            for jg in T.serial(NGA):
                j = jg * thr + T.get_thread_binding()
                if j < N:
                    gv = sb[j]
                    uv = sb[j + N]
                    sb[N2 + j] = (gv / (1.0 + T.exp(-gv))) * uv
            T.sync_threads()

            # (3) out_vec = act @ w2[e].T，乘权重后写 parts
            for kg in T.serial(NG2):
                k = kg * thr + T.get_thread_binding()
                acc = 0.0
                if k < K:
                    for jt in T.serial(NC):
                        for jj in T.serial(_CJ):
                            j = jt * _CJ + jj
                            if j < N:
                                acc = acc + T.Cast("float32", w2[e, k, j]) * sb[N2 + j]
                    parts[blk, k] = w * acc

    return program


# ---------------------------------------------------------------------------
# Kernel 3: 对 topk 份 parts 求和，转回 x.dtype 写入 out
# ---------------------------------------------------------------------------
def _build_reduce(M, K, topk, dt, thr=_THR):
    NG2 = max(1, (K + thr - 1) // thr)

    @T.prim_func
    def program(
        parts: T.Tensor((M * topk, K), "float32"),
        out: T.Tensor((M, K), dt),
    ):
        with T.Kernel(M, threads=thr) as bm:
            acc = T.alloc_var("float32")
            for kg in T.serial(NG2):
                k = kg * thr + T.get_thread_binding()
                acc = 0.0
                if k < K:
                    for i in T.serial(topk):
                        acc = acc + parts[bm * topk + i, k]
                    out[bm, k] = T.Cast(dt, acc)

    return program


# ---------------------------------------------------------------------------
# 编译（target="musa"，带兼容回退）
# ---------------------------------------------------------------------------
def _compile(program):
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
        dict(execution_backend="cython"),
        dict(),
    ]
    last = None
    for kw in attempts:
        try:
            return tilelang.compile(program, **kw)
        except Exception as e:  # noqa
            last = e
    raise last


def _get_kernel(key, builder):
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        kern = _compile(builder())
        _KERNEL_CACHE[key] = kern
    return kern


def _get_buf(key, shape, dtype, device):
    buf = _BUF_CACHE.get(key)
    if buf is None:
        buf = torch.empty(shape, dtype=dtype, device=device)
        _BUF_CACHE[key] = buf
    return buf


# ---------------------------------------------------------------------------
# 题目接口
# ---------------------------------------------------------------------------
def run_kernel(x, w1, w2, router_logits, routing_bias, out,
               topk: int, n_groups: int, topk_groups: int,
               routed_scaling_factor: float):
    """原地写入 out，并返回引用同一输出存储的 Tensor。"""
    if not _HAS_TILELANG:
        raise RuntimeError("未找到 tilelang（TileLang-MUSA）。请在 MUSA 评测环境运行。")

    M, K = int(x.shape[0]), int(x.shape[1])
    E = int(w1.shape[0])
    N = int(w2.shape[2])
    topk, n_groups, topk_groups = int(topk), int(n_groups), int(topk_groups)
    dt = _dtname(x.dtype)
    dev = x.device
    scale = float(routed_scaling_factor)

    ids = _get_buf(("ids", str(dev), M, topk), (M, topk), torch.int32, dev)
    wgt = _get_buf(("wgt", str(dev), M, topk), (M, topk), torch.float32, dev)
    parts = _get_buf(("parts", str(dev), M, topk, K), (M * topk, K), torch.float32, dev)

    rk = _get_kernel(("r", M, E, topk, n_groups, topk_groups, scale),
                     lambda: _build_routing(M, E, topk, n_groups, topk_groups, scale))
    mk = _get_kernel(("m", M, K, N, E, topk, dt),
                     lambda: _build_moe(M, K, N, E, topk, dt))
    sk = _get_kernel(("s", M, K, topk, dt),
                     lambda: _build_reduce(M, K, topk, dt))

    rk(router_logits, routing_bias, ids, wgt)
    mk(x, w1, w2, ids, wgt, parts)
    sk(parts, out)
    return out


# ---------------------------------------------------------------------------
# MUSA 环境下的自测（对照题目 baseline，逐元素容差）。本地无 MUSA 时不会执行本段。
# 在 MUSA 机器上直接 `python problem2_solution.py` 即可跑 12 个用例。
# ---------------------------------------------------------------------------
def _self_test():
    import problem2_reference as ref

    dev = "musa"
    all_ok = True
    for i, (M, E, K, N, topk, dtype) in enumerate(ref.CASES):
        c = ref.make_case(M, E, K, N, topk, dtype, seed=100 + i, device=dev)
        args = (c["x"], c["w1"], c["w2"], c["router_logits"], c["routing_bias"])
        expect = ref.baseline_fast(*args, torch.zeros_like(c["out"]), topk,
                                   ref.N_GROUPS, ref.TOPK_GROUPS, ref.SCALE)
        got = run_kernel(*args, torch.zeros_like(c["out"]), topk,
                         ref.N_GROUPS, ref.TOPK_GROUPS, ref.SCALE)
        good, emax, _ = ref.max_err(got, expect)
        all_ok = all_ok and good
        print(f"[{'PASS' if good else 'FAIL'}] case{i + 1} M={M} E={E} K={K} N={N} "
              f"topk={topk} {dtype} max_err={emax:.3e}")
    print("\nALL PASS" if all_ok else "\nSOME FAILED")


if __name__ == "__main__":
    _self_test()

