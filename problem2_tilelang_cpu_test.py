"""本地 lowering 校验：确认 problem2_solution.py 的三个 kernel 在 12 个评测形状下
都能完成完整 lowering + 代码生成。

本地没有 MUSA 设备，也没装 MUSA 工具链，因此用上游 tilelang 的 CUDA 后端
（target={"kind":"cuda","arch":"sm_90a"}）做"完整 lowering + 生成源码"校验：
它与 MUSA 后端同属 SIMT 代码生成路径（threadIdx / syncthreads / shared），
能覆盖 CPU 后端无法校验的逐线程索引写法。

已知差异（仅说明，不代表 MUSA 会失败）：
  * target="c" 不支持 T.get_thread_binding()（CPU 无 SIMT 线程），
    也不认识 tirx.exp；因此本文件不再依赖 "c" 后端。

用法：
    python problem2_tilelang_cpu_test.py            # 校验全部 12 个用例
    python problem2_tilelang_cpu_test.py dump 6     # 额外打印 case7 的三个 kernel 源码
"""
import sys

import tilelang
from tvm.target import Target

import problem2_solution as sol
from problem2_reference import CASES, N_GROUPS, TOPK_GROUPS, SCALE

TARGET = {"kind": "cuda", "arch": "sm_90a"}


def build_all(M, E, K, N, topk, dtype):
    dt = sol._dtname(dtype)
    return [
        ("routing", sol._build_routing(M, E, topk, N_GROUPS, TOPK_GROUPS, SCALE)),
        ("moe", sol._build_moe(M, K, N, E, topk, dt)),
        ("reduce", sol._build_reduce(M, K, topk, dt)),
    ]


def main():
    dump = None
    if len(sys.argv) >= 3 and sys.argv[1] == "dump":
        dump = int(sys.argv[2])

    ok = True
    for idx, (M, E, K, N, topk, dtype) in enumerate(CASES):
        tag = f"case{idx + 1} M={M} E={E} K={K} N={N} topk={topk} dt={sol._dtname(dtype)}"
        for name, prog in build_all(M, E, K, N, topk, dtype):
            try:
                with Target(TARGET):
                    art = tilelang.lower(prog, target=TARGET)
                src = art.kernel_source
                print(f"[LOWER OK] {tag} :: {name}  ({len(src)} chars)")
                if dump is not None and dump == idx:
                    print(f"\n----- generated source ({name}, case {idx + 1}) -----")
                    print(src)
                    print("----- end -----\n")
            except Exception as e:  # noqa
                ok = False
                print(f"[LOWER FAIL] {tag} :: {name} -> {type(e).__name__}: {str(e)[:300]}")

    print("\nALL LOWERED" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
