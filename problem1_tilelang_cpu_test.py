"""本地编译校验：用上游 tilelang 的 CPU lowering 确认 problem1_solution 的 kernel
在若干代表性形状下都能通过 TileLang 前端 + 后续 lowering。

说明：本车轮子不含可执行的 CPU 后端（llvm 未编入、c 后端缺 ABI），因此只能编译、
不能运行；真正的运行时正确性请在 XPUOJ/模力方舟 MUSA 环境验证。
"""
import os

os.environ.setdefault("CC", r"D:\mingw64\bin\gcc.exe")
os.environ.setdefault("CXX", r"D:\mingw64\bin\g++.exe")
os.environ["PATH"] = r"D:\mingw64\bin;" + os.environ.get("PATH", "")

import tilelang
import problem1_solution as sol

# (B, S, topk, page_size, mode, extra)
CASES = [
    (6, 537, 512, 64, 0, 0),     # case1
    (3, 1039, 512, 64, 0, 0),    # case2
    (4, 2089, 2048, 1, 0, 0),    # case3
    (4, 2089, 2048, 1, 1, 0),    # case4
    (2, 29, 4, 4, 0, 0),         # case5
    (3, 47, 8, 1, 1, 11),        # case6 (extra stride)
    (1, 16387, 512, 64, 0, 0),   # case7
    (8, 32779, 512, 64, 0, 0),   # case8
    (1, 32771, 2048, 1, 0, 0),   # case9
    (4, 65543, 2048, 1, 0, 0),   # case10
    (1, 65539, 2048, 1, 1, 0),   # case11
    (8, 32779, 2048, 1, 1, 17),  # case12 (extra stride)
]


def build_for(B, S, topk, page_size, mode, extra):
    stride0 = S + extra
    n_flat = (B - 1) * stride0 + S
    P = max((max(topk, S) + page_size - 1) // page_size, 1)
    return sol._build_program(B, P, n_flat, B * S, topk, stride0, S, page_size, mode, sol._BLOCK)


def main():
    ok = True
    for (B, S, topk, page_size, mode, extra) in CASES:
        tag = f"B={B} S={S} topk={topk} ps={page_size} mode={mode} extra={extra}"
        try:
            prog = build_for(B, S, topk, page_size, mode, extra)
            tilelang.compile(prog, target="c", execution_backend="cython")
            print(f"[COMPILE OK] {tag}")
        except Exception as e:  # noqa
            ok = False
            print(f"[COMPILE FAIL] {tag} -> {type(e).__name__}: {str(e)[:200]}")
    print("\nALL COMPILED" if ok else "\nSOME FAILED")


if __name__ == "__main__":
    main()
