# 1. Indexer TopK Transform

> 来源：https://xpuoj.com/contest/16/problem/1
> 类型：传统 ｜ 时间限制：100000 ms ｜ 内存限制：4096 MiB
> 通过：0 ｜ 提交：0

## 题目描述

对每行相似度分数的有效窗口选取 top-k，再转换成 KV/cache token 索引。不计算 QK 相似度。

第 `b` 行的有效窗口为 `scores[b, row_starts[b]:row_starts[b]+lengths[b]]`。记 `L=lengths[b]`、`k=min(topk,L)`，raw 索引相对有效窗口起点，范围 `[0,L)`。

- `L=0`：整行输出为 `-1`。
- `0<L<=topk`：选择全部 raw 索引 `0..L-1`。
- `L>topk`：选择窗口内分数最大的 `topk` 个 raw 索引。
- `mode=0`（PAGED）：`out = page_table[b, raw//page_size]*page_size + raw%page_size`。
- `mode=1`（RAGGED）：`out = raw + offsets[b]`。

每行前 `k` 个位置写入转换后的索引，其余位置必须为 `-1`。输出集合内次序不限，除 `-1` padding 外不得重复。同分边界允许任选足够的同分成员，但不能漏选分数严格高于第 k 大分数的成员。

核心计算须使用 TileLang-MUSA，在 MTT S5000 上执行。允许少量 MUSA C++ 或 torch extension 辅助非核心计算。禁止调用 muBLAS、muDNN、MUTLASS 等现成算子库直接完成核心计算。

## 接口约定

**TileLang**

你必须提供以下 `run_kernel` 函数，原地写入 `out` 并返回引用同一输出存储的 Tensor。

```python
def run_kernel(scores, lengths, page_table, offsets, row_starts,
               out, topk: int, page_size: int, mode: int):
    # 原地写入 out，并返回引用同一输出存储的 Tensor。
    return out
```

## 输入格式

评测程序在 MUSA 设备上创建 Tensor，并按接口顺序调用 `run_kernel`。提交代码通过函数参数读取输入，无需读取标准输入。

记 `B` 为行数，`S` 为每行的逻辑宽度，`P` 为页表宽度。

| 参数 | shape | dtype / 类型 | 说明 |
| --- | --- | --- | --- |
| `scores` | `[B,S]` | `torch.float32` | 分数矩阵，最后一维连续，行间可以存在额外步长 |
| `lengths` | `[B]` | `torch.int32` | 每行有效窗口长度 |
| `page_table` | `[B,P]` | `torch.int32` | PAGED 模式的物理页号 |
| `offsets` | `[B]` | `torch.int32` | RAGGED 模式的起始偏移 |
| `row_starts` | `[B]` | `torch.int32` | 有效窗口在 `scores` 中的起始位置 |
| `out` | `[B,topk]` | `torch.int32` | 连续的输出缓冲区，由提交代码写入 |
| `topk` | 标量 | `int` | 每行最多选择的索引数，大于 0 |
| `page_size` | 标量 | `int` | 页大小，大于 0 |
| `mode` | 标量 | `int` | `0` 为 PAGED，`1` 为 RAGGED |

`scores` 中的元素均为有限值，不包含 NaN 或 Inf。所有 Tensor 位于同一 MUSA 设备。除 `scores` 外，各 Tensor 均连续。除输出缓冲区 `out` 外，不得修改任何输入。

每行满足 `0 <= lengths[b]`、`0 <= row_starts[b]` 和 `row_starts[b] + lengths[b] <= S`。

PAGED 模式下，`P >= ceil(max(lengths) / page_size)`；有效页号非负，同一行有效页号不重复，转换后的索引可以用 INT32 表示。RAGGED 模式下，`offsets[b]` 非负，转换后的索引可以用 INT32 表示。两种模式均须按函数签名传入全部参数，与当前模式无关的参数不参与计算。

## 输出格式

输出 `out` 为连续 INT32 Tensor，shape `[B,topk]`。每行前 `min(topk,lengths[b])` 个元素为转换后的 top-k 索引，其余元素为 `-1`；有效元素按集合校验，顺序不限，不能重复。

## 样例

以一行为例：`scores=[0.1,0.9,0.8,0.2]`，`row_starts=0`，`lengths=4`，`topk=2`。选择 raw 索引集合 `{1,2}`。

- PAGED：`page_size=2`，`page_table=[10,20]`，转换后集合为 `{21,40}`。
- RAGGED：`offsets=100`，转换后集合为 `{101,102}`。

若有效长度为 1、topk 为 2，选择唯一成员并在输出后缀填 `-1`。

网页中的样例输入 `1` 用于选择第 1 组测试数据；样例输出 `1` 是评测协议标记。两者均由评测程序处理，提交代码无需读取或打印。算子的输出由评测程序直接从 `out` 中校验。

## 数据范围与提示

单测试用例的 CPU 执行时限为 100000 ms（100 秒），进程内存上限为 4096 MiB。首次 JIT 编译与初始化计入执行时限，但不计入 MUSA Event 测得的性能耗时。

测试用例分为小尺寸正确性用例（1–6）与大尺寸性能用例（7–12）。全部用例均须通过正确性校验，性能指标按用例 7–12 聚合。`L` 表示一行的有效窗口长度。

| 用例 | B | S | topk | mode | page_size | 各行 L |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 6 | 537 | 512 | PAGED | 64 | 0、1、511、512、513、529 |
| 2 | 3 | 1039 | 512 | PAGED | 64 | 1031、777、513 |
| 3 | 4 | 2089 | 2048 | PAGED | 1 | 0、2048、2049、2081 |
| 4 | 4 | 2089 | 2048 | RAGGED | 1 | 0、1、2048、2081 |
| 5 | 2 | 29 | 4 | PAGED | 4 | 17、21 |
| 6 | 3 | 47 | 8 | RAGGED | 1 | 0、17、41 |
| 7 | 1 | 16387 | 512 | PAGED | 64 | 16384 |
| 8 | 8 | 32779 | 512 | PAGED | 64 | 32768、32761、30000、28672、24576、16384、8192、512 |
| 9 | 1 | 32771 | 2048 | PAGED | 1 | 32768 |
| 10 | 4 | 65543 | 2048 | PAGED | 1 | 65536、60001、49152、32768 |
| 11 | 1 | 65539 | 2048 | RAGGED | 1 | 65536 |
| 12 | 8 | 32779 | 2048 | RAGGED | 1 | 32768、32763、30000、28672、24576、16384、2048、0 |

测试覆盖空窗口、窗口长度小于或等于 `topk`、窗口长度大于 `topk`、同分成员选择、非零窗口起点和非连续行步长。输出按集合校验，不要求与参考实现采用相同的同分索引或相同的排列顺序。

每次调用均须根据本次输入重新计算结果，并覆盖 `out` 的全部元素。空窗口整行填 `-1`；其余行的有效索引之后填 `-1`。

用例 6 和 12 的 `scores` 行间分别保留 11 和 17 个额外元素的步长。

## PyTorch 参考实现

```python
import torch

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
```

以上代码用于说明计算语义。参赛实现的核心计算须使用 TileLang-MUSA；性能成绩按“评分规则”计算。

## 评分规则

正确性是成绩有效的前提。所有测试用例均须通过正确性校验；任一用例出现结果错误、超时、显存不足、运行失败或违反实现要求，该题提交不产生有效性能成绩。

### 计时方法

统一使用 MTT S5000 和赛事评测环境，以 MUSA events 测量算子调用耗时。每个用例先进行正确性校验，通过后预热 20 次，再计时运行 50 次，记录中位数、最小值和最大值。只有中位耗时 `median_ms` 参与单题性能指标的聚合；计时轮次同样校验结果。

Python 模块导入、首次 JIT 编译及扩展初始化在正式计时前完成。算子调用内部申请 MUSA 工作缓冲区的开销，按实际发生位置计入该次调用耗时。

### 单题性能指标

设参与性能聚合的第 i 个用例权重为 `weight_i`，中位耗时为 `median_ms_i`：

```
weighted_geomean_ms = exp(
    sum_i(weight_i * log(max(median_ms_i, 1e-9))) / sum_i(weight_i)
)
```

`weighted_geomean_ms` 越低，单题排名越高。权重通过分母归一化。

本题各业务组的权重如下：

| 业务组 | 参数 | 权重 |
| --- | --- | --- |
| DSV4 paged | topk=512，page_size=64 | 45% |
| NSA paged | topk=2048，page_size=1 | 35% |
| NSA ragged | topk=2048 | 20% |

参与性能聚合的用例权重如下。用例 1–6 的性能权重为 0，但正确性校验仍必须通过。

| 用例 | 业务组 | 单用例权重 |
| --- | --- | --- |
| 7、8 | DSV4 paged | 各 22.5% |
| 9、10 | NSA paged | 各 17.5% |
| 11、12 | NSA ragged | 各 10% |

### 单题性能分

OJ 将单题加权几何平均耗时换算为性能分。记 `T=weighted_geomean_ms`，`B` 为本题固定基准耗时，单位均为毫秒：

```
performance_score = 100 / (1 + sqrt(T / B))
```

本题固定基准耗时为 `B=18.495068372236585 ms`。该值为赛事统一使用的固定计分基准，PyTorch 参考实现用于正确性校验。

性能分越高，单题排名越高；达到固定基准耗时时为 50 分。全部 12 个用例通过正确性校验，才有有效性能分；任一用例失败，该次提交没有有效性能成绩，计分为 0。

### 综合成绩

两道题均须取得有效成绩，才具备综合评奖资格。两题分别取最优有效性能分，综合成绩按下式计算：

```
综合成绩 = 0.4 * TopK性能分 + 0.6 * FusedMOE性能分
```

同分处理按赛事公告执行。

每道题多次提交取最优有效成绩。最终成绩以统一赛事环境复测结果为准。

规则来源：摩尔学院 S3 赛季评分规则。
