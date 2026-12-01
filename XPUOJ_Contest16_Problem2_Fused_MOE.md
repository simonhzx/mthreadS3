# 2. Fused MOE

> 来源：https://xpuoj.com/contest/16/problem/2
> 类型：传统 ｜ 时间限制：200000 ms ｜ 内存限制：4096 MiB
> 通过：0 ｜ 提交：0

## 题目描述

给定 hidden states、专家权重、router logits 和 routing bias，实现 DeepSeek-style group-limited routing、两段专家 GEMM、SwiGLU 以及 top-k 加权聚合。不实现 EP/TP 通信，不要求量化路径。

令 M 为 token 数，K 为 hidden size，N 为单个专家 intermediate size，E 为输入权重包含的专家数。

`scores=sigmoid(router_logits)`；`choice_scores=scores+routing_bias[None,:]`。

按专家编号连续划分为 `n_groups` 组，每组的 group score 为组内最大两个 `choice_scores` 的和。

选择 group score 最大的 `topk_groups` 个组，再在这些组中按 `choice_scores` 选择 `topk` 个专家。

专家权重取自未加 bias 的 `scores`，在选中的专家间归一化，再乘 `routed_scaling_factor`。Bias 只影响选择。

每个 token、每个选中专家 e 计算：

```
hidden = x[m].float() @ w1[e].float().T
gate, up = hidden.chunk(2, dim=-1)
activated = torch.nn.functional.silu(gate) * up
expert_out = activated @ w2[e].float().T
out_fp32[m] += topk_weights[m, t].float() * expert_out
```

最后将 FP32 聚合结果转换为 `x.dtype`，写入 `out`。

核心计算须使用 TileLang-MUSA，在 MTT S5000 上执行。允许少量 MUSA C++ 或 torch extension 辅助非核心计算。禁止调用 muBLAS、muDNN、MUTLASS 等现成算子库直接完成核心计算。

## 接口约定

**TileLang**

你必须提供以下 `run_kernel` 函数，原地写入 `out` 并返回引用同一输出存储的 Tensor。

```python
def run_kernel(x, w1, w2, router_logits, routing_bias, out,
               topk: int, n_groups: int, topk_groups: int,
               routed_scaling_factor: float):
    # 原地写入 out，并返回引用同一输出存储的 Tensor。
    return out
```

## 输入格式

评测程序在 MUSA 设备上创建 Tensor，并按接口顺序调用 `run_kernel`。提交代码通过函数参数读取输入，无需读取标准输入。

| 参数 | shape | dtype / 类型 | 说明 |
| --- | --- | --- | --- |
| `x` | `[M,K]` | FP16 或 BF16 | 输入 hidden states |
| `w1` | `[E,2*N,K]` | 与 x 一致 | 专家的 gate/up 投影权重 |
| `w2` | `[E,K,N]` | 与 x 一致 | 专家的 down 投影权重 |
| `router_logits` | `[M,E]` | `torch.float32` | 路由分数的输入 |
| `routing_bias` | `[E]` | `torch.float32` | 仅影响专家选择的偏置 |
| `out` | `[M,K]` | 与 x 一致 | 输出缓冲区，由提交代码写入 |
| `topk` | 标量 | `int` | 每个 token 选择的专家数 |
| `n_groups` | 标量 | `int` | 专家分组数 |
| `topk_groups` | 标量 | `int` | 选择的专家组数 |
| `routed_scaling_factor` | 标量 | `float` | 归一化路由权重的缩放系数 |

所有 Tensor 连续、位于同一 MUSA 设备，输入元素均为有限值。除输出缓冲区 `out` 外，不得修改任何输入。

参数满足：

- `E % n_groups == 0`，每组包含至少 2 个专家。
- `1 <= topk_groups <= n_groups`。
- `1 <= topk <= topk_groups * (E // n_groups)`。

测试取 `n_groups=8`、`topk_groups=4`、`routed_scaling_factor=1.0`。

评测数据在组选取和专家选取的截断边界不设置并列分数，并保留浮点误差间隔；选中专家的 sigmoid 分数之和大于 0。

## 输出格式

输出 `out` 的 shape 为 `[M,K]`，dtype 与 `x` 一致，位于相同 MUSA device。结果由 FP32 参考计算后转换到输出 dtype；不得出现 NaN/Inf。FP16 容差为 `rtol=1e-2`、`atol=2e-2`，BF16 容差为 `rtol=2e-2`、`atol=3e-2`。

## 样例

例如 `M=1,E=32,K=16,N=8,topk=6,n_groups=8,topk_groups=4`。先从 8 个专家组中按组内最高两个 choice score 的和选 4 组，再选择 6 个专家。归一化权重使用未加 bias 的 sigmoid 分数。

对于每个选中专家，先计算 gate/up 和 SwiGLU，再计算 down projection；将 6 个专家输出按路由权重加权求和并写入 `[1,16]` 的输出。

网页中的样例输入 `1` 用于选择第 1 组 FP16 测试数据；样例输出 `1` 是评测协议标记。两者均由评测程序处理，提交代码无需读取或打印。算子的输出由评测程序直接从 `out` 中校验。

## 数据范围与提示

单测试用例的 CPU 执行时限为 200000 ms（200 秒），进程内存上限为 4096 MiB。首次 JIT 编译与初始化计入执行时限，但不计入 MUSA Event 测得的性能耗时。

测试用例分为小尺寸正确性用例（1–6）与大尺寸性能用例（7–12）。全部用例均须通过正确性校验，性能指标按用例 7–12 聚合。M 为 token 数，E 为专家数，K 为 hidden size，N 为单个专家的 intermediate size。

| 用例 | M | E | K | N | topk | dtype |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 32 | 16 | 8 | 6 | FP16 |
| 2 | 3 | 32 | 17 | 13 | 6 | BF16 |
| 3 | 3 | 32 | 32 | 16 | 8 | FP16 |
| 4 | 9 | 64 | 32 | 16 | 8 | BF16 |
| 5 | 9 | 64 | 33 | 17 | 10 | FP16 |
| 6 | 17 | 64 | 64 | 32 | 10 | BF16 |
| 7 | 1 | 64 | 4096 | 1024 | 8 | FP16 |
| 8 | 16 | 128 | 4096 | 1024 | 8 | BF16 |
| 9 | 8 | 256 | 2048 | 512 | 6 | FP16 |
| 10 | 64 | 256 | 2048 | 1024 | 6 | BF16 |
| 11 | 16 | 256 | 4096 | 1024 | 10 | FP16 |
| 12 | 256 | 256 | 2048 | 512 | 10 | BF16 |

测试覆盖两种输入精度、三种 topk、非 tile 整数倍维度、专家分组限制，以及会改变专家选择结果的 routing bias。

专家选择使用 `scores + routing_bias`；聚合权重使用未加 bias 的 `scores`。两者不得混用。每次调用均须覆盖 `out` 的全部元素。

正确性以 FP32 参考计算并转换到输出 dtype 后的结果为准。逐元素误差须满足：

```
abs(actual - reference) <= atol + rtol * abs(reference)
```

- FP16：`rtol=1e-2`，`atol=2e-2`。
- BF16：`rtol=2e-2`，`atol=3e-2`。

不得输出 NaN 或 Inf。

## PyTorch 参考实现

```python
import torch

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
    ids, weights = routing(router_logits, routing_bias, topk, n_groups, topk_groups, scale)
    fp32 = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for m in range(x.shape[0]):
        for t in range(topk):
            e = int(ids[m, t])
            hidden = x[m].float() @ w1[e].float().T
            gate, up = hidden.chunk(2, dim=-1)
            activated = torch.nn.functional.silu(gate) * up
            expert_out = activated @ w2[e].float().T
            fp32[m] += weights[m, t].float() * expert_out
    out.copy_(fp32.to(x.dtype))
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
| DeepSeek R1 / V3.2 | topk=8 | 40% |
| DeepSeek V4 | topk=6 | 35% |
| Qwen 3.5 / 3.6 | topk=10 | 25% |

参与性能聚合的用例权重如下。用例 1–6 的性能权重为 0，但正确性校验仍必须通过。

| 用例 | 业务组 | 单用例权重 |
| --- | --- | --- |
| 7、8 | DeepSeek R1 / V3.2 | 各 20% |
| 9、10 | DeepSeek V4 | 各 17.5% |
| 11、12 | Qwen 3.5 / 3.6 | 各 12.5% |

### 单题性能分

OJ 将单题加权几何平均耗时换算为性能分。记 `T=weighted_geomean_ms`，`B` 为本题固定基准耗时，单位均为毫秒：

```
performance_score = 100 / (1 + sqrt(T / B))
```

本题固定基准耗时为 `B=34.924164018004575 ms`。该值为赛事统一使用的固定计分基准，PyTorch 参考实现用于正确性校验。

性能分越高，单题排名越高；达到固定基准耗时时为 50 分。全部 12 个用例通过正确性校验，才有有效性能分；任一用例失败，该次提交没有有效性能成绩，计分为 0。

### 综合成绩

两道题均须取得有效成绩，才具备综合评奖资格。两题分别取最优有效性能分，综合成绩按下式计算：

```
综合成绩 = 0.4 * TopK性能分 + 0.6 * FusedMOE性能分
```

同分处理按赛事公告执行。

每道题多次提交取最优有效成绩。最终成绩以统一赛事环境复测结果为准。

规则来源：摩尔学院 S3 赛季评分规则。
