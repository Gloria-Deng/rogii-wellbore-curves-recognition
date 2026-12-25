<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# ROGII 2 — 测井曲线识别（`H20` 最终方案）

本仓库**仅保留最终选定的 `H20` 方案**（`wide+votes+multi+edge`，Kaggle 提交编号 `60151445`），对应竞赛 [**ROGII 2 - Wellbore Curve Tracing**](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing)。

- **私榜分数（Private Score）**：**`0.8634`**
- **公榜分数（Public Score）**：**`0.8555`**
- **最终排名**：**第 `172` 名 / `725` 队**（前 **23.7%**，共提交 36 次）

竞赛按互不重叠的 **1,600 像素深度窗口** 评估 **Curve-PQ**（每口井最多 **300 条曲线**，单条曲线弧长上限 **2 × 10⁶ px**）：

$$\text{Curve-PQ} = \frac{\sum F}{P + 0.5 \cdot \text{missed} + 0.5 \cdot \text{spurious}}$$

每口井对含真值窗口取平均，总分对所有测试井等权平均。

---

## `H20` 核心思路

`H20` 以经过 D 版几何预处理的上游预测（基于 [MatveyVarfolomeev 的 Apache-2.0 Risk-Aware Curve Editing 方案](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing)）为输入，在不重跑光栅推理、不引入高风险强制合并的前提下，定向解决测井折线提取中的**三类正交误差**：

1. **同一 1,600 px 窗口内的曲线身份断裂（`wide`）**：一条连续曲线在交叉或褪色处断开，会同时产生 `missed`（匹配 F 分下降）和 `spurious`（多出碎段）双重惩罚。`H20` 仅在两条片段**跨窗无身份冲突**且两端深度跨度均达标（`>= 48` 行）时接续。
2. **密集深度窗口中的独立漏线（`votes`）**：当某窗口的长曲线条数少于相邻窗口时，引入独立辅助模型（我们自研 `m5a`/`mp300` 管线的 `59940903` 预测）补充确实缺失的并行曲线，并严格限制深度格覆盖率、新颖度距离和计数缺口。
3. **规则采样曲线与密集重复采样笔画的相反几何偏差（`multi` + `edge`）**：
   - **规则采样曲线（步长 `step = 2` 或 `4` 行）**在急弯处因离散采样而略微“切角”，`multi` 使用**正号有界**的一阶与二阶离散拉普拉斯算子恢复曲率极值。
   - **密集重复采样笔画**在同一深度行上有左右成对边缘顶点，包络偏宽，`edge` 在保持深度 `y` 不变的前提下将成对端点略微**向内收缩**至中心线。

```text
上游主预测 (59986757)                                独立辅助模型预测 (59940903)
  │                                                   │
  ▼                                                   ▼
D 版基础预处理 (geometry.py + methods.py)             y 坐标 +0.5 px 对齐
  gaps('initial' -> 'dense') -> adjust('wide')        recovery.suggest()
  -> apply('tiny+same+long+mix')                      -> 筛选 (rank<2, deficit>rank, nov>0.4, span>=250)
  │                                                   -> 执行完全相同的 D 版预处理
  └──────────────────────────┬────────────────────────┘
                             ▼
                  H20 策略: wide+votes+multi+edge (h20_pipeline.py / optimize.py)
                    [1] wide  : separation.connect(curves, 'wide')
                    [2] votes : recovery.supplement(curves, hints, 'votes')
                    [3] multi : optimize.detail(seg, 'multi')
                    [4] edge  : separation.reshape(seg, 'edge')
                             │
                             ▼
                 官方解析器逐井校验 (metric._parse_curves)
                             │
                             ▼
               提交 60151445 -> 私榜 0.8634 / 公榜 0.8555（第 172 名）
```

---

## 代码实现详解

### 0. D 版基础几何预处理（[`src/geometry.py`](src/geometry.py)、[`src/methods.py`](src/methods.py)）

在 `H20` 四步执行前，主预测和辅助模型候选片段都会经过相同的几何归一化（见 [`src/h20_pipeline.py`](src/h20_pipeline.py) 中的 `preprocess_base_d()`），保证补线片段与主预测的形态分布一致：

- **`gaps(parts, 'initial')` 与 `gaps(parts, 'dense')`**（[`src/geometry.py`](src/geometry.py)）：仅当相邻两段均出现同深度多点采样（`np.any(np.diff(y) == 0)`）且同属一个 1,600 px 窗口时，按 `0 < dy <= 90`、`|dx| <= 12 + 3 * dy` 接续断点。
- **`adjust(a, 'wide')`**（[`src/geometry.py`](src/geometry.py)）：对跨度 `0 <= y_{i+1} - y_{i-1} <= 2` 且出现横向折返（`d_1 * d_2 > 0`，`d_1 = x_i - x_{i-1}`、`d_2 = x_i - x_{i+1}`）的连续三点，将中间顶点向内拉回：
  $$\Delta x_i = -\operatorname{sign}(d_1) \cdot \operatorname{clip}\bigl((\min(|d_1|, |d_2|) - 5) \cdot 0.32,\; 0,\; 2\bigr)$$
- **`apply(curves, 'tiny+same+long+mix')`**（[`src/methods.py`](src/methods.py)）：
  - `tiny`、`same`、`long`：分别闭合极短断点（`0 < dy <= 48`、`|dx| <= 14 + 5 * dy`）、微小回退（`-2 <= dy <= 0`、`|dx| < 25`）及较长密集断口（`0 < dy <= 300`、`|dx| <= 36 + 0.25 * dy`）。
  - `mix`：在重复深度采样笔画上加权融合三种法向修正估计：
    $$z_{\text{mix}} = 0.45 \cdot \text{perp} + 0.35 \cdot \text{multiscale} + 0.20 \cdot \text{across}$$
    其中 `perp` 沿 9 行平滑法向内收折返点，`multiscale` 依据 3 行与 9 行切向一致性加权内收同深度成对端点，`across` 做上限 3 px 的纯横向内收。深度坐标严格裁剪在原 1,600 px 窗口 `[low, low + 1599.999]` 内。

---

### 1. 第一步：互补碎片接续（`wide`，[`src/separation.py`](src/separation.py)）

`partition(curves)` 按窗口号 `t = floor(y / 1600)` 切分折线并保留原曲线 ID `i`。在每个窗口 `t` 内，`connect(curves, 'wide')` 检查有序片段对 `(i, j)`（深度范围分别为 `[x, y]` 和 `[l, r]`）：

- **端点与跨度门槛**：
  - 上游片段 `i` 未贴近窗口下边界（`y < 1600 * t + 1590`）。
  - 纵向间隙满足 `-2 <= l - y <= 560`（允许最多 2 px 重叠）。
  - 合并后总跨度 `r - x >= 320` 行。
  - **短端保护**：`min(y - x, r - l) >= 48` 行（测试集最初 5,446 组候选中，有 5,400 组短端跨度不超过 30 行，加上该门槛后彻底剔除了伪短碎段）。
  - 横向距离限制：`|x_end(i) - x_start(j)| < 38 + 0.5 * max(l - y, 0)`。
- **无冲突贪心并查集**：
  - 候选按 `dx + 0.2 * gap` 从小到大排序。
  - 仅当两端点未被占用（`('e', i)`、`('s', j)`）且两根曲线 `a = root(i)` 与 `b = root(j)` **不在任何其他窗口同时出现**时才合并：
    $$\text{windows}(a) \cap \text{windows}(b) = \{t\}$$
- **1,000 口测试井实际效果**：在 **46** 口井内完成 **51** 次可靠合并。

---

### 2. 第二步：跨模型独立漏线恢复（`votes`，[`src/recovery.py`](src/recovery.py)）

将主预测（`main`）与辅助预测（`second`，纵向 `+0.5 px` 对齐）分别投影到每个 1,600 px 窗口内的 **400 个 4 行深度格**（`bin = floor((y - 1600 * t) / 4)`），每格取横向均值 `x`（无点处记为 `NaN`）。

1. **候选提取（`suggest(main, second)`）**：
   - 取相邻窗口 `[t-2, t-1, t+1, t+2]` 的长曲线数（有效格 `> 165`）中位数作为期望条数 `target`。
   - 仅处理**密集窗口**：`max(target, n_main_long, n_aux_long) >= 5`。
   - 计算缺口 `deficit = target - n_main_long` 与辅助领先数 `lead = n_aux_long - n_main_long`。
   - 仅当辅助曲线 `j`（有效格 `m[j] >= 220`）同时满足以下条件时入选：
     - **低重合度**：与主预测中每条较长曲线（`n >= 90`）在重叠格上距 `<= 9 px` 的比例均 `<= 0.55`。
     - **高新颖度**：至少 `30%` 的有效格与**所有**主曲线距离 `> 12 px`。
     - **组内去重**：与同窗先入选辅助曲线距 `< 10 px` 的重合比例 `<= 60%`。
   - 按 `(邻窗端点匹配数, 新颖度, 有效格跨度, j)` 降序排名。
2. **预处理对齐（[`src/h20_pipeline.py`](src/h20_pipeline.py) 中的 `prepare_aux_hints()`）**：
   - 预筛 `rank < 2`、`rank < deficit`、`novelty > 0.4`、`span >= 250`，再执行与主预测完全一致的 D 版预处理（`gaps` → `wide` → `tiny+same+long+mix`）。
3. **最终严格投票门槛（`supplement(curves, hints, 'votes')`）**：
   - 必须**同时**得到邻窗计数缺口和独立模型多出条数的支持：
     $$\text{rank} < \min(\text{deficit},\; \text{lead}), \quad \text{rank} < 2, \quad \text{novelty} > 0.55, \quad \text{span} \ge 310$$
   - 保留原有空白断点：入选片段按 `y` 排序后直接追加，不强行跨空隙连线。
- **1,000 口测试井实际效果**：从 4,176 个初选候选中精选补回 **236** 条独立曲线，涉及 **106** 口井。

---

### 3. 第三步：多尺度采样极值转折恢复（`multi`，[`src/optimize.py`](src/optimize.py)）

仅作用于规则采样片段（`len(a) >= 8` 且超过 `80%` 的相邻深度步长 `dy` 等于 `4` 或 `2`）。对满足 `dy_{i-1} = dy_i = step` 的内部点 `i`：

$$x_i' = x_i + \operatorname{clip}\!\Bigl(0.09\,\underbrace{(2x_i - x_{i-1} - x_{i+1})}_{\text{1 步曲率项}} + 0.03\,\underbrace{(2x_i - x_{i-2} - x_{i+2})}_{\text{2 步曲率项}},\; -1.65,\; +1.65\Bigr)$$

（2 步曲率项作用于 `i ∈ [2, n - 3]`。）修正量为**正号**，可将 2 px / 4 px 稀疏采样造成的转角变钝轻微向外推回，同时保持深度坐标 `y` 不变并四舍五入至 `0.001 px`。

---

### 4. 第四步：密集笔画成对边缘内收（`edge`，[`src/separation.py`](src/separation.py)）

仅作用于存在同深度多点采样的密集笔画（`len(unique_y_runs) <= 0.98 * len(a)`）。对每个深度行区间 `[u, v]`：

- 用 25 点滑动均值计算局部重复采样密度 `freq = uniform_filter1d(u != v, size=25)`。
- 仅在 `u != v` 且 `freq > 0.24` 的位置激活修正。
- 结合 5 点平滑切线斜率 `k` 计算垂直于曲线的有效宽度 `width = |x_v - x_u| / hypot(1, k)`。
- 保持深度 `y` 不变（`dy = 0`），将成对左右端点向中心线收缩：
  $$\Delta x = \operatorname{clip}\bigl((\text{width} - 5) \cdot 0.22,\; 0,\; 1.2\bigr)$$
  即 `x_u += s * Δx`、`x_v -= s * Δx`（`s = sign(x_v - x_u)`）。

- **第 3、4 步在 1,000 口测试井上的总改动**：共调整 **52,723,643** 个顶点（全量共 **247,416,083** 个顶点）。

---

## 验证与消融结果

在 24 口整井复核集（4 套代理预测配置，基准 `D = 0.855798`）上的逐项消融（10,000 次整井 Bootstrap 重抽样）：

| 对照项 | 24 口整井均差 | 95% Bootstrap 区间 | 10 口密集井均差 |
|---|---:|---:|---:|
| **`H20` 相对 `D`（完整方案）** | **`+0.001232`**（`0.857030`） | `[+0.000369, +0.002392]` | **`+0.002689`**（9 升 / 1 降） |
| 仅改定位（`multi + edge` vs `D`） | `+0.000271` | `[+0.000088, +0.000508]` | `+0.000382` |
| 加入碎片合并（`H20` vs `H20_no_join`） | **`+0.000947`** | `[+0.000156, +0.002027]` | **`+0.002272`** |
| 加入跨模型补线（`H20` vs `H20_no_add`） | `+0.000015` | `[-0.000124, +0.000135]` | `+0.000035` |

- 在与原 94 井无交集的 **40 口新井局部窗口** 上，`H20` 平均提高 **`+0.005976`**（33 升 / 7 降；其中 14 口密集井 **`+0.003203`**）。
- **密集复核井（10 口）损失分解**（`H20 = 0.740991`）：
  - 若现有配对全部精确定位 → `0.784371`（`+0.043380`）。
  - 若固定每窗预测条数并重新最优配对 → `0.816330`（`+0.031959`）。
  - 剩余来自条数偏差（`2 * min(G, P) / (G + P)`）→ `0.183670`。

---

## 仓库结构

```text
rogii-wellbore-curves-recognition/
├── src/
│   ├── h20_pipeline.py    # H20 端到端入口（preprocess_base_d、prepare_aux_hints、run_h20）
│   ├── policies.py        # 最终策略定义：H = 'wide+votes+multi+edge'
│   ├── optimize.py        # 多尺度采样极值恢复（'multi'）与 revise() 调度器
│   ├── separation.py      # 窗口切分、互补碎片连接（'wide'）与密集边缘内收（'edge'）
│   ├── recovery.py        # 跨模型深度剖面候选提取与投票门槛（'votes'）
│   ├── geometry.py        # 基础预处理：initial/dense 断点接续与 'wide' 折返修正
│   ├── methods.py         # D 版基础几何集成（'tiny+same+long+mix'）
│   └── metric.py          # 官方 1,600 px Curve-PQ 评测器与折线解析器
├── tests/
│   └── test_h20.py        # 覆盖 H20 全部阶段与官方解析校验的单元测试
├── README.md              # 英文主文档
├── README_zh.md           # 中文文档
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 运行全部 H20 单元测试
python -m unittest discover -s tests -p "test_*.py" -v
```

```python
import sys
sys.path.insert(0, "src")

from h20_pipeline import run_h20

# base_curves: list[list[np.ndarray]]，单口井的 D 版预处理折线（每段形状 (N, 2) [x, y]）
# aux_curves:  可选，独立辅助模型的原始折线，用于密集窗口漏线恢复
curves_h20, (merges, added_tracks, modified_vertices) = run_h20(
    base_curves,
    aux_curves=aux_curves,
)
```

---

## 开源致谢

`H20` 之前的上游推理与训练基线（`59986757`）基于 [MatveyVarfolomeev](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing) 发布的 Apache-2.0 公开方案。独立补线辅助源（`59940903`）来自我们自研的 ResNet34-UNet 像素嵌入模型，参考了 [Simon Makumi](https://www.kaggle.com/code/mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999) 与 [Aeterna Research (`1f4aa49`)](https://github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition/tree/1f4aa49)。
