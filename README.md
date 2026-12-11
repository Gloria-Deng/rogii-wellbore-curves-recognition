# 测井曲线图像实例分割与轨迹重构（ROGII Wellbore Curve Tracing）

**Kaggle ROGII Wellbore Curves Recognition** 独立计算机视觉与几何重构工程。从扫描超长测井栅格图像中精确分离紧密并行与交叉的油气测井曲线并重建全井连续折线，按官方 1,600 像素深度窗口匹配指标 **Curve-PQ** 评估。

---

## 核心实验与榜单成绩

| 模型与解码配置 | 48 井留出验证 Curve-PQ | 公开榜 Curve-PQ | 提交编号 |
|---|---|---|---|
| `m5a_ema` + `NR200 / GAP600 / THR90 / ABSORB=0` 解码器 | **0.75933** | **0.7514** | `59611082` |
| 前代 `m2` + 深度区间学习筛选 (`learned_recall`) | 0.7249 | 0.7490 | `59463101` |
| `m5a_ema` + `c1`（`NR45 / GAP300 / THR90 / ABSORB=0`） | 0.74947 | 0.7416 | `59559795` |

---

## 原创视觉与解码架构

1. **多尺度 ResNet34-UNet 像素嵌入与邻近排斥训练（`src/train4_k.py`、`src/train5_k.py`）**：
   - 采用 7 通道前景预测与高维实例嵌入输出联合架构，损失函数联合 **BCE + Dice** 与实例 **Pull/Push 判别嵌入损失**；
   - 在 `train5_k.py` 中对空间紧邻并行带显著加权实例排斥惩罚（`EMA` 平滑权重保存），定向缓解紧密并行曲束混叠。
2. **断点桥接感知嵌入解码器（`src/embedding_decoder.py`）**：
   - 将像素概率图阈值游程中心作为拓扑节点，结合嵌入式特征距离门控（`EMB_T`）与大半径碎片桥接（`NEAR_R=200`, `GAP_MAX=600`）；
   - 关闭盲目按长度强制吞并启发（`ABSORB=0`）并降低阈值至 `THR=90`，显著将 48 井配对召回与公开分从 `0.7269` 抬升至 **`0.7514`**。
3. **逐行斜率追踪与几何后处理链（`src/tracer2.py`、`src/smooth_curve.py`、`src/prune_len.py`、`src/merge_frag.py`）**：
   - 实现面向局部线性连续性的逐行贪心斜率追踪对照与曲率平滑、过短假阳剪枝（`prune_len`）及千井提交 ID/格式严格校验器（`verify_ids.py`, `verify_sub.py`, `results.py`）。
4. **深度区间筛选回归与官方 Curve-PQ 度量库（`src/select_curves.py`、`src/metric.py`）**：
   - 利用匈牙利最优匹配与每井 300 条上限仿真评估深度局部曲线保留增益，确保本地验证与线上测试排序一致性。

---

## 仓库结构

```text
rogii-wellbore-curves-recognition/
├── src/
│   ├── train4_k.py / train5_k.py  # ResNet34-UNet 7通道语义与邻近排斥嵌入 DDP 训练器
│   ├── embedding_decoder.py       # 概率游程与嵌入门控并查集桥接解码器 (NR200/GAP600)
│   ├── tracer2.py                 # 逐行斜率预测追踪对照实验
│   ├── select_curves.py           # 深度区间曲线质量学习筛选器
│   ├── fquality.py / smooth_curve.py / merge_frag.py / prune_len.py  # 质量诊断与曲线后处理
│   ├── metric.py                  # 官方 1,600 px 深度窗 Curve-PQ 评测引擎
│   └── results.py / verify_sub.py / verify_ids.py  # 千井归档打包与严格格式校验
├── tests/
│   └── test_decoder.py
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 运行嵌入解码器并轨分离单元测试
python -m unittest discover -s tests -p "test_*.py" -v

# 2. 对已有千井预测压缩包执行严格格式与 ID 校验
python src/verify_sub.py outputs/submission.csv.zip
```
