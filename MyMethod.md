# 一、任务定义

接收图片 $V$，问题 $q$，要求输出回答文本序列 $\{ans_t\}_{t=1}^T$，$T$ 为答案长度。

# 二、管线架构

包括一次性的模型选层和逐题执行的对比解码。

记模型参数为 $\theta$，文本解码器包含 $L$ 层，每层有 $H$ 个注意力头，隐状态维度为 $d$。两阶段均使用与 Base 相同的 QA prompt 模板，记为 $P(q)$。

## 1. 选层

取 TextVQA 的前 100 道题目进行选层：

$$
\mathcal D_{\mathrm{prof}}=\{(V_i,q_i,a_i,\mathcal B_i)\}_{i=1}^{100}
$$

其中，$a_i$ 是该题第一个可分词的非空参考答案，$\mathcal B_i$ 是证据框集合。我们将证据框投影到模型输入图像，将与证据区域有像素交集的 patch 标记为证据 token，记这些 token 在完整 prompt 中的位置组成集合 $\mathcal E_i$。目标 $y_i$ 取 $a_i$ 去除首尾空白后、不添加特殊符号进行分词所得的第一个 token。

**逐层进行局部证据 knockout。** 记样本 $i$ 的完整 prompt 长度为 $n_i$，第 $l$ 层、第 $h$ 个头的正常注意力为 $A_i^{(l,h)}$。我们仅修改最后一个 prompt 位置对证据 token 的注意力，将对应的 softmax 前分数设为 $-\infty$，并在剩余位置上重新归一化。等价地，修改后的最后一行是

$$
\widetilde A_{i,n_i,k}^{(l,h)}=
\begin{cases}
0, & k\in\mathcal E_i,\\[4pt]
\displaystyle
\frac{A_{i,n_i,k}^{(l,h)}}
{\sum_{u\notin\mathcal E_i}A_{i,n_i,u}^{(l,h)}},
& k\notin\mathcal E_i.
\end{cases}
$$

该操作作用于当前层的所有注意力头，保留其他 query 的注意力。它切断的是当前层最后一个 query 直接读取证据 token 的通路，但之前已编码进残差流的信息仍保留在输入中。

记 $\mathbf H_i^{(0)}$ 为模型输入的 embedding，$F_l$ 为完整的第 $l$ 个解码器 block（包含注意力、残差连接和前馈网络），$F_l^{\setminus\mathcal E_i}$ 为应用上述 knockout 后的同一个 block。两个分支始终接收相同的正常输入：

$$
\mathbf H_i^{(l)}=F_l(\mathbf H_i^{(l-1)}),\qquad
\widetilde{\mathbf H}_i^{(l)}
=F_l^{\setminus\mathcal E_i}(\mathbf H_i^{(l-1)}).
$$

其中，$\mathbf H_i^{(l)}\in\mathbb R^{n_i\times d}$ 是正常输出，$\widetilde{\mathbf H}_i^{(l)}$ 仅用于当前层的配对测量。

**通过 logit lens 读取答案证据强度。** 我们取两个分支最后一个 prompt 位置的隐状态，分别经过模型的最终归一化层 $\operatorname{Norm}_f$ 和输出矩阵 $W_U$：

$$
\mathbf z_i^{(l)}
=W_U\operatorname{Norm}_f(\mathbf H_{i,n_i}^{(l)}),\qquad
\widetilde{\mathbf z}_i^{(l)}
=W_U\operatorname{Norm}_f(\widetilde{\mathbf H}_{i,n_i}^{(l)}).
$$

这里读取的是各 block 的原始输出，因此包括最后一个 block 在内，都需要经过最终归一化层。对于当前 Qwen2.5-VL-7B，该层为 RMSNorm。我们以保留全部原始输入与局部抹去证据后的目标 token logit 差值定义样本级分数，并在有效诊断集上取平均：

$$
\Delta_{i,l}
=\mathbf z_i^{(l)}[y_i]-\widetilde{\mathbf z}_i^{(l)}[y_i],\qquad
S_l=\frac{1}{m}\sum_{i=1}^{m}\Delta_{i,l}.
$$

正的 $\Delta_{i,l}$ 表示，在这次局部比较中，切断证据读取会降低目标 token 的 logit。

**保留分数最高的 10% 层。** 我们按 $S_l$ 降序排序，选出

$$
K=\lceil 0.1L\rceil,\qquad
\mathcal L^\star=\operatorname{TopK}_{l\in\{1,\ldots,L\}}S_l.
$$

分数相同时，优先选择序号较小的层。Qwen2.5-VL-7B 是 28 层模型，因此 $K=3$。选出的层集合固定保存，供后续四个数据集的 QA 复用。

**新选层机制的优势**：原本的选层依据是 AUROC，但是它：

- 通过注意力分数判断是否有足够的视觉信息，但注意力分数高并不代表模型真正能利用它

因此我们换成了 knockout + logit lens 的组合，它通过抹去证据区域，与原先做差，来判断这一层有多少 **可以利用的** 证据信息。

## 2. 对比解码

对于每个输入 $(V,q)$，我们先在原图与 $P(q)$ 上进行一次正常前向，提取最后一个 prompt 位置的注意力。记该位置为 $n$，图像包含 $N_v$ 个视觉 token，第 $j$ 个视觉 token 在完整 prompt 中的位置为 $\pi(j)$。我们对选中层和所有注意力头取平均，得到

$$
r_j=\frac{1}{|\mathcal L^\star|H}
\sum_{l\in\mathcal L^\star}\sum_{h=1}^{H}
A_{n,\pi(j)}^{(l,h)},\qquad j=1,\ldots,N_v.
$$

**构造低注意力视觉分支。** 记视觉编码与多模态合并后、进入文本解码器前的视觉嵌入为

$$
\mathbf V=\Phi_\theta(V)
=(\mathbf v_1,\ldots,\mathbf v_{N_v}),\qquad
\mathbf v_j\in\mathbb R^d.
$$

我们以当前图片所有视觉 token 的平均注意力作为阈值，仅保留严格低于阈值的视觉嵌入：

$$
\tau=\frac{1}{N_v}\sum_{j=1}^{N_v}r_j,\qquad
m_j=\mathbb 1[r_j<\tau],\qquad
\mathbf v_j^\star=m_j\mathbf v_j,\qquad
\mathbf V^\star=(\mathbf v_1^\star,\ldots,\mathbf v_{N_v}^\star).
$$

因此，注意力大于或等于均值的视觉 embedding 被置零。操作位置是视觉 embedding 层，掩码在回答前计算一次，在整个生成过程中固定。

**在相同答案前缀上计算两个分布。** 在生成第 $t$ 个 token 时，两分支共享已经选出的答案前缀 $ans_{<t}=(ans_1,\ldots,ans_{t-1})$，分别从模型最终输出层得到

$$
p_t(w)=p_\theta(w\mid\mathbf V,P(q),ans_{<t}),\qquad
p_t^\star(w)=p_\theta(w\mid\mathbf V^\star,P(q),ans_{<t}),
\qquad w\in\mathcal W,
$$

其中 $\mathcal W$ 为模型词表。

**执行带候选截断的对比解码。** 我们组合两个分支的 log-probability，定义候选 token 的对比分数为

$$
c_t(w)=(1+\alpha)\log p_t(w)-\alpha\log p_t^\star(w)
=\log p_t(w)+\alpha\log\frac{p_t(w)}{p_t^\star(w)}.
$$

该分数提高原始视觉分支相较偏置分支更支持的候选词的相对权重，本实验中 $\alpha=3$。为避免放大原始分支几乎不支持的词，我们只保留原始分支认为足够可能的候选：

$$
\mathcal C_t
=\left\{w\in\mathcal W:
p_t(w)\geq\beta\max_{u\in\mathcal W}p_t(u)\right\}
$$

本实验中 $\beta=0.1$。截断后的生成分布为

$$
\widehat p_t(w)=
\begin{cases}
\displaystyle\frac{\exp(c_t(w))}
{\sum_{u\in\mathcal C_t}\exp(c_t(u))},
& w\in\mathcal C_t,\\[6pt]
0, & w\notin\mathcal C_t.
\end{cases}
$$

默认模式按 $ans_t\sim\widehat p_t$ 采样，对应结果表中的 `const`，如果设置 `--greedy`，就会取最大可能值 $ans_t=\arg\max_{w\in\mathcal C_t}c_t(w)$，对应 `const+greedy`。

总结一下，在选层阶段输出固定的 $\mathcal L^\star$ 以后，回答阶段的数据流及逐 token 生成过程可写为

$$
\begin{aligned}
(V,q;\mathcal L^\star)
&\longrightarrow \{r_j\}_{j=1}^{N_v}
\longrightarrow (\tau,\{m_j\}_{j=1}^{N_v})
\longrightarrow (\mathbf V,\mathbf V^\star),\\
(\mathbf V,\mathbf V^\star,P(q),ans_{<t})
&\longrightarrow (p_t,p_t^\star)
\longrightarrow \widehat p_t
\longrightarrow ans_t,\qquad t=1,\ldots,T.
\end{aligned}
$$

**新 QA 机制的优势**：原先的 QA 只对模型进行掩码。我们关注到，既然 attention 层能够反映哪些视觉信息是值得使用的（论文结论 2/3），那么可以利用它创造加强幻觉条件，从而可以使用对比解码方式（VCD 等方法）进行分析。我们把证据区域去掉，让模型只能根据无关背景以及语言先验进行猜测，从而放大幻觉，再根据增大幻觉带来的 logits 变化来得到正确答案。

# 三、结果汇报

EM

|method|textvqa|docvqa|sroie|infographicsvqa|
|:--|:-:|:-:|:-:|:-:|
|base|76.05|63.96|52.04|53.06|
|inst|78.71|63.85|44.02|55.28|
|vea|78.14|63.65|42.57|56.67|
|sad|78.33|64.30|49.85|50.00|
|sad+greedy|78.33|64.86|50.44|51.39|
|sad+per-sample|77.19|64.30|50.87|52.22|
|vcd|68.63|58.56|44.75|47.22|
|icd|72.62|62.50|47.08|51.94|

f1

|method|textvqa|docvqa|sroie|infographicsvqa|
|:--|:-:|:-:|:-:|:-:|
|base|60.21|60.28|65.16|51.43|
|inst|77.27|68.68|61.68|56.68|
|vea|76.14|70.65|59.89|57.43|
|sad|67.50|64.71|64.17|48.22|
|sad+greedy|69.10|65.99|65.73|50.37|
|sad+per-sample|68.43|65.26|65.62|50.87|
|vcd|61.74|54.93|57.23|46.20|
|icd|66.26|66.01|63.23|51.94|

# 四、结果复现

```bash
# 原版实现
python scripts/run_qa.py \
  --model qwen2.5-vl-7b \
  --datasets textvqa docvqa sroie infographicsvqa \
  --data-root "$HOME/datasets/vea_eval" \
  --methods base inst vea \
  --profile results/profiles/qwen2.5-vl-7b.json \
  --device cuda:0 \
  --dtype bfloat16 \
  --max-pixels 262144 \
  --max-new-tokens 50 \
  --output-dir results/qa
```

```bash
# Our Method
python scripts/run_knockout_qa.py \
  --model qwen2.5-vl-7b \
  --profile results/profiles_knockout/qwen2.5-vl-7b.json \
  --datasets textvqa docvqa sroie infographicsvqa \
  --data-root "$HOME/datasets/vea_eval" \
  --device cuda:0 \
  --dtype bfloat16 \
  --max-pixels 262144 \
  --max-new-tokens 50 \
  --contrastive-alpha 3 \
  --contrastive-beta 0.1 \
  --greedy \
  --output-dir results/qa_knockout_cd_greedy
```

# 五、后续展望

1. 目前的幻觉先验通过自动选层的注意力获得。然而，该先验的前提是原论文的结论 2/3。这可能不是一个很充足的先验。我们会考虑对 base 模型做更多研究，尝试找出更加可靠的先验
2. 目前的方法在 infographicsvqa 测试集上较为落后。我们会考虑结合该测试集的特点，进一步思考优化方案
3. 目前我们仅在 Qwen2.5-VL-7B 模型上进行大量实验。我们希望在该模型上取得稳定进展后，再泛化到更多的模型，以及更多的测试集上