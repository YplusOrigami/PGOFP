# Best-of-κ条件生成策略技术框架

本方案训练一个可调节筛选强度的连续动作生成器。在给定状态$s$时，输入$\kappa=1$复现参考策略，输入$\kappa=n$近似“从参考策略抽$n$个动作并执行最高分动作”的分布。单步版本用一次生成网络求值完成动作采样。

首版使用冻结的参考策略与评分函数，在解析双峰任务中验证多档条件与单步生成，再用固定数据集评估离线策略提取。在线版沿用同一个动作目标采样器，每轮更新参考策略与Critic。本文件记录算法设计和验收标准，实验结果待测。

## 1. 模块与符号

| 符号或接口 | 职责 |
|---|---|
| $\mu_i(\cdot\mid s)$ | 第$i$轮的参考动作分布，提供候选抽样。可以由现有控制器、动作空间上的简单分布或旧Actor实现 |
| $q_i(s,a)$ | 冻结的动作评分。解析任务使用已知$q$，RL中用Critic$\widehat Q^{\mu_i}$ |
| $\nu_{i,\kappa}(\cdot\mid s)$ | 对$\mu_i$执行强度$\kappa$的理想目标分布 |
| $G_{\theta_i}(s,z,\kappa)$ | 第$i$轮的条件生成器。$z\sim\mathcal N(0,I_{d_a})$，生成动作的分布记为$\pi_{i,\kappa}$ |
| $\mathcal K_{\rm train}$ | 生成器看到的训练强度。对同一状态构造多个档位的标签 |
| $\kappa_{i-1}^{\rm exec}$ | 旧Actor的实际部署档位，决定第$i$轮从旧Actor的哪一档抽取候选 |
| $\kappa_i^{\rm exec}$ | 新Actor训练后选定的部署档位，决定下一轮的参考策略 |

环境时间步用$h$表示，生成时间用$t\in[0,1]$表示。参考策略需要提供动作样本。训练生成器时，环境奖励通过Critic影响动作标签，网络条件输入为$s$和$\kappa$。

## 2. Best-of-κ目标分布

### 2.1 从整数候选数推广到连续强度

固定$s$，暂略轮次下标。令

$$
F_s(y)=\Pr_{A\sim\mu(\cdot\mid s)}[q(s,A)\le y],
\qquad
U_s(a)=F_s(q(s,a)).
$$

先假设评分分布连续。若$A\sim\mu$，则$U_s(A)\sim\mathrm{Unif}(0,1)$。从$n$个独立候选中选最高分时，获选动作的百分位CDF为$u^n$。给定某个候选等于$a$，它成为赢家的概率为$U_s(a)^{n-1}$。对$n$个候选位置求和，得到Best-of-$n$的动作分布。

对任意实数$\kappa\ge1$，$u^\kappa$仍为合法CDF，密度为$\kappa u^{\kappa-1}$。于是定义

$$
\boxed{
\nu_\kappa(da\mid s)
=
\kappa\,U_s(a)^{\kappa-1}\mu(da\mid s).
}
$$

权重在$\mu$下的期望为$\int_0^1\kappa u^{\kappa-1}\,du=1$。这个变换把百分位分布改为$\mathrm{Beta}(\kappa,1)$，保留同一得分下的相对动作概率。因此

$$
\Pr_{\nu_\kappa}(q(s,A)\le y)=F_s(y)^\kappa.
$$

输入$\kappa=1$得到$\mu$。随着$\kappa$增大，评分分布按一阶随机占优向高分移动。对连续评分，落入参考策略高分半区的理论概率在$\kappa=1,2,4$时分别为$0.5,0.75,0.9375$。

### 2.2 并列、组合律与KL

评分有原子时，用独立$B\sim\mathrm{Unif}(0,1)$在同分区间内随机排序。给定$y=q(s,a)$，其随机百分位为

$$
U=F_s(y^-)+B\bigl(F_s(y)-F_s(y^-)\bigr).
$$

在$(a,B)$上按$\kappa U^{\kappa-1}$重加权，再边缘化$B$，就得到动作目标。在评分为$y$的原子处，动作权重为$\bigl(F_s(y)^\kappa-F_s(y^-)^\kappa\bigr)/\bigl(F_s(y)-F_s(y^-)\bigr)$。有限候选池直接对同分候选随机打破并列。所有评分相同时，随机筛选的动作分布保持为$\mu$。

固定$q$，记改进算子为$\mathcal B_\kappa^q$。两次改进满足

$$
\mathcal B_\lambda^q\!\left(\mathcal B_\kappa^q(\mu)\right)
=\mathcal B_{\lambda\kappa}^q(\mu).
$$

评分CDF依次变为$F_s^\kappa$和$F_s^{\kappa\lambda}$，在同分动作内部的条件分布保持一致。若要求CDF变换$T_\kappa$连续并满足上述组合律，整数关系$T_n(u)=u^n$给出$T_{m/n}(u^n)=u^m$。先确定有理数$\kappa$，再用连续性确定全部$\kappa\ge1$。

在连续评分的理想目标下，

$$
d(\kappa)=D_{\rm KL}(\nu_\kappa\|\mu)
=\log\kappa-1+\frac{1}{\kappa},
$$

因为$\mathbb E_{\mathrm{Beta}(\kappa,1)}[\log U]=-1/\kappa$。有并列时，这个式子是动作边缘KL的上界，由$(a,B)$上的KL经边缘化得到。$d(2)\approx0.193$，$d(4)\approx0.636$。这些量可以为理想目标规定单轮偏移预算。实际生成器与目标的失配需要单独测量。

### 2.3 理想策略改进与近似误差

在折扣MDP中，取$q=Q^\mu$并假设回报有界。对于每个状态，理想筛选满足

$$
(T^{\nu_\kappa}V^\mu)(s)
=\mathbb E_{a\sim\nu_\kappa}[Q^\mu(s,a)]
\ge \mathbb E_{a\sim\mu}[Q^\mu(s,a)]
=V^\mu(s).
$$

由Bellman算子的单调性和压缩性，$V^{\nu_\kappa}\ge V^\mu$。状态依赖的$\kappa(s)\ge1$也适用。该结论比较每个档位与同一个旧策略。档位之间的实际长期回报需要另行评估。

实际训练使用$\hat q=\widehat Q^\mu$并得到$\pi_{\theta,\kappa}$。令$\hat\nu_\kappa$为依据$\hat q$构造的目标，$\hat g_\kappa=\mathbb E_{\hat\nu_\kappa}\hat q-\mathbb E_\mu\hat q$。若$|\hat q-Q^\mu|\le\epsilon_s$在参考支持集上成立，且真实$Q^\mu(s,\cdot)$为$L_s$-Lipschitz，则同一状态下有

$$
\mathbb E_{\pi_{\theta,\kappa}} Q^\mu-\mathbb E_\mu Q^\mu
\ \ge\
\hat g_\kappa-\epsilon_s\sqrt{2d(\kappa)}
-L_s W_1(\pi_{\theta,\kappa},\hat\nu_\kappa).
$$

第一项误差利用$\hat\nu_\kappa\ll\mu$与Pinsker不等式控制两分布下Critic误差期望之差。第二项利用$Q^\mu$的Lipschitz性控制生成误差。这个下界说明了要分开测Critic排序可靠度和Actor拟合误差。实验中需要独立数据才能校准$\epsilon_s$，Critic集成的分歧可以作为诊断量。

## 3. 构造同状态、多强度训练数据

### 3.1 整数档位

对每个训练状态$s$，从冻结的$\mu_i(\cdot\mid s)$独立抽取$M$个候选，用冻结的$q_i$批量评分。对每个$n\in\mathcal K_{\rm train}$，在前$n$个候选里选赢家。每个前缀的边缘分布都是$n$次独立抽样，因此各档标签精确对应其整数目标。档位共享候选和评分计算，同组标签有相关性。

```python
for state in sample_training_states(batch_size):
    candidates = reference.sample(state, count=M)
    values = critic.score(state, candidates)
    tie_keys = random_uniform(count=M)

    for kappa in integer_strengths:
        winner = max(
            range(kappa),
            key=lambda index: (values[index], tie_keys[index]),
        )
        yield state, kappa, candidates[winner]
```

同一状态构造多档标签，避免训练强度与状态分布混在一起。可以定期重采候选，防止同一组赢家被模型记忆。候选只调用Critic。真实转移数据用于训练Critic和抽取状态。

### 3.2 实数档位

将$M$个候选按低分到高分排成$a_{(1)},\ldots,a_{(M)}$。抽$V\sim\mathrm{Unif}(0,1)$后，选

$$
a^*_\kappa=a_{(\lceil M V^{1/\kappa}\rceil)},\qquad
\Pr(\text{取第}j\text{名}\mid\text{候选池})
=\left(\frac{j}{M}\right)^\kappa-\left(\frac{j-1}{M}\right)^\kappa.
$$

这对候选池的经验分布是精确采样，对原始$\mu_i$是有限池近似。整数对照仍用前缀最大值。验证连续性时，先在几个整数档训练并检验未见档位，再用较大池覆盖连续训练范围。对同一状态共享排序结果，独立抽取各档所需的$V$。当$\kappa$接近或超过$M$时，多个高强度档容易频繁选中同一个池内最大值。通过提高$M$并对照理论CDF检查这种误差。

## 4. 条件Actor与单步生成

Actor每条训练记录为$(s,\kappa,a^*_\kappa)$。先用小MLP，将$s$、带噪动作、时间特征和$c(\kappa)=\log\kappa/\log\kappa_{\max}$拼接。保存每份Actor快照的状态归一化统计、动作缩放和$\kappa_{\max}$，部署和下一轮参考采样均沿用该配置。

对有界动作，将环境动作线性归一化到$[-1,1]^{d_a}$。若生成器使用`tanh`输出，可先把归一化目标截到$[-1+\eta,1-\eta]$，再用`atanh`得到生成空间的终点$y^*_\kappa$。生成后统一用`tanh`和反缩放还原成环境动作。候选评分和评估都使用还原后的实际动作，记录边界裁剪比例。

### 4.1 多步Flow Matching基线

独立采样$z\sim\mathcal N(0,I)$与$t\sim\mathrm{Unif}(0,1)$，构造

$$
x_t=(1-t)z+t y^*_\kappa,\qquad
\mathcal L_{\rm FM}
=\mathbb E\|v_\theta(x_t,t,s,c(\kappa))-(y^*_\kappa-z)\|_2^2.
$$

生成时从$x_0=z$积分到$x_1$。理想速度在$t=0$的端点取值为$\mathbb E[y^*_\kappa\mid s,\kappa]-z$。用普通FM速度直接做整段的一步Euler会得到条件均值，因此多步基线用ODE积分来评估分布拟合。

### 4.2 MeanFlow单步版本

复用相同的目标动作。这里沿用MeanFlow的数据到噪声时间约定，定义$x_t=(1-t)y^*_\kappa+t z$。均匀抽两个时间，排序得到$0\le r\le t\le1$。令$u_\theta(x_t,r,t,s,c)$表示区间$[r,t]$的平均速度，配对速度为$e=z-y^*_\kappa$。条件$s,c$在时间微分中固定。训练目标使用Jacobian向量积（JVP）。

$$
\begin{aligned}
D_{\rm path}u_\theta
&=\operatorname{JVP}_{(x_t,r,t)}[u_\theta]\,(e,0,1),\\
u_{\rm tgt}&=e-(t-r)D_{\rm path}u_\theta,\\
\mathcal L_{\rm MF}
&=\mathbb E\|u_\theta(x_t,r,t,s,c)-\operatorname{stopgrad}(u_{\rm tgt})\|_2^2.
\end{aligned}
$$

单步采样输出$y=z-u_\theta(z,0,1,s,c(\kappa))$，再还原环境动作。训练时可将一部分样本设为$r=t$作为瞬时速度监督。MeanFlow和多步FM共用状态、候选评分和标签采样协议，推理时分别记录生成网络求值次数和时延。参见[Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447)。

## 5. 离线策略提取

1. 固定转移数据集$\mathcal D=\{(s_h,a_h,r_h,s_{h+1},d_h)\}$，按轨迹划分训练和验证数据。$\mu$可直接使用已有控制器，也可以从$\mathcal D$做行为克隆。
2. 拟合$\widehat Q^\mu$。对固定参考策略，首版可使用拟合Q评估（Fitted Q Evaluation, FQE）。对下一状态采样$a'_1,\ldots,a'_L\sim\mu(\cdot\mid s')$，构造下面的Bellman目标。

   $$
   y_Q=r+\gamma(1-d)\frac{1}{L}\sum_{\ell=1}^L Q_{\bar\phi}(s',a'_\ell).
   $$

   $d$表示真正终止，时间上限截断按任务的bootstrap约定处理。训练Critic后冻结其参数。
3. 从$\mathcal D$取状态，用第3节的采样器构造标签，分别训练多步FM和单步MeanFlow。对固定状态与多个强度采样，检查相对于直接Best-of-$n$的分布误差。
4. 纯离线条件下预先固定需要报告的强度，或用固定数据做离线策略评估。模型和超参数冻结后再进行环境评测。若使用额外rollout调参，单独记录这些交互。

离线实验中，参考策略的覆盖和Critic的排序误差会一起影响筛选。当生成器已复现教师分布但真实回报仍低时，先用同一批状态比较直接Best-of-$n$的环境表现，再判断Critic问题和生成问题。

## 6. 在线迭代与部署选档

初始化$\mu_0$为覆盖动作空间的探索策略。之后保存上一轮**实际部署的整个策略快照**。若上一轮部署的是$\pi_{i-1,4}$，本轮所有候选都从旧Actor输入$4$时的分布抽样。新Actor输入$1$的训练目标是复现这份旧分布，输入$2$的目标是对它执行一次新的Best-of-2。在旧Actor按状态选择档位的情形下，参考采样按快照中的同一选择规则执行。

第$i$轮按以下顺序执行。

1. 以$\mu_i$采集转移，并评估$\widehat Q^{\mu_i}$。使用回放时保留各数据版本，Bellman目标仍用当前$\mu_i$采样。
2. 冻结$\mu_i$、Critic和归一化配置。对每个状态构造$\mathcal K_{\rm train}=\{1,2,4\}$的标签，训练$G_{\theta_i}$。
3. 选择部署档位。固定强度对照取$\kappa_i^{\rm exec}=2$。自适应版本用相同的一组新初始状态种子，分别评估各档和旧策略。计算各档相对旧策略的配对回报差，先筛出提升置信下界大于零的档位，再在其中按平均回报选档。收益接近时优先较小强度，证据不足时沿用当前参考策略。各档评估交互计入总预算。
4. 将选中的执行策略设为$\mu_{i+1}$，保存Actor版本、执行档位或选档规则。下一轮继续从这个快照抽样。

用同一个Critic评价其理想筛选目标时，平均评分随$\kappa$增大。选档实验需要实际回报、独立价值评估或事先规定的偏移预算。可用$d(\kappa)\le\delta$筛选允许的理想目标档位再做评估。固定选$2$是基准设定。输入$\kappa$能改变生成分布的能力由多档监督学习得到，状态依赖的选档规则需要额外的决策依据。

### 6.1 条件退化和候选收缩

| 现象 | 诊断 | 处理 |
|---|---|---|
| 同轮各档的教师目标有差异，生成分布却接近 | 固定$s$比较各档生成评分CDF和教师CDF。检查同一状态是否进入了多个强度的训练批次 | 保持各档采样均衡，增加同状态的候选池重采样，核查条件输入及归一化 |
| 同轮连教师目标也趋同 | 记录参考候选的平均成对距离、动作模式覆盖、并列比例和评分跨度 | 保留较宽的探索分量，检查Critic分辨率 |
| 高档的预测评分提升，环境回报下降 | 对照直接Best-of-$n$与生成策略的实际回报，记录独立Critic的排序分歧 | 缩小部署强度或偏移预算，用真实评估选择档位 |

固定评分和精确拟合时，连续$i$轮使用Best-of-2等价于相对初始参考做Best-of-$2^i$。更新Critic会改变排序，候选支持和模式仍可能收缩。在线扩展可以将参考策略定义为$(1-\epsilon)\pi_{i-1,\kappa_{\rm exec}}+\epsilon\rho_{\rm expl}$，其中$\rho_{\rm expl}$为具有持续覆盖的探索策略。采样、价值评估和部署日志应记录实际采用的混合规则。相应的理想改进结论以这个混合参考为基准。

## 7. 实验与验收

### 7.1 解析双峰任务

设单状态动作空间为$[-2,2]$，参考策略均匀采样，真实评分为$q(a)=1-\bigl||a|-1\bigr|$。此时$q(A)\sim\mathrm{Unif}(0,1)$，可直接得到

$$
p_\kappa(a)=\frac{\kappa}{4}\bigl[1-\bigl||a|-1\bigr|\bigr]^{\kappa-1},
\quad
\mathbb E_{\nu_\kappa}[q(A)]=\frac{\kappa}{\kappa+1},
\quad
\Pr_{\nu_\kappa}(A>0)=\tfrac12.
$$

第一轮测试用$\{1,2,4,8,16\}$训练，分别测训练档和未见过的$\{3.5,6,12\}$。固定状态，用独立采样比较生成动作的评分CDF与$y^\kappa$，再比较动作CDF和两侧峰的概率质量。只保留右峰的生成器也可能复现评分CDF，动作分布必须单独验收。

建议首轮用每档至少4096次生成样本，将评分CDF的KS距离、两侧质量与理论值的绝对偏差均小于$0.05$作为原型诊断线。另做一个Critic误差压力测试，在$a=0$附近给代理评分加局部正偏差，同时保留$q$作为真实评分。观察$\kappa$增大时两条平均评分曲线的分离程度。

### 7.2 基线与控制实验

| 阶段 | 对照 | 主要问题 |
|---|---|---|
| 固定评分 | 参考$\mu$、直接Best-of-$n$、条件多步FM、条件MeanFlow | 各档能否拟合，连续强度能否插值，单步误差有多大 |
| 固定数据集 | 同一Critic和参考下的直接Best-of-$n$、只训练$\kappa=2$的单档Actor、多档Actor | 多档建模的效果、真实回报与候选评分误差 |
| 在线控制 | 固定$\kappa_{\rm exec}=2$、经rollout自适应选档、增加探索参考的版本 | 在等交互预算下的回报、候选覆盖和策略收缩 |
| 表达能力对照 | 共享训练标签的条件高斯混合策略与条件生成策略 | 在多峰及高维动作分布上，单步流模型是否有额外收益 |

先用一个MuJoCo连续控制任务做离线对照，再扩展到在线。各模型共用数据划分、状态与动作缩放、参考策略、评分函数和环境交互预算。初始配置可用三层宽度128或256的MLP。整数模式的候选数取$M=\max\mathcal K_{\rm train}$。连续模式可从$M=128$开始，并扫候选池大小检查尾部近似。

每轮至少记录以下指标。

- **分布拟合**。逐状态计算$\sup_y|\widehat F_{\pi_{\theta,\kappa}}(y\mid s)-F_s(y)^\kappa|$。非解析任务中，用与训练候选池独立的参考样本估计$F_s$。同时测动作空间误差与模式覆盖。
- **条件响应**。固定一组验证状态，比较各档评分CDF、平均分和动作分布。区分训练档、未见档以及随轮次变化的响应幅度。
- **实际控制**。记录各档环境回报、跨种子差异以及实际部署档位。在线记录累计交互步数，包含选档评估。
- **推理成本**。同设备、单状态下测动作生成时延中位数和P95。报告生成网络求值次数、Critic打分次数以及教师标签构造成本。
- **迭代稳定性**。记录参考快照、候选池大小、候选动作分散度、并列比例、边界裁剪比例和真实回报变化。

## 8. 研究主张与实现顺序

Best-of-$N$蒸馏已有先例。这里的实验问题是同一个连续控制Actor能否拟合**一族可校准的策略改进强度**，并在Critic排序不可靠时用部署选择改善回报与稳定性。参见[BOND: Aligning LLMs with Best-of-N Distillation](https://arxiv.org/abs/2407.14622)。

验收按以下顺序推进。

1. **验证采样器。** 整数前缀选择和连续经验分位选择均与可用的解析CDF对照。
2. **验证多档条件。** 多步FM在固定教师下还原评分和动作分布，并给出未见强度误差。
3. **验证单步代价。** MeanFlow复用标签和评估协议，在回报、分布误差与推理时延之间与直接筛选和多步FM比较。
4. **验证离线提取，再闭合在线循环。** 先用同一个Critic比较直接筛选与蒸馏。在线分别测试固定部署与自适应选档，并检查参考分布是否收缩。

实验报告中分别给出目标分布的解析性质、采样与模型拟合误差、真实环境回报。三项证据对应算子、生成器和RL循环三个层次。
