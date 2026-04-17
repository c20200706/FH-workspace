# DGCFR: Degradation-Guided Counterfactual Feature Restoration

DGCFR 是 [BaryIR](../README.md) 的即插即用扩展模块，通过**因果去混淆**解决图像复原中语义特征与退化模式之间的虚假相关问题，从而提升多退化类型图像复原的鲁棒性。

---

## 背景与动机

BaryIR 使用 Wasserstein 重心将退化特征分解为：

```
Z_source = Z_bary + Z_res
```

- `Z_bary`：退化无关的语义特征
- `Z_res`：退化残差特征

然而，`Z_bary` 中仍可能残留与退化类型相关的虚假相关性（spurious correlation）——例如，去雨任务中的图像往往包含更多户外场景，导致模型将"户外语义"与"雨纹退化"错误关联。DGCFR 通过反事实扩散与 Pearl 后门调整（backdoor adjustment）消除这一混淆效应。

---

## 核心思路

```
Z_res  ──►  DegradationEncoder  ──►  z_d (256-dim, 单位超球面)
                                          │
                                          ▼
                               CounterfactualDiffusion
                                          │
                                    z_d_cf (反事实退化码)
                                          │
                                          ▼
Z_bary ──►  DeconfoundingModule  ──►  Z_bary_deconf
              (Pearl 后门调整)
                                          │
                                          ▼
                                    复原图像输出
```

1. **DegradationEncoder**：将高维 `Z_res` [B, 384, 8, 8] 压缩为紧凑退化码 `z_d` [B, 256]，使用 VAE 风格的重参数化并投影到单位超球面。
2. **CounterfactualDiffusion**：在 `z_d` 空间训练 DDPM，通过 DDIM 采样生成 K 个反事实退化码 `z_d_cf`，覆盖其他退化类型的分布。
3. **DeconfoundingModule**：对 `Z_bary` 与 K 个反事实码做交叉注意力加权求和（Pearl 后门调整），消除退化类型对语义特征的混淆影响。

---

## 项目结构

```
v0/
├── __init__.py                          # 模块导出
├── dgcfr_wrapper.py                     # 主包装器，BaryIR_DGCFR
├── degradation_encoder.py               # VAE 风格退化编码器/解码器
├── cf_diffusion.py                      # 反事实扩散模型（DDPM/DDIM）
├── deconfounding.py                     # Pearl 后门调整模块
├── losses.py                            # 各阶段损失函数
├── trainer_dgcfr.py                     # 多阶段训练脚本
├── classify_semantics.py                # 语义类别分析工具
├── validate_dgcfr.ipynb                 # 完整流程验证 Notebook
├── imagenet_category_mapping.json       # ImageNet → 语义类别映射
└── semantic_classification_results.json # 数据集语义分析结果
```

---

## 四阶段训练流程

### Phase 1 — BaryIR 基线训练（外部）

标准 BaryIR 训练，获得 `Z_source`、`Z_bary`、`Z_res` 的分解能力。此阶段在父目录完成，DGCFR 从其 checkpoint 继续。

### Phase 2 — 退化编码器训练

训练 `DegradationEncoder` 将 `Z_res` 压缩为紧凑退化码 `z_d`。

损失函数：
```
L = L1_recon + λ_kl * KL + λ_nce * InfoNCE
```

### Phase 3 — 反事实扩散训练

在 `z_d` 空间训练 DDPM（T=1000），使用分类器自由引导（CFG dropout=10%），推理时用 DDIM（20步）采样。

损失函数：
```
L = MSE(ε_pred, ε)   # 标准 epsilon-prediction
```

### Phase 4 — 因果联合微调

冻结 Phase 1-3 权重，联合微调 BaryNet + DeconfoundingModule。

损失函数：
```
L = L_recon + λ_enc * L_enc + λ_causal * L_causal
```

---

## 安装

```bash
# 依赖 PyTorch（建议 CUDA 环境）
pip install torch torchvision

# DGCFR 依赖父目录的 BaryIR 模块
# 确保 model_bary.py 和 util/universal_dataset.py 存在于上级目录
```

---

## 训练

### Phase 2 — 退化编码器

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=9834 \
  DGCFR/trainer_dgcfr.py --phase 2 \
  --resume checkpoint/phase1_baryir.pt \
  --nEpochs 30 --batchSize 3 --lr 2e-4
```

### Phase 3 — 反事实扩散

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=9834 \
  DGCFR/trainer_dgcfr.py --phase 3 \
  --resume checkpoint/phase1_baryir.pt \
  --enc_resume checkpoint/phase2_enc_ep30.pt \
  --nEpochs 50 --batchSize 6
```

### Phase 4 — 因果联合微调

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=9834 \
  DGCFR/trainer_dgcfr.py --phase 4 \
  --resume checkpoint/phase1_baryir.pt \
  --enc_resume checkpoint/phase2_enc_ep30.pt \
  --diff_resume checkpoint/phase3_diff_ep50.pt \
  --nEpochs 50 --batchSize 3
```

### 主要训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--phase` | — | 训练阶段（2/3/4） |
| `--resume` | — | Phase 1 checkpoint 路径 |
| `--enc_resume` | — | Phase 2 encoder checkpoint |
| `--diff_resume` | — | Phase 3 diffusion checkpoint |
| `--d_model` | 256 | 退化码维度 |
| `--T` | 1000 | 扩散时间步数 |
| `--cfg_scale` | 3.0 | 分类器自由引导强度 |
| `--ddim_steps` | 20 | DDIM 推理步数 |
| `--lr` | 2e-4 | 学习率 |
| `--patch_size` | 128 | 输入 patch 尺寸 |

---

## 推理接口

```python
from DGCFR import BaryIR_DGCFR

model = BaryIR_DGCFR(barynet, deg_enc, deg_dec, cf_diff, deconf)

out, source_latent, bary_latent, res_bary, extras = model(
    inp_img,                    # [B, 3, H, W]
    lambda_weights=None,        # K 个退化类型先验权重
    phase='phase4',             # 'phase1' | 'phase2' | 'phase3' | 'phase4'
    ddim_steps=20
)
```

`extras` 字典包含中间输出：`z_d`、`z_d_cf`、`bary_latent_deconf` 等。

---

## Checkpoint 格式

```python
{
    'barynet':  state_dict,   # Phase 4
    'deg_enc':  state_dict,   # Phase 2
    'deg_dec':  state_dict,   # Phase 2
    'cf_diff':  state_dict,   # Phase 3
    'deconf':   state_dict,   # Phase 4
    'epoch':    int
}
```

---

## 验证

运行 `validate_dgcfr.ipynb` 可逐步验证完整流程，包括：

- BaryNet 前向传播与 `Z_res` 分解
- DegradationEncoder L2 归一化
- CounterfactualDiffusion DDIM 采样（20步）
- DeconfoundingModule 交叉注意力
- 各阶段损失函数可计算性
- `Z_bary ⊥ Z_res` 正交性检验

---

## 数据集语义分布

通过 ResNet50 对 5 种退化类型数据集进行语义分类（Animal / Building / Furniture / Crowd / Other）：

| 退化类型 | 图像数 | 主要语义类别 |
|----------|--------|-------------|
| Denoise  | 300    | Other 75%, Crowd 8.7%, Animal 6% |
| Derain   | 200    | Other 64%, Animal 23%, Furniture 7% |
| Dehaze   | 300    | Other 85%, Building 7.7%, Crowd 6% |
| Deblur   | 300    | Other 74%, Crowd 10.3%, Furniture 8.3% |
| Lowlight | 300    | Other 86%, Crowd 4.3%, Building 4.3% |

语义分布的不均衡正是 DGCFR 需要解决的混淆来源。

---

## 关键设计细节

- **Instance Normalization**：编码器中使用 IN 放大弱退化信号
- **L2 归一化**：将 `z_d` 投影到单位超球面，稳定扩散训练
- **CFG Dropout 10%**：提升反事实扩散的多样性
- **自适应缩放**：去混淆模块中的残差连接根据 `Z_bary` 幅度自适应调整修正量
- **缓存反事实码**：Phase 4 中每 N 次迭代更新一次 `z_d_cf`，降低计算开销

---

## 相关工作

- **BaryIR**：基于 Wasserstein 重心的多退化图像复原
- **LD-RPS** (ICCV 2025)：潜空间扩散哲学
- **Pearl's Backdoor Adjustment**：因果推断框架
- **DDPM / DDIM**：扩散模型采样方法
