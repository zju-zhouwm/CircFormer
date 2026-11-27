# CircFormer

全局分支使用候选序列 `main`。超过 512 bp 时取首尾各 256 bp，保持头尾顺序。全局编码使用重叠 6-mer 和按接头距离计算的对称正余弦位置编码。局部分支对纯外侧的 `up`、`down` 各 50 bp 做双向交叉注意力，得到一个 64 维向量。

两路向量分别投影为 `a` 和 `b`，用 `[a, b, |a-b|, a*b]` 融合分类。训练同时监督融合、全局和局部三个头，损失权重为 1、0.3、0.5，测试和预测使用融合头。

## 训练、测试和预测

从 `CircFormer` 文件夹运行以下命令。CSV 需要 `main,up,down` 三列，其中 `main` 是至少 50 bp 的完整候选序列，两侧各为 50 bp 的外侧序列。训练和测试还需要 `label`（0 或 1）。

```powershell
python -m pip install -r requirements.txt
python preprocess.py -i raw.csv -o data --test-ratio 0.1
python eccdna.py -t train -i data/train.csv -o results
python eccdna.py -t test -i data/test.csv -m results --report results/test_metrics.json
python eccdna.py -t predict -i unlabeled.csv -m results -o results/predictions.csv
python generate_roc.py -i data/test.csv -m results -o results/roc.csv
```

已有独立的训练、测试 CSV 时，可以跳过 `preprocess.py`。训练再从训练 CSV 中按组留出验证集，用验证集 AP 选出 `results/model.pth`，并写出 `train_log.csv`。划分时，相同或反向互补的完整 `main` 会留在同一集合，编码后相同的三路输入也会分到同一集合。默认自动选择单块 CUDA GPU 或 CPU，可用 `--device cpu` 指定 CPU。

`-m` 接受 CircFormer 的 checkpoint 文件或包含 `model.pth` 的目录。请使用自己训练或可信来源的权重。

## 从 BAM 提取候选

该流程需要额外安装 `pysam` 和 `biopython`，并在需要统计异常配对重叠时从 PATH 调用 `bedtools`。

```powershell
python eccdna.py -t candidates -i sample.bam -r reference.fa -o candidates
python eccdna.py -t pipe -i sample.bam -r reference.fa -m results -o predictions
```

`pipe` 同时输出三列序列和按候选 ID 对齐的预测结果。两侧按参考基因组坐标截取，靠近染色体端点时用 `N` 补齐。
