# 线性注意力能学会一步梯度下降吗？

独立复现 [von Oswald 等，ICML 2023](https://proceedings.mlr.press/v202/von-oswald23a.html) 命题 1 的零初始化特例和图 2 的部分现象。新增实验用任务二阶矩校准模型输出，无需重新训练。

## 运行

实测 Python 3.14.6、PyTorch 2.14.0，CPU 单线程。数据在线生成，无需下载。运行会覆盖 results 目录内同名文件。

~~~sh
python -m pip install torch==2.14.0
python experiment.py
~~~

每个任务有 10 个十维示例和一个查询。在线训练 5 个种子，每次 5000 步，每批 256 个任务。固定步长由独立的 10000 个任务拟合。测试中同一种子的六个尺度使用配对任务。

## 主要结果

- check.csv 保存固定步长 1.51954 和自动微分对照的最大预测偏差 1.78e-15。
- training.csv 共 105 条记录。第 5000 步的五种子平均 MSE 为 1.65340，GD 为 1.65302，有效权重余弦相似度为 0.99982。
- model0.pt 到 model4.pt 为最终参数。scale.csv 共 30 条记录。设 S 为输入矩阵的未中心化二阶矩，校准系数为 tr(S)/tr(S²) 除以固定步长。以下是独立测试集 MSE 的五种子均值。

|尺度|零预测|固定 GD|训练模型|能量 GD|迹比 GD|校准模型|获益比例|
|---|---|---|---|---|---|---|---|
|0.50|0.8376|0.6508|0.6512|0.4081|0.4048|0.4049|64.00%|
|0.75|1.8847|1.1081|1.1092|0.9182|0.9108|0.9109|59.46%|
|1.00|3.3505|1.6440|1.6442|1.6324|1.6191|1.6195|51.78%|
|1.25|5.2352|3.4163|3.4063|2.5505|2.5299|2.5304|55.89%|
|1.50|7.5387|9.7167|9.6688|3.6728|3.6430|3.6438|64.62%|
|2.00|13.4021|68.1492|67.7815|6.5294|6.4765|6.4778|78.36%|

获益比例按任务统计校准后平方误差严格下降的比例。结论限于同步缩放、各向同性、无噪声线性回归。

## 复核表格

在项目目录运行下列 Python 代码可直接汇总每列的均值和样本标准差。

~~~python
import csv, statistics as stats
for name, key in [('training', 'step'), ('scale', 'scale')]:
    with open('results/' + name + '.csv') as f:
        rows = list(csv.DictReader(f))
    for val in sorted({float(r[key]) for r in rows}):
        group = [r for r in rows if float(r[key]) == val]
        assert len(group) == 5
        for k in rows[0]:
            if k not in ('seed', key, 'eta'):
                col = [float(r[k]) for r in group]
                print(val, k, stats.mean(col), stats.stdev(col))
~~~
