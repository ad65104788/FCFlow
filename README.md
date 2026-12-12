# PAFlow
🚀 Implementation of NeurIPS 2025 paper "Prior-Guided Flow Matching for Target-Aware Molecule Design with Learnable Atom Number"
<img src="./img/overview.png" />

### 🧩 Environment
The environment configuration is the same as that of [KGDiff](https://github.com/CMACH508/KGDiff).


### 📊 Datasets

To run the code download [data.zip](https://drive.google.com/drive/u/0/folders/1tBVDMckeuiTmWsuAdFjA__p8mzHorHmA) and extract it to the ```./data``` directory.
The original CrossDocked protein pocket files are also included in [crossdocked_v1.1_rmsd1.0_pocket10.zip](https://drive.google.com/drive/u/0/folders/1tBVDMckeuiTmWsuAdFjA__p8mzHorHmA).

### 📄 Pretrained Models

Download the [pretrained_models.zip](https://drive.google.com/drive/u/0/folders/1tBVDMckeuiTmWsuAdFjA__p8mzHorHmA) and place it in the ```./pretrained_models``` directory.

### 🛠️ Training

```bash
cd PAFlow
```
To train PAFlow:

```bash
python ./scripts/train_vpflow_guide_ba.py
```

To train atom number predictor:

```bash
python ./scripts/train_num_predictor.py
```

### ⚙️ Sampling

To sample molecules for the test set in CrossDocked2020:
   
```bash
python ./scripts/sample_flow_VP_guide.py --config ./configs/sampling_guide.yml --result_path ./results -i {i} --pos_grad_w 350.0
```
Replace ```{i}``` with the index of the data. ```i``` should be between 0 and 99 for the testset. ```--pos_grad_w ```controls the guidance strength. The value is set to 350 in the paper but can be adjusted as needed.

### 采样中的原子类型择优

`configs/sampling_guide.yml` 中的 `sample.atom_type_options` 启用离散原子类型搜索。设置为 `null` 可关闭，进行同随机种子对照。配置将 `v_grad_w` 设为 `0.0`，离散搜索独立执行。

在剩余时间约为 0.30 和 0.14 时，模型使用当前蛋白口袋、原子坐标、类型和时间步共同产生的属性预测，对非芳香 C→N/O 替换计算一阶方向，并结合类型预测概率筛选候选。每个时点最多复核 4 个批次候选，每个分子每个候选至多替换 2 个原子。候选会完整通过当前模型重新预测属性，只有预测综合分数下降且预测亲和力保持或改善时才接受。选中类型同时写入类别流的累计状态，并重新执行模型前向预测，使剩余坐标流与类型选择共同演化。

采样阶段使用模型预测的化学缺损和亲和力差距。化学缺损的阈值、权重与后处理共享 `utils/evaluation/chemical_objective.py`，综合分数为 `chemical_deficit + max(predicted_vina - vina_target, 0) / 3`。属性归一化必须与 checkpoint 的训练标签一致。当前配置使用 `lipinski × 5`、`affinity × -16` 以及 logP 的逆线性映射。logP 上下界由本地 `*_with_all_property.lmdb` 的标签与对应原始分子描述符核对得到，替换训练数据或 checkpoint 时需要同步配置。

每次筛选检查 18 秒软预算，超时后停止继续枚举，并关闭本批次后续筛选。已开始的单次模型前向会执行完毕，因此事件耗时可能超过 18 秒。每批最多触发两个时点，额外前向最多 8 次候选复核和 2 次接受后的状态重算。耗时和选择记录保存在结果文件的 `sampling_diagnostics[*].atom_type_history`，其中属性分数为模型预测值。

此配置使用 `repulsion` 模式。当前已有的 bridge/fragment 分支依赖中间重建，启用离散搜索时会检查这一依赖。连通性诊断仅检查采样完成后的最终帧。RDKit 化学指标和 Vina 实测均在采样完成、重建后进行。批处理的 `--refine` 继续使用原化学缺损与 Vina 联合排序，并在原分子 Vina 可用时，仅从 Vina 优于或等于原分子的候选中选择。

效果验证应分别比较同种子下搜索关闭、搜索开启的原始采样结果，以及两者采用相同后处理预算后的结果，同时记录有效率、接受替换数、化学指标、实测 Vina 和总耗时。模型依赖性可通过去掉概率约束、打乱属性预测、将替换推迟到采样结束后的消融验证。后续训练可使用重建后的真实排序结果构造同口袋的偏好对，校准当前模型的属性头及类型预测头。

### ⚖️ Evaluating

```bash
python ./scripts/evaluate_diffusion.py ./results
```
Our evaluated results are provided in  [PAFlow_results.pt](https://drive.google.com/drive/u/0/folders/1tBVDMckeuiTmWsuAdFjA__p8mzHorHmA).

### 💊 Generating for a Given Pocket

When generating molecules for a given protein pocket, you need to calculate the pocket’s volume and area first to predict the number of atoms. In this work we use [pyKVFinder](https://lbc-lnbio.github.io/pyKVFinder/index.html) for these calculations but you may use any other tool you are familiar with. Follow the [documentation](https://lbc-lnbio.github.io/pyKVFinder/package/installation/index.html) to install.

It is strongly recommended to install pyKVFinder in a new environment since its dependencies conflict with those used in PAFlow.

Assume the environment used for PAFlow is named ```paflow``` and pyKVFinder is installed in the environment ```pykvfinder```. Given the PDB file of the protein pocket 2Z3H and the SDF file of its reference ligand as example, the molecule generation process proceeds as follows:

-   Convert the reference ligand SDF file to a PDB file:

```bash
python ./scripts/data_preparation/sdf_to_pdb.py --ligand_sdf_path ./example/2z3h_ligand.sdf
```

-   Calculate the pocket’s volume and surface area:

```bash
conda activate pykvfinder
python ./scripts/data_preparation/calculate_volume_area.py --pocket_path ./example/2z3h_pocket10.pdb --ligand_path ./example/2z3h_ligand.pdb
```

Output:

```bash
Volume: 232.63
Area: 229.08
```

-   Generate molecules for the pocket:

```bash
conda activate paflow
python ./scripts/sample_for_pocket.py --pdb_path ./example/2z3h_pocket10.pdb --volume 232.63 --area 229.08 
```
