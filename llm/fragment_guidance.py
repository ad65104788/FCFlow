from dataclasses import dataclass

import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from llm.fragment_plan import distance_pairs


def _template_positions(molecule, seed):
    # 为组装结构生成参考构象，氢只用于构象计算。
    with_hydrogens = Chem.AddHs(molecule)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(with_hydrogens, params) < 0:
        raise ValueError('无法为片段计划生成三维参考构象')
    return with_hydrogens.GetConformer().GetPositions()[:molecule.GetNumAtoms()]


@dataclass(frozen=True)
class FragmentGuidance:
    atom_count: int
    atom_indices: torch.Tensor
    type_indices: torch.Tensor
    pair_indices: torch.Tensor
    distances: torch.Tensor
    pair_weights: torch.Tensor

    @torch.no_grad()
    def position_velocity(self, positions, left_time, *, start=0.6, strength=12.0, max_velocity=8.0):
        # 进入引导阶段后计算两端对称的距离修正。
        if positions.shape != (self.atom_count, 3):
            raise ValueError('坐标形状与已编译的采样批次不一致')
        velocity = torch.zeros_like(positions)
        if not 0 <= left_time < start or not self.pair_indices.numel():
            return velocity
        first, second = self.pair_indices.unbind(dim=1)
        diff = positions[second] - positions[first]
        distance = diff.norm(dim=-1)
        error = distance - self.distances.to(positions.dtype)
        scale = strength * (1.0 - left_time / start)
        magnitude = scale * self.pair_weights.to(positions.dtype) * error
        direction = diff / distance.clamp_min(torch.finfo(positions.dtype).eps).unsqueeze(-1)
        correction = magnitude.unsqueeze(-1) * direction
        velocity.index_add_(0, first, correction)
        velocity.index_add_(0, second, -correction)

        # 限制单步修正速度，重叠原子仍交给原有斥力。
        norm = velocity.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(positions.dtype).eps)
        return velocity * (max_velocity / norm).clamp(max=1.0)

    @torch.no_grad()
    def type_logit_bias(self, logits, left_time, *, start=0.6, strength=8.0):
        # 只提高已分配槽位的目标类型概率，不强制替换类型。
        if logits.ndim != 2 or logits.shape[0] != self.atom_count:
            raise ValueError('原子类型 logits 形状与已编译的采样批次不一致')
        bias = torch.zeros_like(logits)
        if 0 <= left_time < start:
            bias[self.atom_indices, self.type_indices] = strength * (1.0 - left_time / start)
        return bias


def build_fragment_guidance(plans_by_graph, batch_ligand, atom_type_to_index, *, seed=0):
    # 按 batch_ligand 建立各图局部槽位到批次行号的映射。
    if batch_ligand.ndim != 1:
        raise ValueError('batch_ligand 必须是一维图编号张量')
    rows_by_graph = {}
    for row, graph in enumerate(batch_ligand.detach().cpu().tolist()):
        rows_by_graph.setdefault(graph, []).append(row)
    atom_indices, type_indices, pair_indices, distances, weights = [], [], [], [], []
    template_cache = {}
    for graph, plan in plans_by_graph.items():
        rows = rows_by_graph.get(graph)
        if rows is None or any(slot >= len(rows) for slot in plan.slots):
            raise ValueError(f'片段计划与图 {graph} 的原子预算不一致')
        mapped_rows = [rows[slot] for slot in plan.slots]

        # 将模板元素与芳香性映射为采样模型的类别。
        for row, atom in zip(mapped_rows, plan.molecule.GetAtoms()):
            key = (atom.GetAtomicNum(), atom.GetIsAromatic())
            if key not in atom_type_to_index:
                raise ValueError(f'采样模型不支持模板原子类型：{key}')
            atom_indices.append(row)
            type_indices.append(atom_type_to_index[key])

        # 将参考距离转换为当前批次的局部引导约束。
        if id(plan) not in template_cache:
            pairs = distance_pairs(plan)
            template = []
            if pairs:
                positions = torch.as_tensor(_template_positions(plan.molecule, seed))
                for (first, second), weight in pairs.items():
                    distance = (positions[first] - positions[second]).norm().item()
                    template.append((first, second, distance, weight))
            template_cache[id(plan)] = template
        for first, second, distance, weight in template_cache[id(plan)]:
            pair_indices.append((mapped_rows[first], mapped_rows[second]))
            distances.append(distance)
            weights.append(weight)

    # 张量一次性放到采样设备，采样循环内不调用 RDKit 或网络。
    device = batch_ligand.device
    return FragmentGuidance(
        atom_count=batch_ligand.numel(),
        atom_indices=torch.tensor(atom_indices, dtype=torch.long, device=device),
        type_indices=torch.tensor(type_indices, dtype=torch.long, device=device),
        pair_indices=torch.tensor(pair_indices, dtype=torch.long, device=device).reshape(-1, 2),
        distances=torch.tensor(distances, dtype=torch.float32, device=device),
        pair_weights=torch.tensor(weights, dtype=torch.float32, device=device),
    )
