import logging
from functools import partial
from math import isfinite
from operator import index

import torch

from force.attraction import compute_fragment_attraction_force
from llm.fragment_analysis import request_fragment_analysis
from llm.fragment_guidance import build_fragment_guidance
from llm.fragment_plan import FragmentPlan, parse_piece
from llm.fragment_quality import assess_fragment, fragment_matches, provisional_graph, quality_metrics
from llm.sampling_snapshot import build_ligand_snapshot, summarize_pocket
from utils.data import PDBProtein
from utils.transforms import FeaturizeProteinAtom, MAP_ATOM_TYPE_AROMATIC_TO_INDEX, MAP_INDEX_TO_ATOM_TYPE_AROMATIC


logger = logging.getLogger(__name__)


def compute_sampling_bridge(ligand_pos, ligand_v, batch_ligand, active_pairs, options,
                            *, ranker, time_step, left_time):
    # 末步只执行确定性桥接，不让 LLM 改变候选顺序。
    ranker = ranker if time_step > 0 else None
    preferred = () if ranker is None else ranker.preferred_pairs(ligand_v)
    candidates = {} if ranker is not None and ranker.needs_candidates else None
    args = ('add_aromatic', ligand_pos, ligand_v, batch_ligand, active_pairs)
    velocity, pairs = compute_fragment_attraction_force(
        *args, **options, preferred_pairs=preferred, candidate_scores=candidates,
    )

    # 只有收到新偏好时，才用同一快照重新排序。
    if candidates:
        ranker.prepare(ligand_pos, ligand_v, time_step, left_time, candidates)
        updated = ranker.preferred_pairs(ligand_v)
        if updated != preferred:
            preferred = updated
            velocity, pairs = compute_fragment_attraction_force(*args, **options, preferred_pairs=preferred)
    return velocity, pairs, [pair for pair in pairs if pair in preferred]


def analyze_ligand_snapshot(ask_json, *, ligand_pos, ligand_v, time_step, pocket_info,
                            atom_type_by_index, left_time=None, bridge_candidates=None,
                            ligand_snapshot=None):
    # 每次分析一个配体，时间步使用采样器当前的 t。
    step = index(time_step)
    if step < 0:
        raise ValueError('时间步不能为负数')
    snapshot = {
        'time_step': step,
        'pocket': pocket_info,
        'ligand': ligand_snapshot if ligand_snapshot is not None else build_ligand_snapshot(
            ligand_pos, ligand_v, atom_type_by_index),
    }
    if left_time is not None:
        remaining = float(left_time)
        if not isfinite(remaining) or not 0 <= remaining <= 1:
            raise ValueError('归一化剩余时间必须在 [0, 1] 内')
        snapshot['left_time'] = remaining
    if bridge_candidates is not None:
        snapshot['bridge_candidates'] = bridge_candidates
    if ligand_snapshot is not None:
        snapshot['quality_goals'] = True

    # 只返回后续可复核的建议，不修改采样状态。
    return {'time_step': step, **request_fragment_analysis(ask_json, snapshot)}


def _pocket_atom_info(protein_v):
    # 从现有蛋白特征读取元素、氨基酸类型和主链标记。
    featurizer = FeaturizeProteinAtom()
    features = protein_v.detach().cpu()
    if features.ndim != 2 or features.shape[1] != featurizer.feature_dim:
        raise ValueError('大模型引导需要 FeaturizeProteinAtom 生成的蛋白特征')
    element_count = len(featurizer.atomic_numbers)
    element_features = features[:, :element_count]
    elements = featurizer.atomic_numbers[element_features.argmax(dim=1)]
    elements = elements.masked_fill(~element_features.any(dim=1), 0)
    residue_names = {number: name for name, number in PDBProtein.AA_NAME_NUMBER.items()}
    residue_types = features[:, element_count:-1].argmax(dim=1).tolist()
    labels = [
        {'residue_type': residue_names[number], 'backbone': bool(backbone)}
        for number, backbone in zip(residue_types, features[:, -1].tolist())
    ]
    return elements, labels


class SamplingFragmentGuidance:
    def __init__(self, protein_pos, protein_v, batch_protein, batch_ligand, *, ask_json=None):
        # 每次采样独立保存快照和桥接偏好。
        self.protein_pos = protein_pos
        self.protein_v = protein_v
        self.batch_protein = batch_protein
        self.batch_ligand = batch_ligand
        self.ask_json = ask_json
        self._request_errors = (ValueError,)
        self.analyses = {}
        self._preferred = {}
        self._rows_by_graph = {}
        for row, graph in enumerate(batch_ligand.tolist()):
            self._rows_by_graph.setdefault(graph, []).append(row)

    def prepare(self, ligand_pos, ligand_v, time_step, left_time, candidate_scores=None):
        # 首次需要分析时才初始化客户端。
        ask_json = self.ask_json
        if ask_json is None:
            from openai import APIError

            from llm.models.deepseek import chat_json, get_client

            self._request_errors += (APIError,)
            try:
                ask_json = partial(chat_json, get_client())
            except self._request_errors as error:
                error_type = type(error).__name__
                logger.warning('大模型客户端未能初始化：%s；继续基础采样', error_type)
                self.analyses.update({
                    graph: {'status': 'client_failed', 'time_step': time_step, 'error_type': error_type}
                    for graph in self._rows_by_graph if graph not in self.analyses
                })
                return
            self.ask_json = ask_json
        elements, labels = _pocket_atom_info(self.protein_v)

        # 把当前批次中的候选编号转换成配体局部编号。
        for graph, rows in self._rows_by_graph.items():
            if graph in self.analyses:
                continue
            local = {row: index for index, row in enumerate(rows)}
            candidates = None if candidate_scores is None else [
                {'atom_indices': [local[first], local[second]], 'geometry_score': round(score, 4)}
                for (first, second), score in sorted(candidate_scores.items(), key=lambda item: item[1])
                if first in local and second in local
            ][:24]
            if candidates == []:
                continue
            protein_mask = self.batch_protein == graph
            positions = ligand_pos[rows]
            protein_rows = protein_mask.nonzero(as_tuple=True)[0].cpu()
            pocket = summarize_pocket(
                self.protein_pos[protein_mask], elements[protein_rows], positions,
                atom_labels=[labels[row] for row in protein_rows.tolist()],
            )
            # 单个配体的响应失败时，其桥接退回确定性排序。
            try:
                analysis = self._analyze(
                    ask_json, graph, positions, ligand_v[rows], time_step, left_time, pocket, candidates,
                )
            except self._request_errors as error:
                error_type = type(error).__name__
                logger.warning('配体 %s 的大模型引导未生效：%s', graph, error_type)
                analysis = {'status': 'request_failed', 'time_step': time_step, 'error_type': error_type}
            self.analyses[graph] = {'status': 'ok', **analysis, 'bridge_candidates': candidates}
            for first, second in analysis.get('preferred_bridges', []):
                row_first, row_second = rows[first], rows[second]
                self._preferred[(row_first, row_second)] = (int(ligand_v[row_first]), int(ligand_v[row_second]))

    def _analyze(self, ask_json, graph, positions, types, step, left_time, pocket, candidates):
        return analyze_ligand_snapshot(
            ask_json, ligand_pos=positions, ligand_v=types, time_step=step, pocket_info=pocket,
            bridge_candidates=candidates, atom_type_by_index=MAP_INDEX_TO_ATOM_TYPE_AROMATIC, left_time=left_time,
        )

    @property
    def needs_candidates(self):
        return len(self.analyses) < len(self._rows_by_graph)

    def preferred_pairs(self, ligand_v):
        # 原子类型变化后取消旧偏好，不影响桥接本身的化学校验。
        if not self._preferred:
            return frozenset()
        types = ligand_v.tolist()
        self._preferred = {
            pair: atom_types for pair, atom_types in self._preferred.items()
            if tuple(types[row] for row in pair) == atom_types
        }
        return frozenset(self._preferred)


class SamplingFragmentShapeGuidance(SamplingFragmentGuidance):
    def __init__(self, *args, start=0.22, strength=10.0, max_velocity=4.0, type_bias=0.8, **kwargs):
        super().__init__(*args, **kwargs)
        if not all(isfinite(value) for value in (start, strength, max_velocity, type_bias)) or not (
                0 < start <= 1 and strength >= 0 and max_velocity > 0 and type_bias >= 0):
            raise ValueError('片段引导参数无效')
        self.start = start
        self.strength = strength
        self.max_velocity = max_velocity
        self.type_bias = type_bias
        self._plans = []
        self._elements = self.batch_ligand.new_tensor([info[0] for info in MAP_INDEX_TO_ATOM_TYPE_AROMATIC.values()])

    def _analyze(self, ask_json, graph, positions, types, step, left_time, pocket, candidates):
        # 同时给出原子快照和可用的临时拓扑。
        snapshot = build_ligand_snapshot(positions, types, MAP_INDEX_TO_ATOM_TYPE_AROMATIC)
        base, atom_rows = provisional_graph(snapshot, positions)
        baseline = None if base is None else quality_metrics(base)
        if base is not None:
            snapshot['provisional_quality'] = baseline
            input_rows = list(atom_rows)
            snapshot['provisional_bonds'] = [
                [input_rows[bond.GetBeginAtomIdx()], input_rows[bond.GetEndAtomIdx()], bond.GetBondTypeAsDouble()]
                for bond in base.GetBonds()
            ]
        analysis = analyze_ligand_snapshot(
            ask_json, ligand_pos=positions, ligand_v=types, time_step=step, pocket_info=pocket,
            atom_type_by_index=MAP_INDEX_TO_ATOM_TYPE_AROMATIC, left_time=left_time, ligand_snapshot=snapshot,
        )
        analysis['initial_quality'] = baseline

        # 逐项复核局部替换，只编译能用于采样的片段。
        for entry in analysis['fragments']:
            slots = tuple(entry['atom_indices'])
            try:
                template, candidate, metrics, gain = assess_fragment(entry, base, atom_rows, baseline)
                plan = FragmentPlan(template, tuple(range(len(slots))), (tuple(range(len(slots))),))
                guidance = build_fragment_guidance(
                    {0: plan}, self.batch_ligand.new_zeros(len(slots)), MAP_ATOM_TYPE_AROMATIC_TO_INDEX,
                )
            except (ValueError, RuntimeError) as error:
                entry.update(guidance_status='rejected', guidance_error=str(error))
                continue
            base, baseline = candidate, metrics
            rows = self.batch_ligand.new_tensor([self._rows_by_graph[graph][slot] for slot in slots])
            entry.update(guidance_status='ready', quality_after=metrics, quality_gain=gain, guided_steps=0)
            self._plans.append((rows, self._elements[types[list(slots)]], guidance, entry))
        return analysis

    @torch.no_grad()
    def corrections(self, positions, types, left_time, time_step, num_classes):
        # 只在有后续流更新的末期步施加片段速度与类型偏置。
        if time_step <= 0 or not 0 < left_time < self.start:
            return 0, 0
        if self.needs_candidates:
            self.prepare(positions, types, time_step, left_time)
        if not self._plans:
            return 0, 0
        velocity = torch.zeros_like(positions)
        bias = positions.new_zeros((positions.shape[0], num_classes))
        for rows, original_elements, guidance, entry in self._plans:
            # 元素变了就停止使用旧映射；芳香标记仍可由类型引导修正。
            if entry['guidance_status'] != 'ready':
                continue
            if not torch.equal(self._elements[types[rows]], original_elements):
                entry['guidance_status'] = 'element_changed'
                continue
            velocity[rows] = guidance.position_velocity(
                positions[rows], left_time, start=self.start, strength=self.strength, max_velocity=self.max_velocity,
            )
            bias[rows] = guidance.type_logit_bias(bias[rows], left_time, start=self.start, strength=self.type_bias)
            entry['guided_steps'] += 1
        return velocity, bias

    @torch.no_grad()
    def finish(self, positions, types):
        # 对比最终重建图，而不是把成功调用 API 当作片段生成成功。
        for graph, analysis in self.analyses.items():
            guided = [entry for entry in analysis.get('fragments', []) if entry.get('guided_steps', 0)]
            if not guided:
                continue
            rows = self._rows_by_graph[graph]
            snapshot = build_ligand_snapshot(positions[rows], types[rows], MAP_INDEX_TO_ATOM_TYPE_AROMATIC)
            mol, atom_rows = provisional_graph(snapshot, positions[rows])
            for entry in guided:
                slots = entry['atom_indices']
                template = parse_piece(entry['smiles'])
                entry['realized'] = mol is not None and all(slot in atom_rows for slot in slots) and fragment_matches(
                    mol, [atom_rows[slot] for slot in slots], template,
                )
