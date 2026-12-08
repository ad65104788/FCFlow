import json
import logging

from llm.fragment_plan import parse_piece


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = '''你正在分析采样末期的单个配体快照。根据当前时间步、原子类型、三维几何和口袋信息，识别当前原子簇可能形成的子结构，而不是为未来的原子分配槽位。
只输出一个 JSON 对象，格式示例：
{"fragments":[{"name":"片段名","smiles":"CO","atom_indices":[5,2],"reason":"支持这个判断的证据或不确定性"}],"advice":[{"atom_indices":[7],"note":"可能是连接原子，需复核附近的几何"}]}。
片段 SMILES 必须表示一个连通的重原子结构，不用点号拼接独立结构，不加通配符或映射号。atom_indices 按 SMILES 的原子读取顺序对应快照中的原子，元素必须一致，不要按编号重排。
片段间原子不得重叠；不必覆盖所有原子，没有足够证据时 fragments 可以为空。芳香标记和近距离仅是线索，不代表已成键。证据不足时不要冒认药物来源或蛋白相互作用。
advice 可以讨论可能的连接原子、局部不合理的几何、或需复核的口袋接触；其中编号只引用配体原子，全局建议可用空数组。不要输出坐标改动、力或采样参数。'''


def _atom_indices(entry, atom_count):
    # 校验回复中的编号，不重排原子映射。
    indices = entry.get('atom_indices')
    if not isinstance(indices, list) or any(
        type(index) is not int or not 0 <= index < atom_count for index in indices
    ):
        raise ValueError('回复中的配体原子编号无效')
    if len(set(indices)) != len(indices):
        raise ValueError('同一项中配体原子编号重复')
    return indices


def _validate_fragment(entry, atoms, assigned):
    # 检查候选字段和原子归属。
    if not isinstance(entry, dict) or entry.keys() != {'name', 'smiles', 'atom_indices', 'reason'}:
        raise ValueError('片段候选字段无效')
    if any(not isinstance(entry[key], str) or not entry[key].strip() for key in ('name', 'reason')):
        raise ValueError('片段候选缺少名称或判断依据')
    indices = _atom_indices(entry, len(atoms))
    if assigned.intersection(indices):
        raise ValueError('不同片段候选使用了相同原子')

    # 校验结构与元素映射，芳香性差异仅作标记。
    molecule = parse_piece(entry['smiles'])
    template = list(molecule.GetAtoms())
    if len(template) != len(indices) or any(
        atom.GetAtomicNum() != atoms[index]['atomic_number'] for atom, index in zip(template, indices)
    ):
        raise ValueError('片段 SMILES 与所列原子的数量或元素不匹配')
    return {**entry, 'aromaticity_mismatches': [
        index for atom, index in zip(template, indices)
        if atom.GetIsAromatic() != atoms[index]['aromatic']
    ]}


def _validate_analysis(payload, atoms):
    # 整体校验输出结构和必需字段。
    if not isinstance(payload, dict) or payload.keys() != {'fragments', 'advice'}:
        raise ValueError('分析回复必须包含 fragments 和 advice')
    if any(not isinstance(entries, list) for entries in payload.values()):
        raise ValueError('fragments 和 advice 必须是列表')

    # 坏候选不占用原子，也不影响同一回复里的其他候选。
    assigned = set()
    fragments = []
    rejected_fragments = []
    for candidate_index, entry in enumerate(payload['fragments']):
        try:
            fragment = _validate_fragment(entry, atoms, assigned)
        except ValueError as error:
            smiles = entry.get('smiles') if isinstance(entry, dict) else None
            rejected_fragments.append({'index': candidate_index, 'smiles': smiles, 'reason': str(error)})
            logger.warning('跳过片段候选 fragments[%d]：%s（SMILES: %.100r）', candidate_index, error, smiles)
            continue
        fragments.append(fragment)
        assigned.update(fragment['atom_indices'])

    # 建议可以引用已归属或未归属原子，但不改变片段映射。
    advice = []
    for entry in payload['advice']:
        try:
            if not isinstance(entry, dict) or entry.keys() != {'atom_indices', 'note'}:
                raise ValueError('建议字段无效')
            _atom_indices(entry, len(atoms))
            if not isinstance(entry['note'], str) or not entry['note'].strip():
                raise ValueError('建议内容不能为空')
        except ValueError as error:
            logger.warning('跳过无效的配体建议：%s', error)
            continue
        advice.append(entry)
    return {
        'fragments': fragments,
        'rejected_fragments': rejected_fragments,
        'advice': advice,
        'unassigned_atom_indices': [index for index in range(len(atoms)) if index not in assigned],
    }


def _preferred_bridges(payload, candidates):
    # 只接受程序已提供的候选，原子对必须属于当前配体。
    if not isinstance(payload, list):
        return []
    allowed = {tuple(item['atom_indices']) for item in candidates}
    return sorted({
        tuple(sorted(pair)) for pair in payload
        if isinstance(pair, list) and len(pair) == 2
        and all(type(index) is int for index in pair) and tuple(sorted(pair)) in allowed
    })


def request_fragment_analysis(ask_json, snapshot):
    # 由调用方选择模型，只发送已整理的当前快照。
    prompt = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
    system_prompt = SYSTEM_PROMPT
    if snapshot.get('quality_goals'):
        system_prompt += (
            '\n你的建议将实际引导下一步生成，不是只描述现状。优先选择能提高整分子 QED、合成可及性和 '
            'Lipinski 通过数的局部片段，让 logP 落在 [-0.4, 5.6]，并考虑可解释的口袋相互作用。'
            '本评估的 Lipinski 五项分别是精确分子量 <500、供体 ≤5、受体 ≤10、logP 在 [-2, 5]、可旋转键 ≤10。'
            'QED 八项是分子量、logP、氢键供体和受体、极性表面积、可旋转键、芳环数和结构警示数。'
            '参考 provisional_quality 中的实测分项。若分子已经偏重或偏疏水，优先识别含 N/O 的现有原子簇，'
            '不要为了芳香性反复建议纯碳环。优先考虑能减少反应性结构警示的常见片段。'
            '最多给出三个片段和两条建议，每条依据用一句话。'
            'provisional_bonds 是暂时重建结果，可作为线索；允许提出不同的片段内键，但不得破坏通向其余原子的连接。'
            '优先选有位点依据的常见药物子结构；不要为了连通而硬凑环或猜测 Vina 数值。'
        )
    candidates = snapshot.get('bridge_candidates')
    if candidates is not None:
        system_prompt += (
            '\n另加字段 "preferred_bridges": [[0,1]]。只能从 bridge_candidates 选择原子对，'
            '未发现有明确优势的连接时返回空列表。偏好结构合理、少引入合成复杂性且不破坏口袋接触的连接。'
        )
    payload = json.loads(ask_json(system_prompt=system_prompt, user_prompt=prompt))
    if candidates is None:
        return _validate_analysis(payload, snapshot['ligand']['atoms'])
    if not isinstance(payload, dict):
        raise ValueError('分析回复必须是 JSON 对象')
    preferred = _preferred_bridges(payload.pop('preferred_bridges', []), candidates)
    return {**_validate_analysis(payload, snapshot['ligand']['atoms']), 'preferred_bridges': preferred}
