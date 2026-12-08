import numpy as np
from rdkit import Chem

from llm.fragment_plan import parse_piece
from utils import reconstruct
from utils.evaluation.scoring_func import LOGP_RANGE, get_chem


def provisional_graph(snapshot, positions):
    # 重建会移除氢，检查剩余原子是否仍按输入编号排列。
    heavy = [atom for atom in snapshot['atoms'] if atom['atomic_number'] > 1]
    if not heavy:
        return None, {}
    positions = positions.detach().cpu().numpy()
    heavy_rows = [atom['index'] for atom in heavy]
    elements = [atom['atomic_number'] for atom in snapshot['atoms']]
    try:
        mol = reconstruct.reconstruct_from_generated(
            positions.tolist(), elements, [atom['aromatic'] for atom in snapshot['atoms']],
        )
        Chem.SanitizeMol(mol)
        if ([atom.GetAtomicNum() for atom in mol.GetAtoms()] != [elements[row] for row in heavy_rows]
                or not np.allclose(mol.GetConformer().GetPositions(), positions[heavy_rows])):
            return None, {}
    except (reconstruct.MolReconsError, ValueError, RuntimeError):
        return None, {}
    return mol, {source: row for row, source in enumerate(heavy_rows)}


def quality_metrics(mol):
    # 评价整分子图，不把片段性质当成整分子性质。
    metrics = get_chem(mol, details=True)
    metrics.pop('ring_size')
    return metrics


def _utility(metrics):
    logp = metrics['logp']
    distance = max(LOGP_RANGE[0] - logp, logp - LOGP_RANGE[1], 0.0)
    return 2 * metrics['qed'] + 2 * metrics['sa'] + metrics['lipinski'] / 5 - distance / 3


def _with_fragment(base, rows, template):
    # 只替换片段内部键，保留连接到外部的原子和键。
    candidate = Chem.RWMol(base)
    rows_set = set(rows)
    outside = {
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()): bond.GetBondType()
        for bond in base.GetBonds()
        if not {bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()} <= rows_set
    }
    for bond in list(base.GetBonds()):
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if first in rows_set and second in rows_set:
            candidate.RemoveBond(first, second)
    for row, atom in zip(rows, template.GetAtoms()):
        original = candidate.GetAtomWithIdx(row)
        original.SetIsAromatic(atom.GetIsAromatic())
        original.SetFormalCharge(atom.GetFormalCharge())
        original.SetNumExplicitHs(atom.GetNumExplicitHs())
        original.SetNoImplicit(atom.GetNoImplicit())
        original.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
        original.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in template.GetBonds():
        first, second = rows[bond.GetBeginAtomIdx()], rows[bond.GetEndAtomIdx()]
        candidate.AddBond(first, second, bond.GetBondType())
    candidate.ClearComputedProps()
    Chem.SanitizeMol(candidate)
    if any(candidate.GetBondBetweenAtoms(*pair).GetBondType() != order for pair, order in outside.items()):
        raise ValueError('片段改变了外部键级')
    if not fragment_matches(candidate, rows, template):
        raise ValueError('消毒后的分子图不再匹配建议片段')
    return candidate


def assess_fragment(entry, base, atom_rows, baseline):
    # 有临时全图时，用化学合法的局部替换估计性质变化。
    template = parse_piece(entry['smiles'])
    if template.GetNumBonds() == 0:
        raise ValueError('片段至少需要一条内部键')
    if base is None:
        return template, None, None, None
    candidate = _with_fragment(base, [atom_rows[index] for index in entry['atom_indices']], template)
    metrics = quality_metrics(candidate)
    gain = _utility(metrics) - _utility(baseline)
    if not np.isfinite(gain):
        raise ValueError('片段性质估算不是有限值')
    if gain < -1e-8:
        raise ValueError(f'整分子属性综合评分下降：{gain:.3f}')
    return template, candidate, metrics, gain


def fragment_matches(mol, rows, template):
    # 用真正重建的键级和形式电荷核对建议是否实现。
    for first, atom in enumerate(template.GetAtoms()):
        actual = mol.GetAtomWithIdx(rows[first])
        if (actual.GetAtomicNum(), actual.GetFormalCharge(), actual.GetIsAromatic()) != (
                atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsAromatic()):
            return False
        for second in range(first + 1, len(rows)):
            expected = template.GetBondBetweenAtoms(first, second)
            actual_bond = mol.GetBondBetweenAtoms(rows[first], rows[second])
            expected_order = expected.GetBondType() if expected else None
            actual_order = actual_bond.GetBondType() if actual_bond else None
            if expected_order != actual_order:
                return False
    return True
