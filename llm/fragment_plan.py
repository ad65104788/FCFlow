from dataclasses import dataclass
from itertools import combinations

from rdkit import Chem


@dataclass(frozen=True)
class FragmentPlan:
    molecule: Chem.Mol
    slots: tuple
    fragment_groups: tuple


_BOND_TYPES = {
    'single': Chem.BondType.SINGLE,
    'double': Chem.BondType.DOUBLE,
    'triple': Chem.BondType.TRIPLE,
}


def parse_piece(smiles):
    # 只接受单个真实重原子结构，保留 SMILES 的原子顺序。
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError('片段 SMILES 必须是非空字符串')
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0 or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError('片段 SMILES 必须可解析且连通')
    if any(atom.GetAtomicNum() <= 1 or atom.GetAtomMapNum() for atom in molecule.GetAtoms()):
        raise ValueError('片段不能含通配原子、显式氢原子槽位或原子映射号')
    return molecule


def compile_plan(payload, catalog, num_atoms):
    # 验证结构字段和片段库引用。
    if not isinstance(payload, dict) or payload.keys() != {'fragments', 'linkers', 'bonds'}:
        raise ValueError('计划必须包含 fragments、linkers 和 bonds')
    if not all(isinstance(entries, list) for entries in payload.values()) or not payload['fragments']:
        raise ValueError('计划字段必须是列表，且至少有一个片段')

    # 按 RDKit 原子顺序将每个片段和连接体绑定到独占槽位。
    assembled = Chem.RWMol()
    slot_to_atom, slot_to_group, groups = {}, {}, []
    for kind, source_key in (('fragments', 'id'), ('linkers', 'smiles')):
        for entry in payload[kind]:
            if not isinstance(entry, dict) or entry.keys() != {source_key, 'slots'}:
                raise ValueError(f'{kind} 的每一项必须包含 {source_key} 和 slots')
            source = entry[source_key]
            if not isinstance(source, str) or (kind == 'fragments' and source not in catalog):
                raise ValueError(f'{kind} 引用了无效的结构来源')
            molecule = parse_piece(catalog[source] if kind == 'fragments' else source)
            slots = entry['slots']
            if not isinstance(slots, list) or len(slots) != molecule.GetNumAtoms():
                raise ValueError('槽位数必须等于片段或连接体的重原子数')
            for atom_index, slot in enumerate(slots, start=assembled.GetNumAtoms()):
                if type(slot) is not int or not 0 <= slot < num_atoms or slot in slot_to_atom:
                    raise ValueError(f'原子槽位越界或重复：{slot!r}')
                slot_to_atom[slot] = atom_index
                slot_to_group[slot] = len(groups)
            groups.append(tuple(slot_to_atom[slot] for slot in slots))
            assembled.InsertMol(molecule)

    # 添加组间键，并检查每个连接体确实连接不同的组。
    neighbours = [set() for _ in groups]
    for bond in payload['bonds']:
        if not isinstance(bond, list) or len(bond) != 3:
            raise ValueError('每个组间键须为 [起点槽位, 终点槽位, 键型]')
        left, right, order = bond
        if (type(left) is not int or type(right) is not int or left not in slot_to_atom
                or right not in slot_to_atom or not isinstance(order, str) or order not in _BOND_TYPES):
            raise ValueError(f'组间键引用了无效槽位或键型：{bond!r}')
        left_group, right_group = slot_to_group[left], slot_to_group[right]
        first, second = slot_to_atom[left], slot_to_atom[right]
        if left_group == right_group or assembled.GetBondBetweenAtoms(first, second) is not None:
            raise ValueError(f'禁止组内键和重复添加的键：{bond!r}')
        assembled.AddBond(first, second, _BOND_TYPES[order])
        neighbours[left_group].add(right_group)
        neighbours[right_group].add(left_group)
    if any(len(group) < 2 for group in neighbours[len(payload['fragments']):]):
        raise ValueError('每个连接体必须连接至少两个不同的组')

    # 检查组合分子的价态、芳香性和连通性。
    molecule = assembled.GetMol()
    try:
        Chem.SanitizeMol(molecule)
    except ValueError as error:
        raise ValueError('组装后的分子未通过 RDKit 化学检查') from error
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError('计划中的片段和连接体必须组成一个连通结构')
    fragment_groups = tuple(groups[:len(payload['fragments'])])
    return FragmentPlan(molecule, tuple(slot_to_atom), fragment_groups)


def distance_pairs(plan):
    # 片段内部保形，键长与键角距离优先，连接体不锁全局构象。
    pairs = {
        pair: 0.2
        for group in plan.fragment_groups
        for pair in combinations(group, 2)
    }
    for atom in plan.molecule.GetAtoms():
        neighbours = sorted(neighbour.GetIdx() for neighbour in atom.GetNeighbors())
        for pair in combinations(neighbours, 2):
            pairs[pair] = 0.5
    for bond in plan.molecule.GetBonds():
        pair = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        pairs[pair] = 1.0
    return pairs
