from math import isfinite

import torch


def _positions(values):
    # 读取快照，不保留模型的计算图。
    positions = values.detach().to(device='cpu', dtype=torch.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not positions.isfinite().all():
        raise ValueError('坐标必须是有限值组成的 [原子数, 3] 张量')
    return positions


def _xyz(position):
    return [round(value, 3) for value in position.tolist()]


def build_ligand_snapshot(ligand_pos, ligand_v, atom_type_by_index, *, pair_cutoff=2.5):
    # 保留当前行号，兼容类别编号和采样循环中的 one-hot。
    positions = _positions(ligand_pos)
    types = ligand_v.detach().cpu()
    if types.ndim == 2 and types.shape[1] and types.isfinite().all():
        types = types.to(torch.float64).argmax(dim=1)
    if not len(positions) or types.shape != (len(positions),) or types.is_floating_point():
        raise ValueError('配体坐标与原子类型数量或类型不一致')
    atoms = []
    for index, type_index in enumerate(types.tolist()):
        if type_index not in atom_type_by_index:
            raise ValueError(f'未知配体原子类型：{type_index}')
        atomic_number, aromatic = atom_type_by_index[type_index]
        atoms.append({
            'index': index,
            'xyz_angstrom': _xyz(positions[index]),
            'type_index': type_index,
            'atomic_number': atomic_number,
            'aromatic': aromatic,
        })

    # 提供近邻距离作证据，不把近邻关系标成化学键。
    if not isfinite(pair_cutoff) or pair_cutoff <= 0:
        raise ValueError('近邻距离阈值必须是正数')
    first, second = torch.triu_indices(len(atoms), len(atoms), offset=1)
    distances = (positions[first] - positions[second]).norm(dim=1)
    nearby = distances <= pair_cutoff
    pairs = [
        [left, right, round(distance, 3)]
        for left, right, distance in zip(first[nearby].tolist(), second[nearby].tolist(), distances[nearby].tolist())
    ]
    return {'atoms': atoms, 'nearby_pairs_i_j_distance_angstrom': pairs}


def summarize_pocket(protein_pos, protein_elements, ligand_pos, *, atom_labels=None, cutoff=5.0):
    # 蛋白与配体必须在同一坐标系，标签可带链、残基和原子名。
    protein = _positions(protein_pos)
    ligand = _positions(ligand_pos)
    elements = torch.as_tensor(protein_elements).detach().cpu()
    if not len(ligand) or elements.shape != (len(protein),):
        raise ValueError('口袋元素数量与坐标不一致，或配体为空')
    if atom_labels is not None and len(atom_labels) != len(protein):
        raise ValueError('口袋原子标签数量与坐标不一致')
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError('口袋截取半径必须是正数')

    # 只保留靠近当前配体的口袋原子和最近接触距离。
    distances, nearest = torch.cdist(protein, ligand).min(dim=1)
    atoms = []
    for index in (distances <= cutoff).nonzero(as_tuple=True)[0].tolist():
        atom = {
            'index': index,
            'atomic_number': elements[index].item(),
            'xyz_angstrom': _xyz(protein[index]),
            'nearest_ligand_atom_index': nearest[index].item(),
            'distance_angstrom': round(distances[index].item(), 3),
        }
        if atom_labels is not None:
            atom['label'] = atom_labels[index]
        atoms.append(atom)
    return {'cutoff_angstrom': cutoff, 'atoms': atoms}
