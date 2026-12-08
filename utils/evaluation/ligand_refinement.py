from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem, rdBase

from utils.evaluation.scoring_func import LOGP_RANGE, get_chem


@dataclass
class Candidate:
    molecule: Chem.Mol
    chemistry: dict
    edits: tuple = ()
    vina: float = float('inf')


def chemical_deficit(chemistry):
    logp = chemistry['logp']
    return (4 * max(0.401 - chemistry['qed'], 0)
            + 2 * max(0.421 - chemistry['sa'], 0)
            + 0.2 * max(4 - chemistry['lipinski'], 0)
            + max(LOGP_RANGE[0] - logp, logp - LOGP_RANGE[1], 0) / 4)


def _edits(molecule):
    # 保留骨架，枚举降疏水性、减小尺寸和减少不饱和警示的改动。
    for atom in molecule.GetAtoms():
        row = atom.GetIdx()
        if atom.GetAtomicNum() != 6 or atom.GetIsAromatic() or atom.GetFormalCharge():
            continue
        if atom.GetDegree() == 1:
            neighbour = atom.GetNeighbors()[0].GetIdx()
            chain = [row]
            while len(chain) < 4 and molecule.GetAtomWithIdx(neighbour).GetDegree() == 2:
                chain.append(neighbour)
                neighbour = next(atom.GetIdx() for atom in molecule.GetAtomWithIdx(neighbour).GetNeighbors()
                                 if atom.GetIdx() != chain[-2])
            for length in range(1, len(chain) + 1):
                side = tuple(chain[:length])
                edited = Chem.RWMol(molecule)
                for deleted in sorted(side, reverse=True):
                    edited.RemoveAtom(deleted)
                yield edited, ('trim', side)
        if atom.GetDegree() <= 3:
            for element in (7, 8) if atom.GetDegree() <= 2 else (7,):
                edited = Chem.RWMol(molecule)
                edited.ReplaceAtom(row, Chem.Atom(element))
                yield edited, ('replace', row, element)

    # 保持原子位置，允许局部键级改变。
    for bond in molecule.GetBonds():
        if bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
            edited = Chem.RWMol(molecule)
            edited.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            yield edited, ('saturate', bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())

    # 枚举六元环的芳构化，价态和环外键由 RDKit 复核。
    for ring in molecule.GetRingInfo().AtomRings():
        if len(ring) != 6 or any(molecule.GetAtomWithIdx(row).GetAtomicNum() not in (6, 7) for row in ring):
            continue
        bonds = [molecule.GetBondBetweenAtoms(first, second) for first, second in zip(ring, (*ring[1:], ring[0]))]
        if not any(bond.GetBondType() == Chem.BondType.DOUBLE for bond in bonds):
            continue
        edited = Chem.RWMol(molecule)
        for bond in bonds:
            replacement = edited.GetBondWithIdx(bond.GetIdx())
            replacement.SetBondType(Chem.BondType.AROMATIC)
            replacement.SetIsAromatic(True)
        for row in ring:
            edited.GetAtomWithIdx(row).SetIsAromatic(True)
        yield edited, ('aromatize', ring)


def propose_candidates(molecule, rounds=7, beam_width=10, budget=28):
    # 保留不同编辑深度的化学候选，以免只测试最重的编辑。
    parent = Candidate(molecule, get_chem(molecule, details=True))
    beam = [parent]
    seen = {Chem.MolToSmiles(molecule)}
    shortlist = []
    per_round = max(1, budget // rounds)
    for _ in range(rounds):
        expanded = []
        for previous in beam:
            for edited, change in _edits(previous.molecule):
                with rdBase.BlockLogs():
                    status = Chem.SanitizeMol(edited, catchErrors=True)
                if status != Chem.SanitizeFlags.SANITIZE_NONE or any(
                    atom.GetNumRadicalElectrons() for atom in edited.GetAtoms()
                ):
                    continue
                key = Chem.MolToSmiles(edited)
                if key in seen or len(Chem.GetMolFrags(edited)) != 1:
                    continue
                seen.add(key)
                chemistry = get_chem(edited, details=True)
                expanded.append(Candidate(edited, chemistry, (*previous.edits, change)))
        if not expanded:
            break
        expanded.sort(key=lambda item: (chemical_deficit(item.chemistry), -item.chemistry['qed']))
        beam = expanded[:beam_width]
        shortlist.extend(expanded[:per_round])
    return parent, shortlist[:budget]


def choose_candidate(candidates, vina_target=-11.0):
    # 同时按实测化学差距与 Vina 差距搜索，每个槽位只交付一个分子。
    scored = [candidate for candidate in candidates if isfinite(candidate.vina)]
    if not scored:
        return candidates[0]

    def rank(candidate):
        deficit = chemical_deficit(candidate.chemistry)
        affinity_gap = max(candidate.vina - vina_target, 0)
        return deficit + affinity_gap / 3, candidate.vina, -candidate.chemistry['qed']

    return min(scored, key=rank)


def _pdbqt_coordinates(text):
    return {
        int(line[6:11]): [float(line[start:start + 8]) for start in (30, 38, 46)]
        for line in text.splitlines() if line.startswith(('ATOM  ', 'HETATM'))
    }


def _apply_pose(molecule, original_pdbqt, pose):
    # 用输入坐标对齐 PDBQT 序号，再将局部优化结果写回重原子。
    initial = _pdbqt_coordinates(Path(original_pdbqt).read_text())
    final = _pdbqt_coordinates(pose)
    if not initial or initial.keys() != final.keys():
        raise ValueError('Vina pose does not preserve input atom serials')
    positions = molecule.GetConformer().GetPositions()
    coordinates = np.asarray(list(initial.values()))
    distances = np.linalg.norm(positions[:, None] - coordinates, axis=-1)
    matches = distances < 0.002
    if not (np.all(matches.sum(axis=1) == 1) and np.all(matches.sum(axis=0) <= 1)):
        raise ValueError('Cannot uniquely map Vina pose to input heavy atoms')
    updated = Chem.Mol(molecule)
    serials = list(initial)
    for row, column in enumerate(matches.argmax(axis=1)):
        updated.GetConformer().SetAtomPosition(row, final[serials[column]])
    return updated


def refine_ligand(molecule, ligand_filename, protein_root, vina_target, *, rounds=7, budget=28, pose_budget=4):
    from utils.evaluation.docking_vina import VinaDockingTask

    # 用同一受体和同一打分模式复核原分子与候选。
    parent, options = propose_candidates(molecule, rounds=rounds, budget=budget)
    candidates = [parent, *options]
    with TemporaryDirectory(prefix='fcflow-vina-') as scratch:
        def make_task(mol):
            return VinaDockingTask.from_generated_mol(
                mol, ligand_filename, protein_root=protein_root, tmp_dir=scratch,
            )

        for candidate in candidates:
            try:
                candidate.vina = float(make_task(candidate.molecule).run('score_only', cpu=1)[0]['affinity'])
            except (RuntimeError, ValueError, OSError):
                continue

        # 只优化排名靠前的少量姿势，并重新用 score_only 打分。
        remaining = [item for item in candidates if isfinite(item.vina)]
        for _ in range(min(pose_budget, len(remaining))):
            candidate = choose_candidate(remaining, vina_target)
            remaining = [item for item in remaining if item is not candidate]
            try:
                task = make_task(candidate.molecule)
                pose = task.run('minimize', cpu=1)[0]['pose']
                updated = _apply_pose(candidate.molecule, Path(task.ligand_path).with_suffix('.pdbqt'), pose)
                score = float(make_task(updated).run('score_only', cpu=1)[0]['affinity'])
            except (RuntimeError, ValueError, OSError):
                continue
            if score < candidate.vina:
                candidates.append(Candidate(updated, candidate.chemistry, (*candidate.edits, ('pose',)), score))
    return parent, choose_candidate(candidates, vina_target), sum(isfinite(item.vina) for item in candidates)


def refinement_path(source):
    source = Path(source)
    return source.with_name(source.stem.replace('result_', 'refined_', 1) + source.suffix)


def source_digest(source):
    digest = sha256()
    with open(source, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_refined(source, count):
    import torch

    report = torch.load(refinement_path(source), map_location='cpu')
    if report['source_digest'] != source_digest(source) or len(report['mols']) != count:
        raise ValueError('Refinement does not match the current sampling artifact')
    return report['mols']
