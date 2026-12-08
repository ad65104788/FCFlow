import argparse
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import reconstruct, transforms
from utils.evaluation.chemical_validity import check_molecular_graph
from utils.evaluation.ligand_refinement import refine_ligand, refinement_path, source_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--protein-root', default='../CrossDocked2020/test_set')
    parser.add_argument('--vina-target', type=float, default=-11.0)
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--vina-budget', type=int, default=28)
    parser.add_argument('--pose-budget', type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1 or args.vina_budget < args.rounds or args.pose_budget < 0:
        parser.error('require 1 <= rounds <= vina-budget and pose-budget >= 0')
    if not args.source.name.startswith('result_'):
        parser.error('source must be a result_<id>.pt sampling file')
    RDLogger.DisableLog('rdApp.*')

    # 保留每个原始样本的位置，包括重建失败和断连的样本。
    digest = source_digest(args.source)
    sample = torch.load(args.source, map_location='cpu')
    positions = sample['pred_ligand_pos_traj']
    types = sample['pred_ligand_v_traj']
    if len(positions) != len(types):
        raise ValueError('Position and type trajectories have different sample counts')
    filename = sample['data'].ligand_filename
    molecules = [None] * len(positions)
    diagnostics = [None] * len(positions)
    for slot, (pos_traj, type_traj) in enumerate(zip(positions, types)):
        elements = transforms.get_atomic_number_from_index(type_traj[-1], mode='add_aromatic')
        aromatic = transforms.is_aromatic_from_index(type_traj[-1], mode='add_aromatic')
        try:
            mol = reconstruct.reconstruct_from_generated(pos_traj[-1].tolist(), elements, aromatic)
        except reconstruct.MolReconsError:
            continue
        report = check_molecular_graph(mol)
        if not (report['graph_valid'] and report['connected']):
            continue
        Chem.SanitizeMol(mol)
        parent, selected, count = refine_ligand(
            mol, filename, args.protein_root, args.vina_target, rounds=args.rounds, budget=args.vina_budget,
            pose_budget=args.pose_budget,
        )
        molecules[slot] = selected.molecule
        diagnostics[slot] = {
            'before': {'vina': parent.vina, **parent.chemistry},
            'after': {'vina': selected.vina, **selected.chemistry},
            'edits': selected.edits,
            'vina_candidates': count,
        }
        print(f'Slot {slot}: Vina {parent.vina:.3f} -> {selected.vina:.3f}, '
              f'QED {parent.chemistry["qed"]:.3f} -> {selected.chemistry["qed"]:.3f}, '
              f'{len(selected.edits)} edits, {count} scored', flush=True)

    # 原子替换不会覆盖原始采样轨迹。
    output = refinement_path(args.source)
    if source_digest(args.source) != digest:
        raise RuntimeError('Sampling artifact changed during refinement')
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save({'source_digest': digest, 'mols': molecules, 'diagnostics': diagnostics}, handle)
            handle.flush()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(output)


if __name__ == '__main__':
    main()
