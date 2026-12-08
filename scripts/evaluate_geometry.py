import argparse
from operator import ge, gt, le
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rdkit import Chem, DataStructs
from rdkit import RDLogger
import torch
from tqdm.auto import tqdm
from glob import glob
from collections import Counter

from utils.evaluation import eval_atom_type, scoring_func, analyze, eval_bond_length
from utils.evaluation import chemical_validity
from utils import misc, reconstruct, transforms
from utils.data import PDBProtein
from utils.evaluation.docking_qvina import QVinaDockingTask
from utils.evaluation.docking_vina import VinaDockingTask
from utils.evaluation.docking_safety import AtomOverlapError
from utils.evaluation.similarity import tanimoto_sim


def print_dict(d, logger):
    for k, v in d.items():
        if v is not None:
            logger.info(f'{k}:\t{v:.4f}')
        else:
            logger.info(f'{k}:\tNone')


def print_ring_ratio(all_ring_sizes, logger):
    if not all_ring_sizes:
        return
    for ring_size in range(3, 10):
        n_mol = 0
        for counter in all_ring_sizes:
            if ring_size in counter:
                n_mol += 1
        logger.info(f'ring size: {ring_size} ratio: {n_mol / len(all_ring_sizes):.3f}')


def report_metric_targets(chemistry, vina_scores, logger, profile='default'):
    # 化学指标按成功计算的连通分子汇总，Vina 单独统计。
    def summarize(values):
        return (float(np.mean(values)), float(np.median(values))) if len(values) else (None, None)

    qed_mean, qed_median = summarize([item['qed'] for item in chemistry])
    sa_mean, sa_median = summarize([item['sa'] for item in chemistry])
    lipinski_mean, lipinski_median = summarize([item['lipinski'] for item in chemistry])
    lower, upper = scoring_func.LOGP_RANGE
    logp_ratio, _ = summarize([lower <= item['logp'] <= upper for item in chemistry])
    vina_mean, vina_median = summarize(vina_scores)
    comparisons = (
        ('qed_mean', qed_mean, gt, '>', 0.40),
        ('sa_mean', sa_mean, gt, '>', 0.57),
        ('lipinski_mean', lipinski_mean, gt, '>', 3),
        ('lipinski_median', lipinski_median, ge, '>=', 4),
        ('logp_ratio', logp_ratio, ge, '>=', 0.50),
        ('vina_mean', vina_mean, le, '<=', -7.5),
    )
    if profile == 'pocket7':
        comparisons = (
            ('qed_mean', qed_mean, gt, '>', 0.40),
            ('sa_mean', sa_mean, gt, '>', 0.42),
            ('lipinski_mean', lipinski_mean, gt, '>', 3),
            ('logp_ratio', logp_ratio, gt, '>', 0.50),
            ('vina_mean', vina_mean, le, '<=', -11.0),
        )

    # 缺少可评估样本时记录不可用，不将缺失值当作零。
    targets = {}
    for name, value, compare, symbol, threshold in comparisons:
        passed = None if value is None else compare(value, threshold)
        targets[name] = {'value': value, 'operator': symbol, 'target': threshold, 'passed': passed}
        logger.info('Target %s %s %s: %s (%s)', name, symbol, threshold,
                    f'{value:.3f}' if value is not None else 'N/A',
                    'PASS' if passed else 'FAIL' if passed is not None else 'N/A')
    return {
        'chemistry_count': len(chemistry), 'vina_count': len(vina_scores),
        'qed_median': qed_median, 'sa_median': sa_median, 'vina_median': vina_median,
        'targets': targets,
    }


def vina_affinities(results, mode=None):
    # 每种对接口径单独计数，不因另一种口径失败而丢掉已有分数。
    scores = []
    for result in results:
        docking = result['vina']
        if not docking:
            continue
        entries = docking.get(mode) if mode is not None else docking
        if entries and np.isfinite(entries[0]['affinity']):
            scores.append(entries[0]['affinity'])
    return scores


def summarize(values):
    values = list(values)
    if not values:
        return {'mean': None, 'median': None, 'count': 0}
    return {'mean': float(np.mean(values)), 'median': float(np.median(values)), 'count': len(values)}


def report_generated_metrics(results, reference_mols, reference_affinities, docking_mode, logger):
    """Summarize per-pocket affinity-hit ratio, reference similarity, and diversity."""
    by_ligand = {}
    for result in results:
        key = result['ligand_filename']
        reference = reference_mols.get(key)
        if reference is None:
            continue
        entry = by_ligand.setdefault(key, {'similarities': [], 'affinity_hits': [], 'mols': []})
        entry['similarities'].append(tanimoto_sim(result['mol'], reference))
        entry['mols'].append(result['mol'])

        candidate_scores = vina_affinities([result], 'score_only' if docking_mode != 'qvina' else None)
        ref_score = reference_affinities.get(key)
        if candidate_scores and ref_score is not None:
            # Vina-family scores are energies: lower (more negative) means stronger predicted affinity.
            entry['affinity_hits'].append(candidate_scores[0] < ref_score)

    pocket_affinity_ratios, pocket_similarities, pocket_diversities = [], [], []
    for entry in by_ligand.values():
        if entry['affinity_hits']:
            pocket_affinity_ratios.append(float(np.mean(entry['affinity_hits'])))
        if entry['similarities']:
            pocket_similarities.append(float(np.mean(entry['similarities'])))
        mols = entry['mols']
        if len(mols) >= 2:
            fingerprints = [Chem.RDKFingerprint(mol) for mol in mols]
            pair_distances = [1.0 - DataStructs.TanimotoSimilarity(fingerprints[i], fingerprints[j])
                              for i in range(len(fingerprints)) for j in range(i + 1, len(fingerprints))]
            pocket_diversities.append(float(np.mean(pair_distances)))

    metrics = {
        'high_affinity_fraction': summarize(pocket_affinity_ratios),
        'similarity_to_reference': summarize(pocket_similarities),
        'diversity': summarize(pocket_diversities),
    }
    for name, values in metrics.items():
        logger.info('%s: Mean: %s Median: %s (n=%d pockets)', name,
                    'N/A' if values['mean'] is None else f"{values['mean']:.3f}",
                    'N/A' if values['median'] is None else f"{values['median']:.3f}", values['count'])
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sample_path', type=str)
    parser.add_argument('--verbose', type=eval, default=False)
    parser.add_argument('--eval_step', type=int, default=-1)
    parser.add_argument('--eval_num_examples', type=int, default=None)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--data-id', type=int)
    selection.add_argument('--data-id-range', nargs=2, type=int, metavar=('START', 'END'))
    parser.add_argument('--skip-missing', action='store_true')
    parser.add_argument('--target-profile', choices=['default', 'pocket7'], default='default')
    parser.add_argument('--refined', action='store_true')
    parser.add_argument('--save', type=eval, default=True)
    parser.add_argument('--protein_root', type=str, default='../CrossDocked2020/test_set')
    parser.add_argument('--ligand_root', type=str, default=None,
                        help='Root containing reference ligand SDF files (defaults to protein_root)')
    parser.add_argument('--atom_enc_mode', type=str, default='add_aromatic')
    parser.add_argument('--docking_mode', type=str, choices=['qvina', 'vina_score', 'vina_dock', 'none'], default='vina_score')
    parser.add_argument('--exhaustiveness', type=int, default=64)
    args = parser.parse_args()
    if args.refined and args.eval_step != -1:
        parser.error('--refined requires the final sampling step')
    if args.refined and args.data_id is None and args.data_id_range is None:
        parser.error('--refined requires --data-id or --data-id-range')
    if args.target_profile == 'pocket7' and (args.data_id != 7 or args.docking_mode not in ('vina_score', 'vina_dock')):
        parser.error('pocket7 requires --data-id 7 and Vina score_only evaluation')

    if args.data_id_range is not None:
        start_id, end_id = args.data_id_range
        if start_id > end_id:
            parser.error('--data-id-range requires START <= END')
        data_ids = range(start_id, end_id + 1)
    elif args.data_id is not None:
        data_ids = [args.data_id]
    else:
        data_ids = None

    missing = []
    if data_ids is None:
        results_fn_list = glob(os.path.join(args.sample_path, '*result_*.pt'))
        results_fn_list = sorted(results_fn_list, key=lambda x: int(os.path.basename(x)[:-3].split('_')[-1]))
    else:
        results_fn_list = [os.path.join(args.sample_path, f'result_{data_id}.pt') for data_id in data_ids]
        missing = [os.path.basename(path) for path in results_fn_list
                   if not os.path.isfile(path) or os.path.getsize(path) == 0]
        if missing and not args.skip_missing:
            parser.error(f'cannot find {", ".join(missing)} in {args.sample_path}')
        # 按显式选项跳过缺失或空的采样文件。
        if missing:
            results_fn_list = [path for path in results_fn_list if os.path.basename(path) not in missing]
    if not results_fn_list:
        parser.error('no sampling results available for evaluation')

    eval_dir = 'eval_results' if args.data_id is None else f'eval_results_{args.data_id}'
    if args.refined:
        eval_dir += '_refined'
    result_path = os.path.join(args.sample_path, eval_dir)
    os.makedirs(result_path, exist_ok=True)
    logger = misc.get_logger('evaluate', log_dir=result_path)
    ligand_root = args.ligand_root or args.protein_root
    if missing:
        logger.warning('Skipping missing or empty sampling files: %s', ', '.join(missing))
    if not args.verbose:
        RDLogger.DisableLog('rdApp.*')

    if args.eval_num_examples is not None:
        results_fn_list = results_fn_list[:args.eval_num_examples]
    num_examples = len(results_fn_list)
    logger.info(f'Load generated data done! {num_examples} examples in total.')

    num_samples = 0
    all_mol_stable, all_atom_stable, all_n_atom = 0, 0, 0
    n_recon_success, n_eval_success, n_complete = 0, 0, 0
    n_graph_valid, n_connected, n_geometry_checked, n_geometry_check_error = 0, 0, 0, 0
    chemical_issue_counts = Counter()
    geometry_issue_counts = Counter()
    results = []
    all_pair_dist, all_bond_dist = [], []
    all_atom_types = Counter()
    success_pair_dist, success_atom_types = [], Counter()
    chemistry = []
    for example_idx, r_name in enumerate(tqdm(results_fn_list, desc='Eval')):
        r = torch.load(r_name)  # ['data', 'pred_ligand_pos', 'pred_ligand_v', 'pred_ligand_pos_traj', 'pred_ligand_v_traj']
        all_pred_ligand_pos = r['pred_ligand_pos_traj']  # [num_samples, num_steps, num_atoms, 3]
        all_pred_ligand_v = r['pred_ligand_v_traj']
        num_samples += len(all_pred_ligand_pos)
        refined = None
        if args.refined:
            from utils.evaluation.ligand_refinement import load_refined

            refined = load_refined(r_name, len(all_pred_ligand_pos))

        for sample_idx, (pred_pos, pred_v) in enumerate(zip(all_pred_ligand_pos, all_pred_ligand_v)):
            pred_pos, pred_v = pred_pos[args.eval_step], pred_v[args.eval_step]

            # stability check
            pred_atom_type = transforms.get_atomic_number_from_index(pred_v, mode=args.atom_enc_mode)
            all_atom_types += Counter(pred_atom_type)
            r_stable = analyze.check_stability(pred_pos, pred_atom_type)
            all_mol_stable += r_stable[0]
            all_atom_stable += r_stable[1]
            all_n_atom += r_stable[2]

            pair_dist = eval_bond_length.pair_distance_from_pos_v(pred_pos, pred_atom_type)
            all_pair_dist += pair_dist

            # reconstruction
            try:
                pred_aromatic = transforms.is_aromatic_from_index(pred_v, mode=args.atom_enc_mode)
                mol = reconstruct.reconstruct_from_generated(pred_pos, pred_atom_type, pred_aromatic)
            except reconstruct.MolReconsError:
                if args.verbose:
                    logger.warning('Reconstruct failed %s' % f'{example_idx}_{sample_idx}')
                continue
            n_recon_success += 1
            if refined is not None and refined[sample_idx] is not None:
                mol = refined[sample_idx]
                pred_pos = mol.GetConformer().GetPositions()
                pred_atom_type = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
                pred_v = None
                pair_dist = eval_bond_length.pair_distance_from_pos_v(pred_pos, pred_atom_type)

            # 对所有重建样本统计化学图与连通性，只有两者通过才进入性质评估。
            graph_report = chemical_validity.check_molecular_graph(mol)
            n_graph_valid += int(graph_report['graph_valid'])
            n_connected += int(graph_report['connected'])
            chemical_issue_counts.update(name for name, issues in graph_report['issues'].items() if issues)
            if not (graph_report['graph_valid'] and graph_report['connected']):
                continue
            n_complete += 1
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol)

            # 几何检查只记录诊断，不影响化学性质计分。
            try:
                chemical_report = chemical_validity.check_chemical_validity(mol, graph_report=graph_report)
            except Exception as exc:
                chemical_report = {
                    **graph_report, 'valid': False,
                    'issues': {**graph_report['issues'], 'geometry_checker_error': [{'message': str(exc)}]},
                    'skipped': {}
                }
                n_geometry_check_error += 1
            else:
                n_geometry_checked += 1
                geometry_issue_counts.update(name for name, issues in chemical_report['issues'].items()
                                             if issues and name not in graph_report['issues'])
                geometry_issue_counts.update(f'{name}_skipped' for name in chemical_report['skipped'])

            # 化学属性不因对接失败而被排除。
            try:
                chem_results = scoring_func.get_chem(mol, details=True)
                if not all(np.isfinite(chem_results[key]) for key in ('qed', 'sa', 'lipinski', 'logp')):
                    raise ValueError('Non-finite chemical metric')
            except Exception as exc:
                logger.warning('Chemistry scoring failed for %s sample %d: %s', os.path.basename(r_name), sample_idx, exc)
                continue
            chemistry.append(chem_results)

            vina_results = None
            try:
                if args.docking_mode == 'qvina':
                    vina_task = QVinaDockingTask.from_generated_mol(
                        mol, r['data'].ligand_filename, protein_root=args.protein_root)
                    vina_results = vina_task.run_sync()
                elif args.docking_mode in ['vina_score', 'vina_dock']:
                    vina_task = VinaDockingTask.from_generated_mol(
                        mol, r['data'].ligand_filename, protein_root=args.protein_root)
                    vina_results = {}
                    modes = ('score_only', 'minimize', 'dock') if args.docking_mode == 'vina_dock' else ('score_only', 'minimize')
                    for mode in modes:
                        try:
                            vina_results[mode] = vina_task.run(mode=mode, exhaustiveness=args.exhaustiveness)
                        except Exception as exc:
                            logger.warning('Vina %s failed for %s sample %d: %s', mode, os.path.basename(r_name), sample_idx, exc)
            except AtomOverlapError as exc:
                logger.warning('Skip docking for %s sample %d: %s', os.path.basename(r_name), sample_idx, exc)
            except Exception as exc:
                logger.warning('Docking failed for %s sample %d: %s', os.path.basename(r_name), sample_idx, exc)
            if args.docking_mode == 'none' or vina_results:
                n_eval_success += 1

            # 几何统计也不因对接失败而丢掉已通过化学检查的样本。
            bond_dist = eval_bond_length.bond_distance_from_mol(mol)
            all_bond_dist += bond_dist

            success_pair_dist += pair_dist
            success_atom_types += Counter(pred_atom_type)

            results.append({
                'sample_idx': sample_idx,
                'mol': mol,
                'smiles': smiles,
                'ligand_filename': r['data'].ligand_filename,
                'pred_pos': pred_pos,
                'pred_v': pred_v,
                'chem_results': chem_results,
                'chemical_validity': chemical_report,
                'vina': vina_results
            })
    logger.info(f'Evaluate done! {num_samples} samples in total.')

    sample_denominator = max(1, num_samples)
    fraction_mol_stable = all_mol_stable / sample_denominator
    fraction_atm_stable = all_atom_stable / max(1, all_n_atom)
    fraction_recon = n_recon_success / sample_denominator
    fraction_eval = n_eval_success / sample_denominator
    fraction_complete = n_complete / sample_denominator
    validity_dict = {
        'mol_stable': fraction_mol_stable,
        'atm_stable': fraction_atm_stable,
        'recon_success': fraction_recon,
        'eval_success': fraction_eval,
        'complete': fraction_complete,
        'connected': n_connected / sample_denominator,
        'chemical_valid': n_graph_valid / sample_denominator,
        'chemical_valid_among_connected': n_complete / max(1, n_connected),
        'geometry_check_error': n_geometry_check_error / max(1, n_complete),
    }
    for issue_name, issue_count in sorted(chemical_issue_counts.items()):
        validity_dict[f'graph_{issue_name}'] = issue_count / max(1, n_recon_success)
    for issue_name, issue_count in sorted(geometry_issue_counts.items()):
        validity_dict[f'geometry_{issue_name}'] = issue_count / max(1, n_geometry_checked)
    print_dict(validity_dict, logger)
    if args.refined:
        logger.info('Reconstruction and atom stability use raw trajectories. Chemistry and Vina use refined molecules.')
    logger.info('Chemically valid and complete: %d/%d (target around 80%%)', n_complete, num_samples)

    c_bond_length_profile = eval_bond_length.get_bond_length_profile(all_bond_dist)
    c_bond_length_dict = eval_bond_length.eval_bond_length_profile(c_bond_length_profile)
    logger.info('JS bond distances of complete mols: ')
    print_dict(c_bond_length_dict, logger)

    if success_atom_types:
        success_pair_length_profile = eval_bond_length.get_pair_length_profile(success_pair_dist)
        success_js_metrics = eval_bond_length.eval_pair_length_profile(success_pair_length_profile)
        print_dict(success_js_metrics, logger)
        atom_type_js = eval_atom_type.eval_atom_type_distribution(success_atom_types)
        logger.info('Atom type JS: %.4f' % atom_type_js)
        if args.save:
            eval_bond_length.plot_distance_hist(success_pair_length_profile,
                                                metrics=success_js_metrics,
                                                save_path=os.path.join(result_path, f'pair_dist_hist_{args.eval_step}.png'))

    logger.info('Number of reconstructed mols: %d, complete mols: %d, evaluated mols: %d' % (
        n_recon_success, n_complete, len(results)))

    vina_scores = []
    if chemistry:
        for key in ('qed', 'sa', 'lipinski'):
            values = [item[key] for item in chemistry]
            logger.info('%s: Mean: %.3f Median: %.3f', key.upper(), np.mean(values), np.median(values))
        logger.info('logP ratio (-0.4 <= logP <= 5.6): %.3f',
                    np.mean([-0.4 <= item['logp'] <= 5.6 for item in chemistry]))
    if results and args.docking_mode == 'qvina':
        vina_scores = vina_affinities(results)
        if vina_scores:
            logger.info('QVina: Mean: %.3f Median: %.3f (n=%d)', np.mean(vina_scores), np.median(vina_scores), len(vina_scores))
    elif results and args.docking_mode in ['vina_dock', 'vina_score']:
        vina_scores = vina_affinities(results, 'score_only')
        for label, scores in (('Score', vina_scores), ('Min', vina_affinities(results, 'minimize')),
                              ('Dock', vina_affinities(results, 'dock'))):
            if scores:
                logger.info('Vina %s: Mean: %.3f Median: %.3f (n=%d)', label, np.mean(scores), np.median(scores), len(scores))

    reference_mols, reference_affinities = {}, {}
    for ligand_filename in dict.fromkeys(result['ligand_filename'] for result in results):
        reference_path = os.path.join(ligand_root, ligand_filename)
        try:
            reference = next((mol for mol in Chem.SDMolSupplier(reference_path) if mol is not None), None)
            if reference is None:
                raise ValueError('No readable molecule in reference SDF')
            Chem.SanitizeMol(reference)
            reference_mols[ligand_filename] = reference
            if args.docking_mode == 'qvina':
                scores = QVinaDockingTask.from_generated_mol(
                    reference, ligand_filename, protein_root=args.protein_root).run_sync()
                if scores and np.isfinite(scores[0]['affinity']):
                    reference_affinities[ligand_filename] = scores[0]['affinity']
            elif args.docking_mode in ('vina_score', 'vina_dock'):
                scores = VinaDockingTask.from_generated_mol(
                    reference, ligand_filename, protein_root=args.protein_root).run(
                        mode='score_only', exhaustiveness=args.exhaustiveness)
                if scores and np.isfinite(scores[0]['affinity']):
                    reference_affinities[ligand_filename] = scores[0]['affinity']
        except Exception as exc:
            logger.warning('Reference evaluation failed for %s: %s', ligand_filename, exc)

    generated_metrics = report_generated_metrics(
        results, reference_mols, reference_affinities, args.docking_mode, logger)
    target_report = report_metric_targets(chemistry, vina_scores, logger, args.target_profile)
    target_report['generated_metrics'] = generated_metrics
    if args.target_profile == 'pocket7':
        joint_hits = sum(
            result['chem_results']['qed'] > 0.4 and result['chem_results']['sa'] > 0.42
            and result['chem_results']['lipinski'] > 3
            and scoring_func.LOGP_RANGE[0] <= result['chem_results']['logp'] <= scoring_func.LOGP_RANGE[1]
            and any(score <= -11.0 for score in vina_affinities([result], 'score_only'))
            for result in results
        )
        target_report['joint_hits'] = joint_hits
        logger.info('Joint hits (Vina <= -11 and per-molecule chemistry thresholds): %d/%d', joint_hits, num_samples)
    logger.info('Metric denominators: chemistry=%d, Vina=%d, complete=%d, total=%d',
                target_report['chemistry_count'], target_report['vina_count'], n_complete, num_samples)
    print_ring_ratio([item['ring_size'] for item in chemistry], logger)

    if args.save:
        torch.save({
            'stability': validity_dict,
            'metric_targets': target_report,
            'generated_metrics': generated_metrics,
            'bond_length': all_bond_dist,
            'all_results': results
        }, os.path.join(result_path, f'metrics_{args.eval_step}.pt'))
