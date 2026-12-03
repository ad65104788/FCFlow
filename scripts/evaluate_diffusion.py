import argparse
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rdkit import Chem
from rdkit import RDLogger
import torch
from tqdm.auto import tqdm
from glob import glob
from collections import Counter

from utils.evaluation import eval_atom_type, scoring_func, analyze, eval_bond_length
from utils import misc, reconstruct, transforms


def evaluate_sample(connection, pred_pos, pred_v, ligand_filename, options):
    """Run all per-molecule native code outside the main evaluation process."""
    if os.name == 'posix':
        os.setsid()  # Also allow cleanup of external docking subprocesses.
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stage = 'stability'
    try:
        if not options['verbose']:
            RDLogger.DisableLog('rdApp.*')
        connection.send({'stage': stage})
        pred_atom_type = transforms.get_atomic_number_from_index(pred_v, mode=options['atom_enc_mode'])
        stable = analyze.check_stability(pred_pos, pred_atom_type)
        pair_dist = eval_bond_length.pair_distance_from_pos_v(pred_pos, pred_atom_type)
        stage = 'reconstruction'
        connection.send({'stage': stage, 'stable': stable, 'pair_dist': pair_dist,
                         'atom_types': Counter(pred_atom_type)})
        pred_aromatic = transforms.is_aromatic_from_index(pred_v, mode=options['atom_enc_mode'])
        mol = reconstruct.reconstruct_from_generated(pred_pos, pred_atom_type, pred_aromatic)
        smiles = Chem.MolToSmiles(mol)
        connection.send({'reconstructed': True})
        if '.' in smiles:
            connection.send({'status': 'incomplete'})
            return

        stage = 'chemistry'
        connection.send({'stage': stage, 'complete': True})
        chem_results = scoring_func.get_chem(mol)
        bond_dist = eval_bond_length.bond_distance_from_mol(mol)
        stage = 'docking'
        connection.send({'stage': stage})
        vina_results = None
        if options['docking_mode'] == 'qvina':
            from utils.evaluation.docking_qvina import QVinaDockingTask
            vina_task = QVinaDockingTask.from_generated_mol(
                mol, ligand_filename, protein_root=options['protein_root'])
            vina_results = vina_task.run_sync()
            if not vina_results:
                raise ValueError('QVina returned no poses')
        elif options['docking_mode'] in ['vina_score', 'vina_dock']:
            from utils.evaluation.docking_vina import VinaDockingTask
            vina_task = VinaDockingTask.from_generated_mol(
                mol, ligand_filename, protein_root=options['protein_root'])
            vina_results = {
                'score_only': vina_task.run(mode='score_only', exhaustiveness=options['exhaustiveness']),
                'minimize': vina_task.run(mode='minimize', exhaustiveness=options['exhaustiveness'])
            }
            if options['docking_mode'] == 'vina_dock':
                vina_results['dock'] = vina_task.run(mode='dock', exhaustiveness=options['exhaustiveness'])
            if any(not poses for poses in vina_results.values()):
                raise ValueError('Vina returned no poses')

        result = {
            'mol': mol, 'smiles': smiles, 'ligand_filename': ligand_filename,
            'pred_pos': pred_pos, 'pred_v': pred_v,
            'chem_results': chem_results, 'vina': vina_results
        }
        connection.send({'status': 'ok', 'result': result, 'bond_dist': bond_dist})
    except Exception as exc:
        connection.send({'status': 'error', 'error': f'{type(exc).__name__}: {exc}',
                         'stage': stage, 'traceback': traceback.format_exc()})
    finally:
        connection.close()


def _stop_worker(process):
    """Stop the worker and, on POSIX, any external tools it started."""
    if os.name == 'posix':
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            if process.is_alive():
                process.kill()
    elif process.is_alive():
        process.kill()
    process.join()


def run_isolated_evaluation(pred_pos, pred_v, ligand_filename, options, timeout):
    # A fresh interpreter avoids inheriting native library thread/lock state.
    context = mp.get_context('spawn')
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=evaluate_sample,
                              args=(writer, pred_pos, pred_v, ligand_filename, options))
    outcome = {'stage': 'startup'}
    try:
        process.start()
        writer.close()
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                outcome.update(status='error', error=f'timed out after {timeout:g}s')
                break
            if reader.poll(min(remaining, 0.1)):
                try:
                    outcome.update(reader.recv())
                except (EOFError, OSError):
                    break
            elif not process.is_alive():
                break
        process.join(timeout=max(0, deadline - time.monotonic()))
        if process.is_alive():
            outcome.update(status='error', error=f'timed out after {timeout:g}s')
        elif process.exitcode != 0:
            code = process.exitcode
            reason = signal.Signals(-code).name if code < 0 else f'exit code {code}'
            outcome.update(status='error', error=f'worker terminated with {reason}')
        elif 'status' not in outcome:
            outcome.update(status='error', error='worker exited without a result')
    except (OSError, EOFError) as exc:
        outcome.update(status='error', error=f'worker communication failed: {exc}')
    finally:
        reader.close()
        writer.close()
        if process.pid is not None:
            _stop_worker(process)
            process.close()
    return outcome


def chemical_summary(results):
    """Use the same successfully evaluated molecules as QED and SA."""
    chem = [r['chem_results'] for r in results]
    summary = {'num_molecules': len(chem)}
    for key in ['qed', 'sa', 'lipinski', 'logp']:
        values = [r[key] for r in chem]
        summary[f'{key}_mean'] = float(np.mean(values)) if values else float('nan')
        summary[f'{key}_median'] = float(np.median(values)) if values else float('nan')
    summary['lipinski_pass_ratio'] = float(np.mean([r['lipinski'] == 5 for r in chem])) if chem else float('nan')
    summary['logp_ratio'] = float(np.mean([-0.4 <= r['logp'] <= 5.6 for r in chem])) if chem else float('nan')
    return summary


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else float('nan')


def log_mean_median(name, values, logger):
    mean = np.mean(values) if values else float('nan')
    median = np.median(values) if values else float('nan')
    logger.info('%s: Mean: %.3f Median: %.3f', name, mean, median)


def print_dict(d, logger):
    for k, v in d.items():
        if v is not None:
            logger.info(f'{k}:\t{v:.4f}')
        else:
            logger.info(f'{k}:\tNone')


def print_ring_ratio(all_ring_sizes, logger):
    if not all_ring_sizes:
        logger.info('Ring ratios: unavailable (no evaluated molecules)')
        return
    for ring_size in range(3, 10):
        n_mol = 0
        for counter in all_ring_sizes:
            if ring_size in counter:
                n_mol += 1
        logger.info(f'ring size: {ring_size} ratio: {n_mol / len(all_ring_sizes):.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sample_path', type=str)
    parser.add_argument('--verbose', type=eval, default=False)
    parser.add_argument('--eval_step', type=int, default=-1)
    parser.add_argument('--eval_num_examples', type=int, default=None)
    parser.add_argument('--save', type=eval, default=True)
    parser.add_argument('--protein_root', type=str, default='../CrossDocked2020/test_set')
    parser.add_argument('--atom_enc_mode', type=str, default='add_aromatic')
    parser.add_argument('--docking_mode', type=str, choices=['qvina', 'vina_score', 'vina_dock', 'none'], default='vina_score')
    parser.add_argument('--exhaustiveness', type=int, default=64)
    parser.add_argument('--molecule_timeout', type=float, default=600,
                        help='Maximum seconds per molecule, including reconstruction and docking (default: 600).')
    args = parser.parse_args()
    if not np.isfinite(args.molecule_timeout) or args.molecule_timeout <= 0:
        parser.error('--molecule_timeout must be finite and positive')

    result_path = os.path.join(args.sample_path, 'eval_results')
    os.makedirs(result_path, exist_ok=True)
    logger = misc.get_logger('evaluate', log_dir=result_path)
    if not args.verbose:
        RDLogger.DisableLog('rdApp.*')

    # Load generated data
    results_fn_list = glob(os.path.join(args.sample_path, '*result_*.pt'))
    results_fn_list = sorted(results_fn_list, key=lambda x: int(os.path.basename(x)[:-3].split('_')[-1]))
    if args.eval_num_examples is not None:
        results_fn_list = results_fn_list[:args.eval_num_examples]
    num_examples = len(results_fn_list)
    logger.info(f'Load generated data done! {num_examples} examples in total.')

    num_samples = 0
    all_mol_stable, all_atom_stable, all_n_atom = 0, 0, 0
    n_recon_success, n_eval_success, n_complete = 0, 0, 0
    results = []
    failures = []
    all_pair_dist, all_bond_dist = [], []
    all_atom_types = Counter()
    success_pair_dist, success_atom_types = [], Counter()
    for example_idx, r_name in enumerate(tqdm(results_fn_list, desc='Eval')):
        r = torch.load(r_name, map_location='cpu')
        all_pred_ligand_pos = r['pred_ligand_pos_traj']  # [num_samples, num_steps, num_atoms, 3]
        all_pred_ligand_v = r['pred_ligand_v_traj']
        num_samples += len(all_pred_ligand_pos)

        for sample_idx, (pred_pos, pred_v) in enumerate(zip(all_pred_ligand_pos, all_pred_ligand_v)):
            pred_pos, pred_v = pred_pos[args.eval_step], pred_v[args.eval_step]

            # Convert tensors before spawning so the worker only receives CPU arrays.
            pred_pos, pred_v = np.asarray(pred_pos), np.asarray(pred_v)
            outcome = run_isolated_evaluation(
                pred_pos, pred_v, r['data'].ligand_filename, vars(args), args.molecule_timeout)
            if 'stable' in outcome:
                r_stable = outcome['stable']
                all_mol_stable += r_stable[0]
                all_atom_stable += r_stable[1]
                all_n_atom += r_stable[2]
                all_atom_types += outcome['atom_types']
                all_pair_dist += outcome['pair_dist']
            n_recon_success += int(outcome.get('reconstructed', False))
            n_complete += int(outcome.get('complete', False))
            if outcome['status'] == 'error':
                failure = {'result_file': r_name, 'sample_idx': sample_idx,
                           'stage': outcome['stage'], 'error': outcome['error']}
                failures.append(failure)
                logger.warning('Skipping %s sample %d during %s: %s',
                               r_name, sample_idx, failure['stage'], failure['error'])
                if args.verbose and 'traceback' in outcome:
                    logger.warning(outcome['traceback'])
                continue
            if outcome['status'] != 'ok':
                continue
            n_eval_success += 1
            all_bond_dist += outcome['bond_dist']
            success_pair_dist += outcome['pair_dist']
            success_atom_types += outcome['atom_types']
            results.append(outcome['result'])
    logger.info(f'Evaluate done! {num_samples} samples in total.')

    fraction_mol_stable = safe_ratio(all_mol_stable, num_samples)
    fraction_atm_stable = safe_ratio(all_atom_stable, all_n_atom)
    fraction_recon = safe_ratio(n_recon_success, num_samples)
    fraction_eval = safe_ratio(n_eval_success, num_samples)
    fraction_complete = safe_ratio(n_complete, num_samples)
    validity_dict = {
        'mol_stable': fraction_mol_stable,
        'atm_stable': fraction_atm_stable,
        'recon_success': fraction_recon,
        'eval_success': fraction_eval,
        'complete': fraction_complete
    }
    print_dict(validity_dict, logger)

    c_bond_length_profile = eval_bond_length.get_bond_length_profile(all_bond_dist)
    c_bond_length_dict = eval_bond_length.eval_bond_length_profile(c_bond_length_profile)
    logger.info('JS bond distances of complete mols: ')
    print_dict(c_bond_length_dict, logger)

    success_pair_length_profile = eval_bond_length.get_pair_length_profile(success_pair_dist) if success_pair_dist else {}
    success_js_metrics = eval_bond_length.eval_pair_length_profile(success_pair_length_profile)
    print_dict(success_js_metrics, logger)

    atom_type_js = eval_atom_type.eval_atom_type_distribution(success_atom_types) if success_atom_types else float('nan')
    logger.info('Atom type JS: %.4f' % atom_type_js)

    if args.save and success_pair_length_profile:
        eval_bond_length.plot_distance_hist(success_pair_length_profile,
                                            metrics=success_js_metrics,
                                            save_path=os.path.join(result_path, f'pair_dist_hist_{args.eval_step}.png'))

    logger.info('Number of reconstructed mols: %d, complete mols: %d, evaluated mols: %d' % (
        n_recon_success, n_complete, len(results)))

    chem_summary = chemical_summary(results)
    logger.info('Chemical metrics over %d successfully evaluated molecules:', len(results))
    for label, key in [('QED', 'qed'), ('SA', 'sa'), ('Lipinski (0-5)', 'lipinski'), ('LogP', 'logp')]:
        logger.info('%s: Mean: %.3f Median: %.3f', label,
                    chem_summary[f'{key}_mean'], chem_summary[f'{key}_median'])
    logger.info('Lipinski pass ratio (5/5 rules): %.4f', chem_summary['lipinski_pass_ratio'])
    logger.info('LogP ratio [-0.4, 5.6] (inclusive): %.4f', chem_summary['logp_ratio'])
    if args.docking_mode == 'qvina':
        vina = [r['vina'][0]['affinity'] for r in results]
        log_mean_median('Vina', vina, logger)
    elif args.docking_mode in ['vina_dock', 'vina_score']:
        vina_score_only = [r['vina']['score_only'][0]['affinity'] for r in results]
        vina_min = [r['vina']['minimize'][0]['affinity'] for r in results]
        log_mean_median('Vina Score', vina_score_only, logger)
        log_mean_median('Vina Min', vina_min, logger)
        if args.docking_mode == 'vina_dock':
            vina_dock = [r['vina']['dock'][0]['affinity'] for r in results]
            log_mean_median('Vina Dock', vina_dock, logger)

    # check ring distribution
    print_ring_ratio([r['chem_results']['ring_size'] for r in results], logger)
    logger.info('Failed samples: %d', len(failures))

    if args.save:
        torch.save({
            'stability': validity_dict,
            'bond_length': all_bond_dist,
            'chemical_summary': chem_summary,
            'failures': failures,
            'all_results': results
        }, os.path.join(result_path, f'metrics_{args.eval_step}.pt'))
