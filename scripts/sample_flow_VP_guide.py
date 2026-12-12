import argparse
import os
import shutil
import time
import sys
import pickle

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose
from torch_scatter import scatter_sum, scatter_mean
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.misc as misc
import utils.transforms as trans
import utils.transforms_prop as utils_trans
from datasets import get_dataset
from scripts.sample_atom_num import predict_atom_num
from datasets.pl_data import FOLLOW_BATCH
from models.molopt_score_model_guide import ScorePosNet3D_guided_flow, AtomCountPredictor
from utils.evaluation import atom_num
from utils.misc_prop import get_model
from utils.data import PDBProtein
from utils import reconstruct
from utils.evaluation.chemical_validity import check_molecular_graph
from rdkit import Chem


GUIDANCE_MODES = {
    'repulsion': (False, False),
    'bridge': (True, False),
    'bridge_llm': (True, True),
    'fragment_llm': (True, True),
}


def _guidance_options(sample_config, mode):
    use_attraction, use_llm = GUIDANCE_MODES[mode]
    return {
        'use_repulsion': sample_config.get('use_repulsion', True),
        'repulsion_start': sample_config.get('repulsion_start', 0.3),
        'repulsion_options': sample_config.get('repulsion_options', {}),
        'use_attraction': use_attraction,
        'attraction_start': sample_config.get('attraction_start', 0.3),
        'attraction_options': sample_config.get('attraction_options', {}),
        'use_llm': use_llm,
        'fragment_options': sample_config.get('fragment_options', {}) if mode == 'fragment_llm' else None,
        'atom_type_options': sample_config.get('atom_type_options'),
    }


def _component_count(positions, atom_types):
    elements = trans.get_atomic_number_from_index(atom_types, mode='add_aromatic')
    aromatic = trans.is_aromatic_from_index(atom_types, mode='add_aromatic')
    try:
        mol = reconstruct.reconstruct_from_generated(positions, elements, aromatic)
    except reconstruct.MolReconsError:
        return None
    return len(Chem.GetMolFrags(mol))


def _sample_diagnostics(sample, graph, atom_bounds, pos_traj, type_traj, options, init_pos, init_types):
    # 记录同一口袋下可对照的初始状态和末期连通性。
    first, last = atom_bounds
    connectivity = [
        {'frame': len(pos_traj) - 1, 'components': _component_count(pos_traj[-1], type_traj[-1])}
    ]

    # 保存局部编号，便于与该配体的 LLM 回复直接比对。
    bridges = [
        {'time_step': event['time_step'], **{
            key: [(left - first, right - first) for left, right in event[key] if first <= left < right < last]
            for key in ('pairs', 'preferred_selected')
        }} for event in sample['bridge_history']
    ]
    return {
        'initial_pos': init_pos[first:last].cpu().numpy(),
        'initial_types': init_types[first:last].cpu().numpy(),
        'llm_analysis': sample['llm_analysis'].get(graph),
        'bridge_history': bridges,
        'connectivity': connectivity,
        'atom_type_history': [
            {**{key: value[graph] if key.startswith('predicted_') else value
                for key, value in event.items() if key != 'edits'},
             'edits': [(row - first, old, new) for row, old, new in event['edits'][graph]]}
            for event in sample.get('atom_type_history', [])
        ],
    }


def unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms):
    all_step_v = [[] for _ in range(n_data)]
    for v in ligand_v_traj:  # step_i
        v_array = v.cpu().numpy()
        for k in range(n_data):
            all_step_v[k].append(v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
    all_step_v = [np.stack(step_v) for step_v in all_step_v]  # num_samples * [num_steps, num_atoms_i]
    return all_step_v


def sample_diffusion_ligand(model, data, num_samples, batch_size=16, device='cuda:0',
                            num_steps=None, pos_only=False, center_pos_mode='protein',
                            sample_num_atoms='prior', noise=False, pocket_info=None, 
                            atom_predictor_ckpt=None, atom_num_std = None,
                            pos_grad_w=1.0, v_grad_w=0, objective=('lipinski', 'qed', 'logp', 'affinity', 'sa'),
                            targets=None, mc_sample_times=10, r_t=0.3, property_w=[2.5,1,1,1,1],
                            guidance_options=None, diagnostics=None, fixed_atom_count=None):
    guidance_options = guidance_options or {}
    all_pred_pos, all_pred_v = [], []
    all_pred_pos_traj, all_pred_v_traj = [], []
    all_pred_v0_traj, all_pred_vt_traj = [], []
    time_list = []
    init_rng = torch.Generator(device=device).manual_seed(torch.initial_seed())
    num_batch = int(np.ceil(num_samples / batch_size))
    current_i = 0
    for i in tqdm(range(num_batch)):
        n_data = batch_size if i < num_batch - 1 else num_samples - batch_size * (num_batch - 1)
        batch = Batch.from_data_list([data.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device)

        t1 = time.time()
        with torch.no_grad():
            batch_protein = batch.protein_element_batch

            # init ligand atom num
            if fixed_atom_count is not None:
                ligand_num_atoms = [fixed_atom_count] * n_data
                batch_ligand = torch.arange(n_data, device=device).repeat_interleave(fixed_atom_count)
            elif sample_num_atoms == 'prior':
                pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
                ligand_num_atoms = [atom_num.sample_atom_num(pocket_size).astype(int) for _ in range(n_data)]
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'range':
                ligand_num_atoms = list(range(current_i + 1, current_i + n_data + 1))
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'ref':
                batch_ligand = batch.ligand_element_batch
                ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).tolist()
            elif sample_num_atoms == 'predict':
               ligand_num_atoms = predict_atom_num(pocket_info, device, atom_predictor_ckpt, n_data, atom_num_std)
               batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            else:
                raise ValueError

            # init ligand pos
            center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            batch_center_pos = center_pos[batch_ligand]
            init_ligand_pos = batch_center_pos + torch.randn(
                batch_center_pos.shape, dtype=batch_center_pos.dtype, device=device, generator=init_rng,
            )

            # init ligand v
            if pos_only:
                init_ligand_v = batch.ligand_atom_feature_full
            else:
                init_ligand_v = torch.randint(0, model.num_classes, (len(batch_ligand),), device=device, generator=init_rng)

            # sample ligand molecules in batch
            r = model.sample_guided_flow_VP(
                
                # unchangable parameters: batch input and config.yaml(only atom num)
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch_protein,
                init_ligand_pos=init_ligand_pos,
                init_ligand_v=init_ligand_v,
                batch_ligand=batch_ligand,

                # flow matching parameters: config.yaml
                num_steps=num_steps,
                center_pos_mode=center_pos_mode,
                pos_only=pos_only,
                noise = noise,

                # multi-properties guidence parameters: config.yaml
                pos_grad_w = pos_grad_w, 
                v_grad_w = v_grad_w,
                objective=objective,
                targets=targets,
                mc_sample_times=mc_sample_times,
                r_t=r_t,
                property_w=property_w,

                # repulsion, attraction and LLM parameters: config.yml
                **guidance_options,
            )
            ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = r['pos'], r['v'], r['pos_traj'], r['v_traj']
            # ligand_v0_traj, ligand_vt_traj = r['v1_traj'], r['vt_traj']
            
            # unbatch pos
            ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
            ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
            all_pred_pos += [ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in
                             range(n_data)]  # num_samples * [num_atoms_i, 3]

            all_step_pos = [[] for _ in range(n_data)]
            for p in ligand_pos_traj:  # step_i
                p_array = p.cpu().numpy().astype(np.float64)
                for k in range(n_data):
                    all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
            all_step_pos = [np.stack(step_pos) for step_pos in
                            all_step_pos]  # num_samples * [num_steps, num_atoms_i, 3]
            all_pred_pos_traj += [p for p in all_step_pos]

            # unbatch v
            ligand_v_array = ligand_v.cpu().numpy()
            all_pred_v += [ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)]

            all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
            all_pred_v_traj += [v for v in all_step_v]
            if diagnostics is not None:
                diagnostics.extend(
                    _sample_diagnostics(r, graph, ligand_cum_atoms[graph:graph + 2],
                                        all_step_pos[graph], all_step_v[graph], guidance_options,
                                        init_ligand_pos, init_ligand_v)
                    for graph in range(n_data)
                )

        t2 = time.time()
        time_list.append(t2 - t1)
        current_i += n_data
    return all_pred_pos, all_pred_v, all_pred_pos_traj, all_pred_v_traj, all_pred_v0_traj, all_pred_vt_traj, time_list



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/sampling_guide.yml')
    parser.add_argument('-i', '--data_id', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--noise', action='store_true')
    parser.add_argument('--result_path', type=str, default='./results')
    parser.add_argument('--guidance-mode', choices=GUIDANCE_MODES)
    parser.add_argument('--num-atoms', type=int)
    args = parser.parse_args()
   
    if not os.path.exists(os.path.join(args.result_path, 'models')):
        shutil.copytree('./models', os.path.join(args.result_path, 'models'))
    
    logger = misc.get_logger('sampling', log_dir=args.result_path)

    # Load config
    config = misc.load_config(args.config)
    if args.num_atoms is not None and (args.num_atoms < 2 or config.sample.pos_only):
        parser.error('--num-atoms requires at least two atoms and joint position/type sampling')
    mode = args.guidance_mode or config.sample.get('guidance_mode')
    if mode is None:
        mode = 'bridge' if config.sample.get('use_attraction', True) else 'repulsion'
    guidance_options = _guidance_options(config.sample, mode)
    if guidance_options['atom_type_options']:
        if config.sample.pos_only:
            logger.info('Atom type guidance is inactive for position-only sampling')
        elif mode != 'repulsion':
            parser.error('atom_type_options requires repulsion mode because bridge/fragment modes reconstruct intermediate states')
        logger.info('Atom type guidance uses checkpoint-normalized property predictions')
    logger.info('Guidance mode: %s; options: %s', mode, guidance_options)
    logger.info(config)
    misc.seed_all(config.sample.seed)

    # Load checkpoint
    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    ckpt['config']['data']['path'] = '../CrossDocked2020/crossdocked_v1.1_rmsd1.0_pocket10'
    ckpt['config']['data']['split'] = '../CrossDocked2020/crossdocked_pocket10_pose_split.pt'
    logger.info(f"Training Config: {ckpt['config']}")
    logger.info(f"args: {args}")

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    if guidance_options['atom_type_options'] and not config.sample.pos_only:
        if ligand_atom_mode != 'add_aromatic' or ckpt['config'].data.name not in ('pl_ba', 'pl_ba_abs'):
            parser.error('atom_type_options requires add_aromatic encoding and pl_ba/pl_ba_abs affinity normalization')
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ])

    # Load dataset
    dataset, subsets = get_dataset(
        config=ckpt['config'].data,
        transform=transform
    )
    train_set, test_set = subsets['train'], subsets['test']
    logger.info(f'Successfully load the dataset (size: {len(test_set)})!')

    # Load model
    model = ScorePosNet3D_guided_flow(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        device=args.device
    ).to(args.device)
    expert_ckpt_path = config.model.checkpoint
    expert_ckpt = torch.load(expert_ckpt_path, map_location=args.device)

    for key, value in expert_ckpt['model'].items():
        if key.startswith('expert_pred'):
            ckpt['model'][key] = value
    model.load_state_dict(ckpt['model'])
    model.eval()
    logger.info(f'Successfully load the model! {config.model.checkpoint}')

    data = test_set[args.data_id]

    pocket_info = None
    if config.sample.sample_num_atoms == 'predict' and args.num_atoms is None:
        dataset_path = '../CrossDocked2020/atom_num_dataset.pkl'
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        test_set_info = dataset['test']
        key = data['ligand_filename'][0:-4]
        if key not in test_set_info:
            print(f"Key '{key}' not found in test_set_info.")
            exit()
        item = test_set_info[key]
        pocket_info = torch.tensor([item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']]).float()
        pocket_info = pocket_info.to(args.device).unsqueeze(0)

    diagnostics = []
    pred_pos, pred_v, pred_pos_traj, pred_v_traj, pred_v0_traj, pred_vt_traj, time_list = sample_diffusion_ligand(
        model, data, config.sample.num_samples,
        batch_size=args.batch_size, device=args.device,
        num_steps=config.sample.num_steps,
        pos_only=config.sample.pos_only,
        center_pos_mode=config.sample.center_pos_mode,
        sample_num_atoms=config.sample.sample_num_atoms,
        noise = args.noise,
        pocket_info = pocket_info if config.sample.sample_num_atoms == 'predict' else None, 
        atom_predictor_ckpt = config.model.atom_predictor_ckpt if config.sample.sample_num_atoms == 'predict' else None,
        atom_num_std = config.sample.num_atoms_std if config.sample.sample_num_atoms == 'predict' else None, 
        pos_grad_w = config.sample.pos_grad_w,
        v_grad_w = config.sample.v_grad_w,
        objective=config.sample.objective,
        targets=config.sample.targets,
        mc_sample_times=config.sample.mc_sample_times,
        r_t=config.sample.r_t,
        property_w=config.sample.property_w,
        guidance_options=guidance_options,
        diagnostics=diagnostics,
        fixed_atom_count=args.num_atoms,
    )
    result = {
        'data': data,
        'pred_ligand_pos': pred_pos,
        'pred_ligand_v': pred_v,
        'pred_ligand_pos_traj': pred_pos_traj,
        'pred_ligand_v_traj': pred_v_traj,
        'time': time_list,
        'guidance_mode': mode,
        'guidance_options': guidance_options,
        'seed': config.sample.seed,
        'fixed_atom_count': args.num_atoms,
        'sampling_diagnostics': diagnostics,
    }
    logger.info('Sample done!')

    result_path = args.result_path
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    torch.save(result, os.path.join(result_path, f'result_{args.data_id}.pt'))

    # reconstruction
    gen_mols = []
    n_recon_success, n_chemical_valid, n_complete = 0, 0, 0
    for sample_idx, (pred_pos, pred_v) in enumerate(zip(pred_pos, pred_v)):
        pred_atom_type = trans.get_atomic_number_from_index(pred_v, mode='add_aromatic')
        try:
            pred_aromatic = trans.is_aromatic_from_index(pred_v, mode='add_aromatic')
            mol = reconstruct.reconstruct_from_generated(pred_pos, pred_atom_type, pred_aromatic)
        except reconstruct.MolReconsError:
            gen_mols.append(None)
            continue
        n_recon_success += 1

        graph_report = check_molecular_graph(mol)
        n_chemical_valid += int(graph_report['graph_valid'])
        if not (graph_report['graph_valid'] and graph_report['connected']):
            gen_mols.append(None)
            continue
        Chem.SanitizeMol(mol)
        n_complete += 1
        gen_mols.append(mol)
    result['mols'] = gen_mols
    logger.info('Reconstruction done!')
    logger.info(f'n recon: {n_recon_success} n complete: {n_complete}')
    logger.info('Chemically valid graphs: %d/%d; valid and complete: %.1f%% (target around 80%%)',
                n_chemical_valid, len(gen_mols), 100 * n_complete / max(1, len(gen_mols)))
    atom_type_events = [event for item in diagnostics for event in item['atom_type_history']]
    if atom_type_events:
        logger.info('Atom type guidance: %d sample-events, %d accepted replacements, maximum event time %.2fs',
                    len(atom_type_events), sum(len(event['edits']) for event in atom_type_events),
                    max(event['elapsed_seconds'] for event in atom_type_events))
    if guidance_options['use_llm']:
        analyses = [item['llm_analysis'] for item in diagnostics if item['llm_analysis'] is not None]
        preferred_selected = sum(len(event['preferred_selected']) for item in diagnostics for event in item['bridge_history'])
        logger.info('LLM responses: %d/%d valid; %d preferred bridge selections across steps',
                    sum(analysis['status'] == 'ok' for analysis in analyses), len(diagnostics), preferred_selected)
        if mode == 'fragment_llm':
            proposals = [entry for analysis in analyses for entry in analysis.get('fragments', [])]
            guided = [entry for entry in proposals if entry.get('guided_steps', 0)]
            logger.info('LLM fragments: %d proposed, %d guided, %d realized',
                        len(proposals), len(guided), sum(entry.get('realized', False) for entry in guided))

    mols_save_path = os.path.join(args.result_path, f'sdf_{args.data_id}')
    os.makedirs(mols_save_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(mols_save_path, 'sample.yml'))

    # mols_save_path = os.path.join(result_path, f'sdf')
    if os.path.exists(mols_save_path):
        shutil.rmtree(mols_save_path)
    os.makedirs(mols_save_path, exist_ok=True)
    for idx, mol in enumerate(gen_mols):
        if mol is not None:
            sdf_writer = Chem.SDWriter(os.path.join(mols_save_path, f'{idx:03d}.sdf'))
            sdf_writer.write(mol)
            sdf_writer.close()
    logger.info(f'Results are saved in {result_path}')

