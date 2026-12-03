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
from sample_atom_num import predict_atom_num
from datasets.pl_data import FOLLOW_BATCH
from models.molopt_score_model_guide import ScorePosNet3D_guided_flow, AtomCountPredictor
from utils.evaluation import atom_num
from utils.misc_prop import get_model
from utils.data import PDBProtein
from utils import reconstruct
from rdkit import Chem



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/sampling_guide.yml')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    # Load config
    config = misc.load_config(args.config)
    misc.seed_all(config.sample.seed)

    ckpt = torch.load(config.model.checkpoint, map_location=args.device)

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ])

    # Load dataset
    dataset, subsets = get_dataset(
        config=ckpt['config'].data,
        transform=transform)

    train_set, test_set = subsets['train'], subsets['test']

    pocket_info_list = []
    for i in tqdm(range(0, 100)):
        data = test_set[i]

        if config.sample.sample_num_atoms == 'predict':
            dataset_path = './data/atom_num_dataset.pkl'
            with open(dataset_path, 'rb') as f:
                dataset = pickle.load(f)
            test_set_info = dataset['test']
            key = data['ligand_filename'][0:-4]
            if key not in test_set_info:
                print(f"Key '{key}' not found in test_set_info.")
                exit()
            item = test_set_info[key]
            pocket_info = torch.tensor([item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']]).float()
            pocket_info_list.append(pocket_info)
    
    print(pocket_info_list)