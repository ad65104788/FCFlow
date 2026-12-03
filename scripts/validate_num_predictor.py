import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import sys
import matplotlib.pyplot as plt
import argparse
import os
import shutil
import sys
import matplotlib.pyplot as plt

sys.path.append("/home/zhoujingyuan/targetdiff/")

import numpy as np
import torch
import torch.utils.tensorboard
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

import pandas as pd
import pickle

import utils.misc as misc
import utils.train as utils_train
# from datasets import get_dataset
from models.molopt_score_model_guide import AtomCountPredictor

BATCH_SIZE = 256  # 64
EPOCHS = 200  # 50
MAX_ATOM_NUM = 107


class VolumeDataset(Dataset):
    def __init__(self, data):
        self.data = torch.tensor(data)[:, 1:].float()
        self.labels = torch.tensor(data)[:, 0].float()  # min = 3, max = 106
        self.normalize_label()
        # self.labels = torch.tensor(data)[:, 0].long()

    def normalize_label(self, min_val=3, max_val=106):
        self.labels = (self.labels - min_val) / (max_val - min_val)
    
    def denormalize_label(self, normalized_label, min_val=3, max_val=106):
        return normalized_label * (max_val - min_val) + min_val
 
    def __len__(self):
        return len(self.data)
 
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def get_volume_dataset(dataset_path):
    with open(dataset_path, 'rb') as f:
        dataset = pickle.load(f)
    train_set = dataset['train']
    val_set = dataset['test']
    train_data, val_data = [], []
    for fn, item in train_set.items():
        data = [item['ligand_atom_num'], item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']]
        # data = [item['ligand_atom_num'], item['pocket_atom_num'], item['pocket_size']]
        train_data.append(data)
    for fn, item in val_set.items():
        data = [item['ligand_atom_num'], item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']]
        # data = [item['ligand_atom_num'], item['pocket_atom_num'], item['pocket_size']]
        val_data.append(data)
    
    return train_data, val_data



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='/home/zhoujingyuan/targetdiff/configs/training_num_predictor.yml')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    # Load configs
    config = misc.load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    misc.seed_all(config.train.seed)
    ckpt_path = '/data3/zhoujingyuan/targetdiff/logs_num_predictor/training_num_predictor_2025_03_26__11_07_36_pocket_atom&pocket_size&volume&area_batch256_ShiftedSoftplus/checkpoints/num_model_53.pt'

    train_data, val_data = get_volume_dataset('/data2/zhoujingyuan/moflow/num_dataset.pkl')
    train_set = VolumeDataset(train_data)
    val_set = VolumeDataset(val_data)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
        
    model = AtomCountPredictor().to(args.device)
    ckpt = torch.load(ckpt_path, map_location=args.device)
    model.load_state_dict(ckpt['model'])

    criterion = nn.MSELoss()
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    def validate():
        model.eval()
        correct = 0
        total = 0
        total_loss = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = torch.tensor(inputs, device=args.device)
                labels = torch.tensor(labels, device=args.device)

                outputs = model(inputs)
                outputs = outputs.squeeze()
                # noise = torch.normal(mean=0, std=0.01, size=outputs.shape, device=outputs.device)
                # outputs = outputs + noise
                total_loss += torch.sum((outputs-labels) ** 2)
                total += labels.size(0)
        
        val_loss = total_loss / total

        scheduler.step(val_loss)
        
        return val_loss
    
    val_loss = validate()
    print(f'Validation loss: {val_loss.item()}')





