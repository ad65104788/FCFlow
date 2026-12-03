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

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
        train_data.append(data)
    for fn, item in val_set.items():
        data = [item['ligand_atom_num'], item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']]
        val_data.append(data)
    
    return train_data, val_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/training_num_predictor.yml')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--logdir', type=str, default='./logs_num_predictor')
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    # Load configs
    config = misc.load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    misc.seed_all(config.train.seed)

    # Logging
    log_dir = misc.get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    vis_dir = os.path.join(log_dir, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    logger = misc.get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
    shutil.copytree('./models', os.path.join(log_dir, 'models'))

    train_data, val_data = get_volume_dataset(config.data.path)
    train_set = VolumeDataset(train_data)
    val_set = VolumeDataset(val_data)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
        
    model = AtomCountPredictor().to(args.device)
    criterion = nn.MSELoss()
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    def train(epoch):
        model.train()
        running_loss = 0.0
        count = 0
        
        for inputs, labels in train_loader:
            count += 1
            optimizer.zero_grad()
            
            outputs = model(inputs.to(args.device))
            outputs = outputs.squeeze()
            loss = criterion(outputs, labels.to(args.device))
            loss.backward()
            optimizer.step()
            orig_grad_norm = clip_grad_norm_(model.parameters(), 1.0)
            
            running_loss += loss 
        
        epoch_loss = running_loss / count
        
        logger.info(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_loss:.4f}')
        writer.add_scalar('train/loss', epoch_loss, epoch)
        writer.add_scalar('train/grad', orig_grad_norm, epoch)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], epoch)

    def validate(epoch):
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
                total_loss += torch.sum((outputs-labels) ** 2)
                total += labels.size(0)
        
        val_loss = total_loss / total

        scheduler.step(val_loss)
        
        logger.info(f'Epoch [{epoch+1}/{EPOCHS}], Val Loss: {val_loss:.4f}')
        writer.add_scalar('val/loss', val_loss, epoch)
        return val_loss
        print(f'Val Accuracy: {100 * correct / total:.2f}%')

    # 训练循环
    best_loss, best_iter = None, None

    for epoch in tqdm(range(1, EPOCHS+1)):

        train(epoch)
        val_loss = validate(epoch)

        ckpt_path = os.path.join(ckpt_dir, 'num_model_%d.pt' % epoch)
        if epoch % 5 == 0:
            torch.save({
                'config': config,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'iteration': epoch,
            }, ckpt_path)

        if best_loss is None or val_loss < best_loss:
            logger.info(f'[Validate] Best val loss achieved: {val_loss:.6f}')
            best_loss, best_iter = val_loss, epoch
            
            torch.save({
                'config': config,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'iteration': epoch,
            }, ckpt_path)
        else:
            logger.info(f'[Validate] Val loss is not improved. '
                        f'Best val loss: {best_loss:.6f} at iter {best_iter}')

    # 保存模型
    ckpt_path = os.path.join(ckpt_dir, 'num_model_%d.pt' % epoch)
    torch.save({
                'config': config,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'iteration': epoch,
               }, ckpt_path)

