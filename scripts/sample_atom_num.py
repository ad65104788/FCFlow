import torch
import sys
import numpy as np

sys.path.append("/home/zhoujingyuan/targetdiff/")
from models.molopt_score_model_guide import AtomCountPredictor
from scripts.train_num_predictor import get_volume_dataset, VolumeDataset

def denormalize_label(atom_num_normalized, min_val=3, max_val=106):
    return atom_num_normalized * (max_val - min_val) + min_val

def predict_atom_num(data, device, ckpt_path, n_data, atom_num_std):

    model = AtomCountPredictor().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    atom_num_pred_normalized = model(data).item()
    atom_num_pred_normalized = atom_num_pred_normalized + np.random.normal(loc=0, scale=atom_num_std, size=n_data)  # scale为标准差
    atom_num_pred_normalized[atom_num_pred_normalized < 0] = 0  # 防止添加高斯噪声后出现负值
    atom_num_pred = denormalize_label(atom_num_pred_normalized)
    return np.round(atom_num_pred).astype(int).tolist()

if __name__ == '__main__':

    device = 'cuda:0'
    ckpt_path = '/data3/zhoujingyuan/targetdiff/logs_num_predictor/training_num_predictor_2025_03_19__19_40_46_pocket_atom&pocket_size&volume&area_batch256/checkpoints/num_model_56.pt'

    _, test_data = get_volume_dataset('/data2/zhoujingyuan/moflow/num_dataset.pkl')
    test_set = VolumeDataset(test_data).data
    pocket_info = test_set[0].to(device).unsqueeze(0)
    atom_num_pred = predict_atom_num(pocket_info, device, ckpt_path, 10)
    print(f'Predicted atom number: {atom_num_pred}')
