from math import isfinite
from time import perf_counter

import torch
import torch.nn.functional as F

from utils.evaluation.chemical_objective import chemical_deficit
from utils.transforms import MAP_ATOM_TYPE_AROMATIC_TO_INDEX


class AtomTypeGuidance:
    def __init__(self, model, options):
        self.times = list(options.get('times', (0.30, 0.14)))
        self.candidates = options.get('candidates', 4)
        self.max_edits = options.get('max_edits', 2)
        self.probability_ratio = options.get('probability_ratio', 0.05)
        self.prior_weight = options.get('prior_weight', 0.01)
        self.vina_target = options.get('vina_target', -11.0)
        self.affinity_scale = options.get('affinity_scale', 16.0)
        self.logp_min = options.get('logp_min')
        self.logp_max = options.get('logp_max')
        self.time_budget = options.get('time_budget', 18.0)
        self.history = []
        self.disabled = False
        if (not self.times or len(self.times) > 2
                or any(not isfinite(value) or not 0 < value < 1 for value in self.times)
                or any(first <= second for first, second in zip(self.times, self.times[1:]))):
            raise ValueError('atom_type_options.times requires one or two decreasing values in (0, 1)')
        if (not isinstance(self.candidates, int) or not 1 <= self.candidates <= 8
                or not isinstance(self.max_edits, int) or self.max_edits < 1):
            raise ValueError('Atom type guidance requires 1..8 candidates and positive max_edits')
        if (not 0 < self.probability_ratio <= 1 or not isfinite(self.prior_weight) or self.prior_weight < 0
                or not isfinite(self.vina_target) or not isfinite(self.affinity_scale) or self.affinity_scale <= 0
                or not isfinite(self.time_budget) or not 0 < self.time_budget <= 18):
            raise ValueError('Invalid atom type guidance probability, score scale or time budget')
        if (self.logp_min is None or self.logp_max is None
                or not isfinite(self.logp_min) or not isfinite(self.logp_max)
                or self.logp_min >= self.logp_max):
            raise ValueError('Atom type guidance requires the checkpoint training logP normalization bounds')
        if model.num_classes != len(MAP_ATOM_TYPE_AROMATIC_TO_INDEX):
            raise ValueError('Atom type guidance requires add_aromatic atom encoding')
        required = ('qed', 'sa', 'lipinski', 'logp', 'affinity')
        if any(name not in model.pred_net for name in required):
            raise ValueError('Atom type guidance requires all five trained property heads')
        self.carbon = MAP_ATOM_TYPE_AROMATIC_TO_INDEX[(6, False)]
        self.replacements = (MAP_ATOM_TYPE_AROMATIC_TO_INDEX[(7, False)],
                             MAP_ATOM_TYPE_AROMATIC_TO_INDEX[(8, False)])

    def due(self, left_time):
        return (not self.disabled and bool(self.times) and 0 < left_time <= self.times[0] + 1e-8)

    def scores(self, predictions):
        chemistry = {
            'qed': predictions['final_qed_pred'],
            'sa': predictions['final_sa_pred'],
            'lipinski': 5 * predictions['final_lipinski_pred'],
            'logp': self.logp_min + (self.logp_max - self.logp_min) * predictions['final_logp_pred'],
        }
        vina = -self.affinity_scale * predictions['final_exp_pred']
        deficit = chemical_deficit(chemistry, positive_part=F.relu)
        return deficit + F.relu(vina - self.vina_target) / 3, vina

    def select(self, model, predictions, inputs, ligand_types, batch_ligand, time_step, left_time):
        started = perf_counter()
        while self.times and left_time <= self.times[0] + 1e-8:
            self.times.pop(0)
        baseline_score, baseline_vina = self.scores(predictions)
        gradient = torch.autograd.grad(baseline_score.sum(), inputs['ligand_vt'], retain_graph=True)[0].detach()
        log_probabilities = F.log_softmax(predictions['pred_ligand_v'].detach(), dim=-1)
        current_log_probability = log_probabilities[:, self.carbon]
        alternatives = torch.as_tensor(self.replacements, device=ligand_types.device)
        log_ratio = log_probabilities[:, alternatives] - current_log_probability[:, None]
        proposal_score = (gradient[:, alternatives] - gradient[:, self.carbon, None]
                          - self.prior_weight * log_ratio)
        allowed = ((ligand_types == self.carbon)[:, None]
                   & (log_ratio >= log_ratio.new_tensor(self.probability_ratio).log()))
        proposal_score = proposal_score.masked_fill(~allowed, float('inf'))
        order_by_graph = []
        for graph in range(len(baseline_score)):
            pairs = ((batch_ligand == graph)[:, None] & proposal_score.isfinite()).nonzero()
            order = proposal_score[pairs[:, 0], pairs[:, 1]].argsort()
            order_by_graph.append(pairs[order].cpu().tolist())

        selected_types = ligand_types.detach().clone()
        baseline_score = baseline_score.detach()
        baseline_vina = baseline_vina.detach()
        selected_score = baseline_score.clone()
        selected_vina = baseline_vina.detach().clone()
        selected_rank = selected_score.clone()
        checked = 0
        with torch.no_grad():
            for candidate_index in range(self.candidates):
                if perf_counter() - started >= self.time_budget:
                    break
                candidate_types = ligand_types.detach().clone()
                depth = min(1 + candidate_index // 2, self.max_edits)
                offset = candidate_index % 2
                for pairs in order_by_graph:
                    edited = set()
                    for row, replacement in pairs[offset:]:
                        if row in edited:
                            continue
                        candidate_types[row] = self.replacements[replacement]
                        edited.add(row)
                        if len(edited) >= depth:
                            break
                changed = candidate_types != ligand_types
                if not changed.any():
                    continue
                candidate_inputs = {name: value.detach() for name, value in inputs.items()}
                candidate_inputs['ligand_vt'] = F.one_hot(candidate_types, model.num_classes).float()
                candidate_predictions = model(**candidate_inputs)
                candidate_score, candidate_vina = self.scores(candidate_predictions)
                prior_cost = log_probabilities.gather(1, ligand_types[:, None]).squeeze(1)
                prior_cost = prior_cost - log_probabilities.gather(1, candidate_types[:, None]).squeeze(1)
                prior_cost = torch.zeros_like(candidate_score).index_add_(0, batch_ligand, prior_cost)
                candidate_rank = candidate_score + self.prior_weight * prior_cost
                finite = candidate_score.isfinite() & candidate_vina.isfinite() & candidate_rank.isfinite()
                improves = ((candidate_score < baseline_score - 1e-6)
                            & (candidate_vina <= baseline_vina) & finite)
                better = ((candidate_rank < selected_rank - 1e-6)
                          | ((candidate_rank == selected_rank) & (candidate_vina < selected_vina)))
                accept = improves & better
                selected_types = torch.where(accept[batch_ligand], candidate_types, selected_types)
                selected_score = torch.where(accept, candidate_score, selected_score)
                selected_vina = torch.where(accept, candidate_vina, selected_vina)
                selected_rank = torch.where(accept, candidate_rank, selected_rank)
                checked += 1

        edits = [[] for _ in range(len(baseline_score))]
        for row in (selected_types != ligand_types).nonzero(as_tuple=True)[0].tolist():
            edits[batch_ligand[row].item()].append((row, ligand_types[row].item(), selected_types[row].item()))
        elapsed = perf_counter() - started
        self.disabled = elapsed >= self.time_budget
        self.history.append({
            'time_step': time_step, 'left_time': left_time, 'elapsed_seconds': elapsed,
            'candidates_checked': checked, 'budget_exhausted': self.disabled, 'edits': edits,
            'predicted_score_before': baseline_score.cpu().tolist(),
            'predicted_score_after': selected_score.cpu().tolist(),
            'predicted_vina_before': baseline_vina.cpu().tolist(),
            'predicted_vina_after': selected_vina.cpu().tolist(),
        })
        return selected_types
