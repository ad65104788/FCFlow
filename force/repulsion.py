import torch

@torch.no_grad()
def compute_repulsion_force(ligand_pos, batch_ligand, cutoff=0.8,
                            decay=0.1, strength=0.075, max_force=2.5):
    """Return bounded short-range repulsion, without mixing different ligands.

    Distances are in Angstrom. The sampler integrates this position velocity
    with its time step and late-stage ramp, just as before the extraction.
    """
    force = torch.zeros_like(ligand_pos)
    eps = torch.finfo(ligand_pos.dtype).eps
    # bond_lengths = self.covalent_bond_lengths.to(ligand_pos)
    for graph_idx in batch_ligand.unique():
        atom_indices = (batch_ligand == graph_idx).nonzero(as_tuple=True)[0]
        if atom_indices.numel() < 2:
            continue
        pair_i, pair_j = torch.triu_indices(
            atom_indices.numel(), atom_indices.numel(), offset=1,
            device=ligand_pos.device)
        atom_i, atom_j = atom_indices[pair_i], atom_indices[pair_j]
        pair_delta = ligand_pos[atom_i] - ligand_pos[atom_j]
        pair_distance = pair_delta.norm(dim=-1)
        close = pair_distance < cutoff
        atom_i, atom_j = atom_i[close], atom_j[close]
        pair_delta, pair_distance = pair_delta[close], pair_distance[close]

        # Coincident atoms need a random direction, shared by the pair.
        coincident = pair_distance < eps
        pair_delta[coincident] = torch.randn_like(pair_delta[coincident])
        direction = pair_delta / pair_delta.norm(dim=-1, keepdim=True).clamp_min(eps)
        exponent = ((cutoff - pair_distance) / decay).clamp(max=20.0)
        magnitude = (strength * torch.expm1(exponent)).clamp(max=max_force)
        pair_force = magnitude.unsqueeze(-1) * direction
        force.index_add_(0, atom_i, pair_force)
        force.index_add_(0, atom_j, -pair_force)

    force_norm = force.norm(dim=-1, keepdim=True).clamp_min(eps)
    return force * (max_force / force_norm).clamp(max=1.0)