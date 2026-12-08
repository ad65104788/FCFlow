"""Chemical bridge selection for late-stage coordinate guidance.

Bond perception is shared with final reconstruction. These are conservative
single-bond proposals, not a prediction of reactions or a force-field energy.
"""

import torch
import numpy as np
from utils import reconstruct, transforms

@torch.no_grad()
def compute_fragment_attraction_force(
        atom_mode, ligand_pos, ligand_v, batch_ligand, active_pairs=(),
        strength=5.0, max_force=2.5, max_distance=4.0,
        covalent_factor=1.3, target_factor=1.1, *, preferred_pairs=(), candidate_scores=None):
    """Select chemically feasible single bridges and translate rigid fragments.

    Bond orders, valence budgets and rings come from final reconstruction.
    Endpoint approach directions and prospective clashes guide selection;
    pair history is local to one sampling call and revalidated each step.
    This heuristic does not guarantee connectivity or prevent pocket clashes.
    """

    elements = np.asarray(transforms.get_atomic_number_from_index(ligand_v, atom_mode))
    velocity, next_pairs = fragment_attraction_velocity(
        ligand_pos.detach().cpu().numpy(), elements,
        batch_ligand.detach().cpu().numpy(), active_pairs=active_pairs,
        strength=strength, max_force=max_force, max_distance=max_distance,
        covalent_factor=covalent_factor, target_factor=target_factor,
        preferred_pairs=preferred_pairs, candidate_scores=candidate_scores)
    return torch.as_tensor(velocity, dtype=ligand_pos.dtype,
                            device=ligand_pos.device), next_pairs





def _topology(xyz, numbers):
    """Return heavy-atom topology in input order, with explicit H accounted for."""
    heavy = np.flatnonzero(numbers != 1)
    if not len(heavy):
        return None
    try:
        mol = reconstruct.reconstruct_from_generated(xyz[heavy].tolist(), numbers[heavy].tolist())
        if [a.GetAtomicNum() for a in mol.GetAtoms()] != numbers[heavy].tolist():
            return None
        reconstruct.Chem.GetSymmSSSR(mol)
    except (reconstruct.MolReconsError, RuntimeError, ValueError):
        # A failed reconstruction does not justify inventing chemical capacity.
        return None

    n = len(numbers)
    orders = np.zeros((n, n))
    ring_bonds = np.zeros((n, n), dtype=bool)
    aromatic = np.zeros(n, dtype=bool)
    ring = np.zeros(n, dtype=bool)
    limits = np.ones(n)
    pt = reconstruct.Chem.GetPeriodicTable()
    for atom in mol.GetAtoms():
        i = heavy[atom.GetIdx()]
        z = atom.GetAtomicNum()
        limits[i] = min(reconstruct.ob.GetMaxBonds(z), pt.GetDefaultValence(z))
        if z == 16 and sum(nb.GetAtomicNum() == 8 for nb in atom.GetNeighbors()) >= 2:
            limits[i] = 6
        aromatic[i] = atom.GetIsAromatic()
        ring[i] = (atom.IsInRing()
                   and atom.GetHybridization() == reconstruct.Chem.HybridizationType.SP2)
    for bond in mol.GetBonds():
        i, j = heavy[bond.GetBeginAtomIdx()], heavy[bond.GetEndAtomIdx()]
        orders[i, j] = orders[j, i] = bond.GetBondTypeAsDouble()
        ring_bonds[i, j] = ring_bonds[j, i] = bond.IsInRing()

    # Reconstruct removes H. Map explicit generated H back without counting the
    # implicit H that a new heavy-atom bond may replace.
    radii = np.array([reconstruct.ob.GetCovalentRad(int(z)) for z in numbers])
    for h in np.flatnonzero(numbers == 1):
        distances = np.linalg.norm(xyz[heavy] - xyz[h], axis=1)
        j = heavy[np.argmin(distances)]
        if distances.min() < 1.3 * (radii[h] + radii[j]):
            orders[h, j] = orders[j, h] = 1.
    budget = limits - orders.sum(axis=1)
    # Aromatic C with two ring neighbours can accept one substituent. Aromatic
    # heteroatoms have no neutral substitution slot by default (e.g. pyridine N).
    budget[aromatic & (numbers != 6)] = np.minimum(budget[aromatic & (numbers != 6)], 0.)
    budget[aromatic & (numbers == 6)] = np.minimum(
        budget[aromatic & (numbers == 6)],
        np.maximum(3 - (orders > 0).sum(axis=1)[aromatic & (numbers == 6)], 0))
    return orders, budget, limits, ring, aromatic, ring_bonds


def _bridge_geometry(i, j, xyz, adjacency, components, radii, ring, aromatic,
                     target_factor):
    """Find a vacant approach direction, including lateral escape from clashes."""
    delta = xyz[j] - xyz[i]
    distance = np.linalg.norm(delta)
    if distance < 1e-8:
        return None
    ideal = radii[i] + radii[j]
    neighbours, outward = [], []
    for atom in (i, j):
        vectors = xyz[np.flatnonzero(adjacency[atom])] - xyz[atom]
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
        neighbours.append(vectors)
        vacant = -vectors.sum(axis=0)
        outward.append(vacant / max(np.linalg.norm(vacant), 1e-8))
    # Merely shortening the closest pair can push a free halogen further into
    # another substituent. Also consider each endpoint's unoccupied direction.
    directions = (delta / distance, outward[0], -outward[1], outward[0] - outward[1])
    group_i = np.flatnonzero(components == components[i])
    group_j = np.flatnonzero(components == components[j])
    cross_ideal = radii[group_i, None] + radii[group_j][None, :]
    bond_mask = (group_i[:, None] == i) & (group_j[None, :] == j)
    best = None
    for direction in directions:
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            continue
        direction = direction / norm
        angle_cost = 0.
        allowed = True
        for atom, vectors, approach in ((i, neighbours[0], direction),
                                        (j, neighbours[1], -direction)):
            cosines = vectors @ approach
            if np.any(cosines > 0.5):  # avoid bond angles below 60 degrees
                allowed = False
                break
            angle_cost += np.maximum(cosines + 1. / 3., 0.).sum()
            if (ring[atom] or aromatic[atom]) and len(vectors) == 2:
                normal = np.cross(vectors[0], vectors[1])
                normal /= max(np.linalg.norm(normal), 1e-8)
                angle_cost += abs(normal @ approach)  # prefer ring-plane substitution
        if not allowed:
            continue
        target = target_factor * ideal * direction
        correction = delta - target
        # Relative displacement is independent of the centroid-preserving split.
        future_delta = xyz[group_j][None, :, :] - xyz[group_i][:, None, :] - correction
        ratios = np.linalg.norm(future_delta, axis=-1) / cross_ideal
        nonbond = ratios[~bond_mask]
        if np.any(nonbond < 0.65):
            continue
        clash_cost = np.maximum(0.9 - nonbond, 0.).sum()
        score = np.linalg.norm(correction) / ideal + angle_cost + 2. * clash_cost
        if best is None or score < best[0]:
            best = (score, correction)
    if best is not None:
        score, correction = best
        correction = correction.copy()
        # A safe destination can still have an obstructed straight approach.
        # Steer tangentially around close nonbonded atoms and gently separate
        # overlaps; apply this to relative component motion, preserving rigidity.
        current_delta = xyz[group_j][None, :, :] - xyz[group_i][:, None, :]
        current_distance = np.linalg.norm(current_delta, axis=-1)
        close = (~bond_mask) & (current_distance < 0.9 * cross_ideal)
        for a, b in zip(*np.nonzero(close)):
            separation = current_delta[a, b]
            squared = separation @ separation
            if squared < 1e-12:
                # Coincident components have no geometrically defined escape.
                continue
            approach = correction @ separation
            margin = 0.5 * (0.9 * cross_ideal[a, b] - current_distance[a, b])
            correction -= max(approach + margin * current_distance[a, b], 0.) / squared * separation
        best = (score, correction)
    return best


def fragment_attraction_velocity(positions, elements, batches, active_pairs=(),
                                 strength=5., max_force=2.5, max_distance=4.,
                                 covalent_factor=1.3, target_factor=1.1, *, preferred_pairs=(),
                                 candidate_scores=None):
    """Return bounded rigid-component velocities and selected global atom pairs.

    Existing rings stay rigid; only edges between components are proposed, and
    a spanning forest prevents simultaneous proposals from closing new rings.
    Active bridges are revalidated against current types, bond orders and
    geometry. CPU reconstruction failures leave the affected ligand unchanged.
    ``covalent_factor`` bounds the target only; connectivity always follows the
    actual reconstruction pipeline, whose distance factor is currently 1.3.
    """
    if not 0 < target_factor < covalent_factor:
        raise ValueError('Require 0 < target_factor < covalent_factor')
    if strength < 0 or max_force < 0 or max_distance <= 0:
        raise ValueError('Force strengths must be nonnegative and max_distance positive')
    force = np.zeros_like(positions)
    next_pairs = []
    preferred = set(preferred_pairs)
    for graph in np.unique(batches):
        indices = np.flatnonzero(batches == graph)
        if len(indices) < 2:
            continue
        xyz, numbers = positions[indices], elements[indices]
        topology = _topology(xyz, numbers)
        if topology is None:
            continue
        orders, budget, limits, ring, aromatic, ring_bonds = topology
        adjacency = orders > 0
        radii = np.array([reconstruct.ob.GetCovalentRad(int(z)) for z in numbers])
        local = {int(atom): idx for idx, atom in enumerate(indices)}
        pending = []
        for a, b in active_pairs:
            if a not in local or b not in local or a == b:
                continue
            i, j = sorted((local[a], local[b]))
            d = np.linalg.norm(xyz[j] - xyz[i])
            if (d <= max_distance and d > target_factor * (radii[i] + radii[j])
                    and not (limits[i] == limits[j] == 1)
                    and not ring_bonds[i, j]
                    and (not adjacency[i, j] or orders[i, j] == 1)):
                pending.append((i, j))

        # Temporarily remove unfinished single bridges so their components can
        # continue approaching beyond the first detected bond. Never split a ring.
        component_adjacency = adjacency.copy()
        for i, j in pending:
            component_adjacency[i, j] = component_adjacency[j, i] = False
        n = len(indices)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in zip(*np.nonzero(np.triu(component_adjacency, 1))):
            parent[root(i)] = root(j)
        components = np.array([root(i) for i in range(n)])
        if len(np.unique(components)) == 1:
            continue
        sizes = np.bincount(components, minlength=n)
        # A detected active bond has already consumed one unit of valence.
        # Restore it only for that pair's validation, not for other candidates.
        proposals = []
        pending_set = set(pending)
        for i in range(n):
            for j in range(i + 1, n):
                if components[i] == components[j] or limits[i] == limits[j] == 1:
                    continue
                if adjacency[i, j] and (i, j) not in pending_set:
                    continue
                credit = float(orders[i, j]) if (i, j) in pending_set else 0.
                if budget[i] + credit < 1 or budget[j] + credit < 1:
                    continue
                if np.linalg.norm(xyz[j] - xyz[i]) > max_distance:
                    continue
                geometry = _bridge_geometry(i, j, xyz, component_adjacency,
                                            components, radii, ring, aromatic, target_factor)
                if geometry is not None:
                    score, correction = geometry
                    # 大模型只微调排序，已在执行的桥接仍优先。
                    pair = (int(indices[i]), int(indices[j]))
                    if candidate_scores is not None:
                        candidate_scores[pair] = float(score)
                    ranked_score = score - 0.15 if pair in preferred else score
                    proposals.append(((i, j) not in pending_set, ranked_score, i, j, credit, correction))
        proposals.sort(key=lambda item: item[:4])
        component_velocity = np.zeros_like(xyz)
        for _, _, i, j, credit, correction in proposals:
            a, b = root(i), root(j)
            cost = 1. - credit
            if a == b or budget[i] < cost or budget[j] < cost:
                continue
            parent[a] = b
            budget[i] -= cost
            budget[j] -= cost
            next_pairs.append((int(indices[i]), int(indices[j])))
            ci, cj = components[i], components[j]
            total = sizes[ci] + sizes[cj]
            component_velocity[ci] += strength * correction * sizes[cj] / total
            component_velocity[cj] -= strength * correction * sizes[ci] / total
        ligand_force = component_velocity[components]
        largest = np.linalg.norm(ligand_force, axis=-1).max()
        if largest > max_force:
            ligand_force *= max_force / largest
        force[indices] = ligand_force
    return force, next_pairs


def _component_labels(adjacency):
    labels = np.full(len(adjacency), -1, dtype=int)
    for start in range(len(adjacency)):
        if labels[start] >= 0:
            continue
        labels[start] = start
        pending = [start]
        while pending:
            atom = pending.pop()
            for neighbour in np.flatnonzero(adjacency[atom]):
                if labels[neighbour] < 0:
                    labels[neighbour] = start
                    pending.append(neighbour)
    return labels


def refine_fragment_connectivity(positions, elements, batches, max_steps=32,
                                 step_size=0.02, max_displacement=1.0):
    """Settle remaining fragments after the final model/type update.

    Already connected ligands are unchanged. Disconnected ligands use the same
    chemical bridge selector with fixed types and a finite displacement budget
    per atom. Trial moves must preserve every original bond and cannot introduce
    severe atom overlaps or increase excess valence. Failed trials are backed
    off; unsuccessful refinements roll back completely. No atoms are discarded.
    Return coordinates and per-ligand diagnostics, including unsuccessful cases.
    """
    if max_steps < 0 or step_size <= 0 or max_displacement < 0:
        raise ValueError('Require nonnegative budgets and a positive step_size')
    refined = positions.copy()
    reports = []
    for graph in np.unique(batches):
        indices = np.flatnonzero(batches == graph)
        original, numbers = positions[indices], elements[indices]
        topology = _topology(original, numbers)
        report = {'graph': int(graph), 'steps': 0, 'max_displacement': 0.,
                  'initial_fragments': None, 'final_fragments': None,
                  'status': 'reconstruction_failed'}
        reports.append(report)
        if topology is None:
            continue
        orders, _, limits, _, _, _ = topology
        labels = _component_labels(orders > 0)
        count = len(np.unique(labels))
        report.update(initial_fragments=count, final_fragments=count, status='already_connected')
        if count <= 1:
            continue
        base_bonds = orders > 0
        base_valence = orders.sum(axis=1)
        radii = np.array([reconstruct.ob.GetCovalentRad(int(z)) for z in numbers])
        ideal = radii[:, None] + radii[None, :]
        base_distance = np.linalg.norm(original[:, None] - original[None, :], axis=-1)
        # Existing short contacts can improve, but must not get any shorter.
        minimum_distance = np.minimum(base_distance, 0.65 * ideal)
        nonbond = np.triu(~base_bonds, 1)
        xyz, active = original.copy(), []
        accepted = None
        report['status'] = 'step_limit'
        for step in range(max_steps):
            velocity, next_active = fragment_attraction_velocity(
                xyz, numbers, np.zeros(len(numbers), dtype=int), active_pairs=active,
                strength=7.5, max_force=5.)
            if not np.any(velocity):
                report['status'] = 'no_feasible_bridge'
                break
            moved = False
            for backoff in range(7):
                trial = xyz + step_size * (0.5 ** backoff) * velocity
                displacement = np.linalg.norm(trial - original, axis=1).max()
                if displacement > max_displacement:
                    continue
                distance = np.linalg.norm(trial[:, None] - trial[None, :], axis=-1)
                if np.any(distance[nonbond] + 1e-7 < minimum_distance[nonbond]):
                    continue
                trial_topology = _topology(trial, numbers)
                if trial_topology is None:
                    continue
                trial_orders = trial_topology[0]
                if np.any(trial_orders[base_bonds] == 0):
                    continue
                if np.any(trial_orders.sum(axis=1) > np.maximum(base_valence, limits) + 1e-6):
                    continue
                moved = True
                xyz, active = trial, next_active
                report['steps'] = step + 1
                count = len(np.unique(_component_labels(trial_orders > 0)))
                if count == 1:
                    accepted = xyz.copy()
                    # Prefer a margin inside reconstruction's 1.3 threshold.
                    stable_bonds = (trial_orders > 0) & (
                        (labels[:, None] == labels[None, :]) | (distance < 1.2 * ideal))
                    if len(np.unique(_component_labels(stable_bonds))) == 1:
                        report['status'] = 'connected'
                break
            if report['status'] == 'connected':
                break
            if not moved:
                report['status'] = 'move_rejected'
                break
        if accepted is not None:
            refined[indices] = accepted
            report.update(status='connected', final_fragments=1,
                          max_displacement=float(np.linalg.norm(accepted - original, axis=1).max()))
    return refined, reports
