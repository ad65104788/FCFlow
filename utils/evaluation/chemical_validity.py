"""Check one RDKit molecule's graph and supplied 3D conformer.

Each check returns a list of issues with zero-based atom indices where applicable.
Distances are in angstroms and angles are in degrees. The geometry tolerances
are screening defaults and can be adjusted for the dataset being evaluated.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom


DEFAULT_BOND_LENGTH_RELATIVE_TOLERANCE = 0.10


def check_connectivity(mol):
    """Report an empty molecule or multiple connected components."""
    fragments = Chem.GetMolFrags(mol)
    if len(fragments) != 1:
        return [{'fragment_count': len(fragments), 'fragments': fragments}]
    return []


def check_atom_types(mol):
    """Report dummy or query atoms in a molecule expected to have concrete elements."""
    return [{'atom_indices': (atom.GetIdx(),), 'symbol': atom.GetSymbol()}
            for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0 or atom.HasQuery()]


def _chemistry_problems(mol, operations):
    issues = []
    for problem in Chem.DetectChemistryProblems(Chem.Mol(mol), operations):
        if hasattr(problem, 'GetAtomIdx'):
            atom_indices = (problem.GetAtomIdx(),)
        else:
            atom_indices = tuple(problem.GetAtomIndices())
        issues.append({'atom_indices': atom_indices, 'message': problem.Message()})
    return issues


def check_valence(mol):
    """Report RDKit valence violations using bond orders and formal charges."""
    flags = Chem.SanitizeFlags
    return _chemistry_problems(mol, flags.SANITIZE_CLEANUP | flags.SANITIZE_PROPERTIES)


def check_aromaticity(mol):
    """Report inconsistent aromatic flags and rings that cannot be kekulized."""
    flags = Chem.SanitizeFlags
    operations = flags.SANITIZE_CLEANUP | flags.SANITIZE_SYMMRINGS | flags.SANITIZE_KEKULIZE
    return _chemistry_problems(mol, operations)


def check_coordinates(mol, conf_id=-1):
    """Report a missing conformer, a 2D conformer, or non-finite coordinates."""
    try:
        conformer = mol.GetConformer(conf_id)
    except ValueError:
        return [{'message': 'Conformer not found', 'conf_id': conf_id}]

    issues = []
    if not conformer.Is3D():
        issues.append({'message': 'Conformer is marked as 2D', 'conf_id': conformer.GetId()})
    invalid = np.flatnonzero(~np.isfinite(conformer.GetPositions()).all(axis=1))
    if invalid.size:
        issues.append({'message': 'Non-finite coordinates', 'atom_indices': invalid.tolist()})
    return issues


def _positions(mol, conf_id):
    issues = check_coordinates(mol, conf_id)
    if issues:
        raise ValueError(issues[0]['message'])
    return mol.GetConformer(conf_id).GetPositions()


def check_atom_overlap(mol, conf_id=-1, *, min_distance=0.001):
    """Report coincident or nearly coincident pairs, including bonded atoms."""
    positions = _positions(mol, conf_id)
    issues = []
    for first, second in combinations(range(mol.GetNumAtoms()), 2):
        distance = float(np.linalg.norm(positions[first] - positions[second]))
        if distance <= min_distance:
            issues.append({'atom_indices': (first, second), 'distance': distance,
                           'limit': min_distance})
    return issues


def check_nonbonded_clashes(mol, conf_id=-1, *, vdw_scale=0.65):
    """Report close contacts using scaled sums of van der Waals radii.

    Direct neighbors and atom pairs with a shared neighbor are covered by
    the bond length and angle checks.
    """
    positions = _positions(mol, conf_id)
    periodic_table = Chem.GetPeriodicTable()
    radii = [periodic_table.GetRvdw(atom.GetAtomicNum()) for atom in mol.GetAtoms()]
    neighbors = [{other.GetIdx() for other in atom.GetNeighbors()} for atom in mol.GetAtoms()]
    issues = []
    for first, second in combinations(range(mol.GetNumAtoms()), 2):
        if second in neighbors[first] or neighbors[first] & neighbors[second]:
            continue
        limit = vdw_scale * (radii[first] + radii[second])
        distance = float(np.linalg.norm(positions[first] - positions[second]))
        if distance < limit:
            issues.append({'atom_indices': (first, second), 'distance': distance, 'limit': limit})
    return issues


def _distance_bounds(mol):
    reference = Chem.Mol(mol)
    Chem.SanitizeMol(reference)
    return rdDistGeom.GetMoleculeBoundsMatrix(reference, set15bounds=False,
                                              doTriangleSmoothing=False)


def check_bond_lengths(
        mol, conf_id=-1,
        *, relative_tolerance=DEFAULT_BOND_LENGTH_RELATIVE_TOLERANCE):
    """Compare measured lengths with MMFF94 equilibrium lengths.

    Fall back to UFF where MMFF94 has no parameters. Report bonds with no
    reference as unevaluated. A bond is invalid when its length differs from
    the reference by more than the relative tolerance. Hydrogens added for
    atom typing do not add checks.
    """
    if not np.isfinite(relative_tolerance) or relative_tolerance < 0:
        raise ValueError('Relative bond length tolerance must be finite and nonnegative')
    positions = _positions(mol, conf_id)
    if not mol.GetNumBonds():
        return []

    reference_mol = Chem.Mol(mol)
    Chem.SanitizeMol(reference_mol)
    reference_mol = Chem.AddHs(reference_mol)
    mmff_mol = Chem.Mol(reference_mol)
    mmff_properties = AllChem.MMFFGetMoleculeProperties(mmff_mol, mmffVariant='MMFF94')
    issues = []
    for bond in mol.GetBonds():
        first, second = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        distance = float(np.linalg.norm(positions[first] - positions[second]))
        details = {'atom_indices': (first, second), 'bond_index': bond.GetIdx(),
                   'bond_type': str(bond.GetBondType()), 'distance': distance}
        mmff_params = None
        if mmff_properties is not None:
            mmff_params = mmff_properties.GetMMFFBondStretchParams(mmff_mol, first, second)
        if mmff_params is not None:
            _, _, reference_length = mmff_params
            source = 'MMFF94'
        else:
            uff_params = AllChem.GetUFFBondStretchParams(reference_mol, first, second)
            if uff_params is None:
                issues.append({**details, 'reason': 'missing_reference'})
                continue
            _, reference_length = uff_params
            source = 'UFF'

        lower = reference_length * (1.0 - relative_tolerance)
        upper = reference_length * (1.0 + relative_tolerance)
        relative_deviation = (distance - reference_length) / reference_length
        if not lower <= distance <= upper:
            issues.append({**details, 'reference_length': reference_length,
                           'reference_source': source,
                           'deviation': distance - reference_length,
                           'relative_deviation': relative_deviation,
                           'relative_deviation_percent': relative_deviation * 100.0,
                           'lower': lower, 'upper': upper,
                           'relative_tolerance': relative_tolerance,
                           'relative_tolerance_percent': relative_tolerance * 100.0})
    return issues


def _angle_degrees(cosine):
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _angle_from_sides(first_arm, second_arm, opposite):
    cosine = (first_arm ** 2 + second_arm ** 2 - opposite ** 2) / (2 * first_arm * second_arm)
    return _angle_degrees(cosine)


def check_bond_angles(mol, conf_id=-1, *, tolerance=15.0):
    """Report abnormal angles using RDKit 1–3 bounds and reference bond lengths."""
    positions = _positions(mol, conf_id)
    bounds = _distance_bounds(mol)
    reference_lengths = (bounds + bounds.T) / 2
    issues = []
    for atom in mol.GetAtoms():
        center = atom.GetIdx()
        neighbors = sorted(neighbor.GetIdx() for neighbor in atom.GetNeighbors())
        for first, second in combinations(neighbors, 2):
            atom_indices = (first, center, second)
            first_vector = positions[first] - positions[center]
            second_vector = positions[second] - positions[center]
            norm_product = np.linalg.norm(first_vector) * np.linalg.norm(second_vector)
            if norm_product == 0:
                issues.append({'atom_indices': atom_indices, 'message': 'Angle has a zero-length arm'})
                continue

            angle = _angle_degrees(np.dot(first_vector, second_vector) / norm_product)
            first_arm = reference_lengths[first, center]
            second_arm = reference_lengths[second, center]
            lower = max(0.0, _angle_from_sides(first_arm, second_arm, bounds[second, first]) - tolerance)
            upper = min(180.0, _angle_from_sides(first_arm, second_arm, bounds[first, second]) + tolerance)
            if not lower <= angle <= upper:
                issues.append({'atom_indices': atom_indices, 'angle': angle,
                               'lower': lower, 'upper': upper})
    return issues


def check_molecular_graph(mol):
    # 化学图合法性与连通性独立，不读取构象。
    issues = {
        'connectivity': check_connectivity(mol),
        'atom_types': check_atom_types(mol),
        'valence': check_valence(mol),
        'aromaticity': check_aromaticity(mol),
    }
    if not (issues['valence'] or issues['aromaticity']):
        status = Chem.SanitizeMol(Chem.Mol(mol), catchErrors=True)
        if status != Chem.SanitizeFlags.SANITIZE_NONE:
            issues['sanitization'] = [{'failed_operation': str(status)}]
    return {
        'graph_valid': bool(mol.GetNumAtoms()) and not any(
            problems for key, problems in issues.items() if key != 'connectivity'
        ),
        'connected': not issues['connectivity'],
        'issues': issues,
    }


def check_chemical_validity(mol, conf_id=-1, *, overlap_distance=0.001, vdw_scale=0.65,
                            bond_length_relative_tolerance=DEFAULT_BOND_LENGTH_RELATIVE_TOLERANCE,
                            bond_angle_tolerance=15.0, graph_report=None):
    """Return independent graph and geometry checks, plus the legacy combined status."""
    graph_report = check_molecular_graph(mol) if graph_report is None else graph_report
    issues = {**graph_report['issues'], 'coordinates': check_coordinates(mol, conf_id)}
    skipped = {}

    if issues['coordinates']:
        for name in ('atom_overlap', 'nonbonded_clashes', 'bond_lengths', 'bond_angles'):
            skipped[name] = 'A finite 3D conformer is required'
    else:
        issues['atom_overlap'] = check_atom_overlap(mol, conf_id, min_distance=overlap_distance)
        if issues['atom_types']:
            skipped['nonbonded_clashes'] = 'Concrete atom types are required'
        else:
            issues['nonbonded_clashes'] = check_nonbonded_clashes(mol, conf_id, vdw_scale=vdw_scale)

        length_and_angle_checks = (
            ('bond_lengths', check_bond_lengths, bond_length_relative_tolerance),
            ('bond_angles', check_bond_angles, bond_angle_tolerance),
        )
        for name, check, tolerance in length_and_angle_checks:
            if not graph_report['graph_valid']:
                skipped[name] = 'A valid molecular graph is required for geometry reference values'
                continue
            try:
                if name == 'bond_lengths':
                    issues[name] = check(mol, conf_id, relative_tolerance=tolerance)
                else:
                    issues[name] = check(mol, conf_id, tolerance=tolerance)
            except (ValueError, RuntimeError) as error:
                skipped[name] = str(error)

    return {**graph_report, 'valid': graph_report['graph_valid'] and not any(issues.values()) and not skipped,
            'issues': issues, 'skipped': skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('molecule', type=Path, help='MOL or single-molecule SDF with a 3D conformer')
    parser.add_argument('--bond-length-relative-tolerance', type=float,
                        default=DEFAULT_BOND_LENGTH_RELATIVE_TOLERANCE,
                        help='Allowed relative bond length deviation (default: %(default)s)')
    args = parser.parse_args()
    if (not np.isfinite(args.bond_length_relative_tolerance)
            or args.bond_length_relative_tolerance < 0):
        parser.error('--bond-length-relative-tolerance must be finite and nonnegative')
    if args.molecule.suffix.lower() == '.sdf':
        supplier = Chem.SDMolSupplier(str(args.molecule), sanitize=False, removeHs=False)
        if len(supplier) != 1:
            parser.error('The SDF must contain one molecule')
        mol = supplier[0]
    elif args.molecule.suffix.lower() == '.mol':
        mol = Chem.MolFromMolFile(str(args.molecule), sanitize=False, removeHs=False)
    else:
        parser.error('Expected a .sdf or .mol file')
    if mol is None:
        parser.error('RDKit could not read the molecule')

    report = check_chemical_validity(
        mol, bond_length_relative_tolerance=args.bond_length_relative_tolerance)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
