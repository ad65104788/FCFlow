"""Detect coincident PDBQT branch endpoints before Vina reads the ligand."""

import math
import sys


class AtomOverlapError(ValueError):
    pass


def check_pdbqt_branch_overlap(pdbqt_path):
    """Check rotation axes using atom serial numbers and final PDBQT coordinates.

    Match Vina's axis_frame condition (tree.h): an axis length below double
    precision epsilon triggers internal_error. Inspect the serialized input
    because rounding to three decimal places can make distinct atoms coincide.
    """
    coordinates = {}
    branches = []
    with open(pdbqt_path) as handle:
        for line in handle:
            record = line[:6].strip()
            if record in ('ATOM', 'HETATM'):
                serial = int(line[6:11])
                coordinates[serial] = tuple(float(line[start:start + 8]) for start in (30, 38, 46))
            elif record == 'BRANCH':
                branches.append(tuple(map(int, line.split()[1:3])))

    for start, end in branches:
        distance = math.dist(coordinates[start], coordinates[end])
        if distance < sys.float_info.epsilon:
            raise AtomOverlapError(
                f'PDBQT BRANCH {start} {end} has coincident endpoints: '
                f'distance={distance:.6g} A')
