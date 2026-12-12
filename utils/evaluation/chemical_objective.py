LOGP_RANGE = (-0.4, 5.6)


def chemical_deficit(chemistry, *, positive_part=None):
    if positive_part is None:
        positive_part = lambda value: max(value, 0)
    logp = chemistry['logp']
    return (4 * positive_part(0.401 - chemistry['qed'])
            + 2 * positive_part(0.421 - chemistry['sa'])
            + 0.2 * positive_part(4 - chemistry['lipinski'])
            + (positive_part(LOGP_RANGE[0] - logp) + positive_part(logp - LOGP_RANGE[1])) / 4)
