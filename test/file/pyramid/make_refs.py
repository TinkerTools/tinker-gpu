#!/usr/bin/env python3
"""CPU references of the pyramid fixtures for PYRAMID-ref in test/pyramid.cpp.

Each fixture is the key of this directory with each "pyramid T vref" line
given the measure V, H or A as pyrMeasKey in test/pyramid.cpp writes it, and
with the extra lines of the fixture and those of TIGHT, which make the errors
of the Ewald sums small. Tinker testgrad, on one thread, writes
the energy and the analytic gradient of each to
test/ref/pyramid/<name>_<meas>.txt.

    make_refs.py /path/to/tinker/source/testgrad.x

The CPU program and the tinker9 submodule should be the same Tinker version.
"""

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', 'ref', 'pyramid')
PRMS = ['pyramid.prm', 'pyramid_kw.prm', 'ammonia.prm']
MEAS = 'VHA'

# terms left on alone by the fixtures named for them
REPEL_ONLY = 'multipoleterm  none\npolarizeterm  none\nchgtrnterm  none\nchgflxterm  none\n'
POLAR_ONLY = 'multipoleterm  none\n'
# kTight of test/pyramid.cpp
TIGHT = 'ewald-eps  1.0D-10\npme-density  5.0\n'

# name: (coordinates, key, extra lines)
FIXTURES = {
    'vac': ('clus', 'vac', ''),
    'pme': ('clus', 'pme', ''),
    'list': ('clus', 'list', ''),
    'hippo': ('clus', 'hippo', ''),
    'aplus': ('clus', 'aplus', ''),
    'aplus_pme': ('clus', 'aplus_pme', ''),
    'chiral_vac': ('chiral', 'vac', ''),
    'exf': ('clus', 'exf', ''),
    'ammonia': ('ammonia', 'ammonia', ''),
    'bond': ('clus', 'bond', ''),
    'bond_pme': ('clus', 'bond_pme', ''),
    'bond_list': ('clus', 'bond_list', ''),
    'bond_hippo': ('clus', 'bond_hippo', ''),
    'bond_aplus': ('clus', 'bond_aplus', ''),
    'ammonia_bond': ('ammonia', 'ammonia_bond', ''),
    'hippo_repel': ('clus', 'hippo', REPEL_ONLY),
    'vac_polar': ('clus', 'vac', POLAR_ONLY),
    'lmda': ('clus', 'lmda', ''),
    'hippo_lmda': ('clus', 'hippo_lmda', ''),
    'aplus_lmda': ('clus', 'aplus_lmda', ''),
    'lmda_list': ('clus', 'lmda_list', ''),
    'lmda_list_st': ('clus', 'lmda_list_st', ''),
    'hippo_lmda_st': ('clus', 'hippo_lmda_st', ''),
    'lmda_rep': ('clus', 'lmda_rep', ''),
    'lmda_exf': ('clus', 'lmda_exf', ''),
    'bond_lmda': ('clus', 'bond_lmda', ''),
    'cflux_lmda': ('clus', 'cflux_lmda', ''),
}

RE_PYR = re.compile(r'^\s*pyramid\s+(\d+)\s+([0-9.eE+-]+)\s*$', re.I)
RE_WORD = re.compile(r'^\s*pyramid(\s|$)', re.I)


def ref_from_v(v, meas):
    """pyrRefFromV of test/pyramid.cpp, in the same order of operations."""
    if meas == 'V':
        return v
    c = 1.5 * math.sqrt(3.0)
    h = v / c
    for _ in range(100):
        fh = c * h * (1 - h * h) - v
        dh = c * (1 - 3 * h * h)
        h -= fh / dh
    if meas == 'H':
        return h
    d = (9 * h * h - 1) / 2
    return (2.0 / 3.0) * math.atan2(v, -d) * 180 / math.pi


def meas_key(key, meas):
    """pyrMeasKey of test/pyramid.cpp."""
    with open(os.path.join(HERE, key + '.key')) as f:
        lines = f.read().split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    out = []
    nconv = 0
    for line in lines:
        m = RE_PYR.match(line)
        if RE_WORD.match(line) and not m:
            sys.exit('%s.key: not "pyramid type value": %s' % (key, line))
        if meas != 'V' and m:
            q = ref_from_v(float(m.group(2)), meas)
            out.append('pyramid %8s %16.10f  %c' % (m.group(1), q, meas))
            nconv += 1
        else:
            out.append(line)
    if meas != 'V' and nconv == 0:
        sys.exit('%s.key: no pyramid line to convert' % key)
    return '\n'.join(out) + '\n'


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    testgrad = os.path.abspath(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for name, (base, key, extra) in FIXTURES.items():
        for meas in MEAS:
            with tempfile.TemporaryDirectory() as tmp:
                for p in PRMS:
                    shutil.copy(os.path.join(HERE, p), tmp)
                shutil.copy(os.path.join(HERE, base + '.xyz'), tmp)
                with open(os.path.join(tmp, 'ref.key'), 'w') as f:
                    f.write(meas_key(key, meas) + extra + TIGHT + 'digits  8\n')
                r = subprocess.run([testgrad, base + '.xyz', '-k', 'ref.key', 'Y', 'N'], cwd=tmp, env=env,
                                   capture_output=True, text=True)
            lines = r.stdout.split('\n')
            etot = [l for l in lines if 'Total Potential Energy :' in l]
            table = [i for i, l in enumerate(lines) if 'Cartesian Gradient Breakdown over Individual Atoms' in l]
            if r.returncode != 0 or len(etot) != 1 or len(table) != 1:
                sys.exit('%s %s failed:\n%s%s' % (name, meas, r.stdout, r.stderr))
            path = os.path.join(OUT, '%s_%s.txt' % (name, meas))
            with open(path, 'w') as f:
                f.write(' Pyramid fixture %s.xyz with %s.key, measure %s (make_refs.py)\n\n' % (base, key, meas))
                f.write(etot[0] + '\n\n')
                f.write('\n'.join(lines[table[0]:]))
            print(path)


if __name__ == '__main__':
    main()
