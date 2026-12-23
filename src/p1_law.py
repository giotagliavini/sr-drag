#!/usr/bin/env python3
"""The selected shape correction delta of eq. (18), read from the
final.json of the run that selected it, so that every script, Part 2
and the field deployment included, uses the reported law rather than a
retyped form.

    import p1_law
    g, feats = p1_law.expr3()          # on 3D descriptors
    g2, feats2 = p1_law.expr2()        # the same law on silhouettes
    delta = p1_law.eval2(frame)        # ... evaluated

A final.json that holds only (a, b) is read as |a|**CSF + b.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)

# every 3D input the correction may use, and the 2D column that
# replaces it when the law is inherited onto silhouette descriptors
SWAP = {'CSF': 'csf2',
        'sphericity': 'phi2',
        'crosswise_sph': 'perp2',
        'epsilon': 'eps2',
        'flatness': 'flat2',
        'elongation': 'elong2',
        'area_ratio': 'Ar2'}
_ID = re.compile(r'[A-Za-z_]\w*')
_C = {}


def tag():
    return os.environ.get('P1_TAG', '')


def _sel(t):
    if t not in _C:
        fin = json.load(open(os.path.join(P, 'results', 'p1_hs' + t,
                                          'final.json')))
        g, feats = fin.get('g'), fin.get('feats')
        if not g:          # runs predating the expression record
            g = f'{abs(float(fin["a"]))!r} ** CSF + ({float(fin["b"])!r})'
            feats = ['CSF']
        toks = set(_ID.findall(g))
        _C[t] = (g, [f for f in (feats or []) if f in toks])
    return _C[t]


def expr3(t=None):
    """The correction and the descriptors it uses, 3D names."""
    return _sel(tag() if t is None else t)


def expr2(t=None):
    """The same correction written on silhouette descriptors.

    Exits if the law uses a 3D descriptor with no 2D counterpart, rather
    than leave a 3D column name in an expression meant for silhouettes.
    """
    g, feats = _sel(tag() if t is None else t)
    missing = [f for f in feats if f not in SWAP]
    if missing:
        raise SystemExit(f'the selected correction uses {missing}, which '
                         'has no silhouette counterpart; it cannot be '
                         'inherited onto 2D descriptors')
    for k in sorted(SWAP, key=len, reverse=True):
        g = g.replace(k, SWAP[k])
    return g, [SWAP[f] for f in feats]


# The same law with its constants left free. Analyses that refit the
# constants (on silhouettes, or per split against Re) get the reported
# form with numbered slots @0#, @1#, ..., so only the constants vary.
_SLOT = re.compile(r'@(\d+)#')


def _template(t):
    fin = json.load(open(os.path.join(P, 'results', 'p1_hs' + t,
                                      'final.json')))
    tm = fin.get('g_template')
    if tm:
        p0, feats = [], _sel(t)[1]
        # the stored template carries the fitted constants in g; read
        # them back off the substituted expression in slot order
        g = _sel(t)[0]
        # unsigned, exactly as p1_final.py built the template: a
        # leading minus stayed in the template text, not in the slot
        num = re.compile(r'(?<![\w.])\d+\.\d+(?:[eE]-?\d+)?(?![\w.])')
        hit = num.findall(g)
        n = len(set(_SLOT.findall(tm)))
        p0 = [float(x) for x in hit[:n]]
        return tm, tuple(p0), feats
    return '@0# ** CSF + (@1#)', (abs(float(fin['a'])),
                                  float(fin['b'])), ['CSF']


def fill(tm, p):
    """Substitute constants into a slotted template."""
    return _SLOT.sub(lambda m: repr(float(p[int(m.group(1))])), tm)


def template3(t=None):
    """(template, starting constants, descriptors), 3D names."""
    return _template(tag() if t is None else t)


def template2(t=None):
    """The same, on silhouette descriptors."""
    tm, p0, feats = _template(tag() if t is None else t)
    missing = [f for f in feats if f not in SWAP]
    if missing:
        raise SystemExit(f'the selected correction uses {missing}, which '
                         'has no silhouette counterpart')
    for k in sorted(SWAP, key=len, reverse=True):
        tm = tm.replace(k, SWAP[k])
    return tm, p0, [SWAP[f] for f in feats]


def fn3(t=None):
    """(callable(p, frame) -> delta, starting constants) for refits."""
    import p1_hs as H
    tm, p0, feats = template3(t)
    return (lambda p, dd: H.on(fill(tm, p), dd, feats)), p0


def eval2(d, t=None):
    """Evaluate the inherited law on any mapping carrying its 2D
    columns (a DataFrame or a plain dict of arrays)."""
    import numpy as np
    import p1_hs as H
    g, feats = expr2(t)
    env = {c: np.asarray(d[c], float) for c in feats}
    n = max((v.size for v in env.values()), default=1)
    return np.asarray(H.evx(g, env), float)*np.ones(n)


def eval_params(p, d, t=None):
    """The reported law with constants `p`, on a frame or a mapping;
    the entry point for refits (bootstrap draws, per-split fits).

        eval_params(p, frame)            # DataFrame
        eval_params(p, {'CSF': x})       # arrays, or a single value
    """
    import numpy as np
    import p1_hs as H
    tm, _, feats = template3(t)
    env = {c: np.asarray(d[c], float) for c in feats}
    n = max((v.size for v in env.values()), default=1)
    return np.asarray(H.evx(fill(tm, p), env), float)*np.ones(n)
