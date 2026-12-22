#!/usr/bin/env python3
"""Generate src/ca_correct.cpp from RawTherapee 5.11 CA_correct_RT.cc.

The port is assembled from upstream's own text so that the arithmetic is
copied, not retyped:
  - the SSE2 blocks are dropped (no #else branches exist, so what remains
    is upstream's scalar path);
  - the tile loops of the detection and correction passes, the fit and
    the copy-back are taken verbatim by line range;
  - progress reporting, verbose output and the per-thread reduction are
    removed; the reduction is redone in tile order after the detection
    pass, which equals upstream run with one thread.
Usage: make_port.py <CA_correct_RT.cc> <out.cpp>
"""
import hashlib, re, sys

UPSTREAM_SHA = "7127700caa34f19304ba66d385b8b4fc5393df9cba21e12ec8464d14ab00185b"

src_path, out_path = sys.argv[1], sys.argv[2]
raw = open(src_path, 'rb').read()
assert hashlib.sha256(raw).hexdigest() == UPSTREAM_SHA, "unexpected upstream file"
lines = raw.decode().split('\n')

scalar, skip = [], False
for l in lines:
    if l.strip().startswith('#ifdef __SSE2__'):
        skip = True
        continue
    if skip and l.strip().startswith('#endif'):
        skip = False
        continue
    if not skip:
        scalar.append(l)

def rng(a, b):            # 1-based inclusive, scalar numbering
    return '\n'.join(scalar[a - 1:b])

def find(s):
    hits = [i + 1 for i, l in enumerate(scalar) if s in l]
    assert len(hits) == 1, (s, hits)
    return hits[0]

def drop_block(text, opener):
    """Remove every statement starting with `opener` up to its matching brace."""
    while True:
        i = text.find(opener)
        if i < 0:
            return text
        j = text.index('{', i)
        depth = 0
        k = j
        while True:
            if text[k] == '{': depth += 1
            elif text[k] == '}':
                depth -= 1
                if depth == 0: break
            k += 1
        ls = text.rfind('\n', 0, i)
        text = text[:ls] + text[k + 1:]

# Anchors (asserted unique) rather than bare numbers.
lin_a = find('bool LinEqSolve(')
lin_b = find('//end of linear equation solver') - 1
t1_a  = find('for (int top = -border ; top < height; top += ts - border2) {')
t1_b  = find('//end of diagnostic pass') - 1
fit_a = find('if (blockdenom[dir][c]) {') - 2   # first line inside upstream's omp single block
fit_b = find('//fitparams[polyord*i+j] gives the coefficients')
t2_a  = find('for (int top = -border; top < height; top += ts - border2) {')
t2_b  = find('// copy temporary image matrix back to image matrix') - 2
cp_a  = find('for (int row = cb; row < height - cb; row++) {')
cp_b  = cp_a + 6

linsolve = rng(lin_a, lin_b)

tile1 = rng(t1_a, t1_b)
tile1 = drop_block(tile1, 'if (plistener) {')
tile1 = drop_block(tile1, 'if (fabsf(CAshift[dir][c]) < 2.0f) {')
assert 'blockavethr' not in tile1 and 'plistener' not in tile1

fit = rng(fit_a, fit_b)
fit = drop_block(fit, 'if (settings->verbose) {')
fit = re.sub(r'\n\s*std::cout << "CA correction pass failed[^\n]*', '', fit)
assert 'std::cout' not in fit and 'settings' not in fit

tile2 = rng(t2_a, t2_b)
tile2 = drop_block(tile2, 'if (plistener) {')
assert 'plistener' not in tile2
# Upstream supports manual CA too; the port is auto only, so the manual
# branches (dead when autoCA is true and no fit is passed in) are removed.
tile2 = drop_block(tile2, 'if (!autoCA || fitParamsIn) {')
m = re.search(r'\n(\s*)if \(!autoCA\) \{.*?\n\1\} else \{\n(.*?)\n\1\}//end of setting CA shift parameters',
              tile2, re.S)
assert m, "manual/auto shift branch not found"
body = m.group(2)
tile2 = tile2[:m.start()] + '\n' + body + '\n' + m.group(1) + '//end of setting CA shift parameters' + tile2[m.end():]
assert 'autoCA' not in tile2 and 'cared' not in tile2

copyback = rng(cp_a, cp_b)

template = open(__file__.replace('make_port.py', 'ca_correct.cpp.in')).read()
out = (template.replace('@LINSOLVE@', linsolve)
               .replace('@TILE1@', tile1)
               .replace('@FIT@', fit)
               .replace('@TILE2@', tile2)
               .replace('@COPYBACK@', copyback))
assert not re.search(r'@[A-Z0-9]+@', out), 'unfilled placeholder'
open(out_path, 'w').write(out)
print('wrote', out_path)
