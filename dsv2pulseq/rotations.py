"""
Factor 3D rotations out of a Pulseq sequence (Pulseq 1.5 ROTATIONS extension).

DSV files contain the gradients already rotated onto the physical axes, so a converted
radial / spiral / PROPELLER sequence stores one unique arbitrary gradient per axis and per
shot. This module finds blocks whose gradient waveforms are exact 3D rotations of each
other, keeps one set of gradients per group (the first block's physical gradients, used as
the "logical" gradients) and attaches a rotation extension to the other blocks:

    G_physical(block) = R(block) @ G_logical(group)

R is found with the Kabsch algorithm (proper rotation, det = +1) and every block is checked
against `tol` before it is rewritten; blocks that are not a rotation are copied unchanged.

Needs a pypulseq version with `make_rotation` (master after 2026-12-03, release > 1.5.0.post2).
"""

import copy
import logging
import time
from types import SimpleNamespace

import numpy as np
import pypulseq as pp

CHANNELS = ('x', 'y', 'z')


def _check_pypulseq():
    if not hasattr(pp, 'make_rotation'):
        raise ImportError(
            'This pypulseq version cannot write the ROTATIONS extension (pp.make_rotation is missing). '
            'Install pypulseq master (> 1.5.0.post2).'
        )


def _grad_samples(grad, raster):
    """Return (start_idx, samples, first, last) of a gradient on the gradient raster (sample centers)."""
    start = int(round(grad.delay / raster))
    if grad.type == 'trap':
        t_rise, t_flat, t_fall = grad.rise_time, grad.flat_time, grad.fall_time
        n = int(round((t_rise + t_flat + t_fall) / raster))
        t = (np.arange(n) + 0.5) * raster
        wf = np.interp(t, [0, t_rise, t_rise + t_flat, t_rise + t_flat + t_fall],
                       [0, grad.amplitude, grad.amplitude, 0])
        return start, wf, 0.0, 0.0
    if getattr(grad, 'time_id', 0) not in (0, None):
        return None  # non-uniform time shape: not handled
    return start, np.asarray(grad.waveform, dtype=float), float(grad.first), float(grad.last)


def _block_matrix(blk, raster):
    """
    3 x (n + 2) matrix [first | samples | last] of the block's gradients on a common grid,
    plus the start index of that grid. Returns None if the block cannot be represented.
    """
    parts = {}
    for ax in CHANNELS:
        g = getattr(blk, 'g' + ax, None)
        if g is None:
            continue
        p = _grad_samples(g, raster)
        if p is None:
            return None
        parts[ax] = p
    if not parts:
        return None
    start = min(p[0] for p in parts.values())
    stop = max(p[0] + len(p[1]) for p in parts.values())
    M = np.zeros((3, stop - start + 2))
    for i, ax in enumerate(CHANNELS):
        if ax not in parts:
            continue
        s, wf, first, last = parts[ax]
        o = s - start
        M[i, 1 + o:1 + o + len(wf)] = wf
        # first/last only exist at this axis' own edges; on the common grid they are only
        # meaningful when the axis spans the whole grid (otherwise the edge value is 0)
        M[i, 0] = first if o == 0 else 0.0
        M[i, -1] = last if o + len(wf) == stop - start else 0.0
    return start, M


def _kabsch(W_ref, W):
    """Proper rotation R minimising ||R @ W_ref - W||."""
    H = W @ W_ref.T
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt)) or 1.0
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def _invariant_key(start, M):
    """Rotation-invariant hash key: grid position/length and singular values."""
    s = np.linalg.svd(M, compute_uv=False)
    scale = s[0] if s[0] > 0 else 1.0
    return (start, M.shape[1], tuple(np.round(s / scale, 6)), round(float(np.log10(scale)), 4))


def _logical_grads(start, M, raster, system):
    """Arbitrary gradient events (x, y, z) reproducing matrix M on the grid starting at `start`."""
    grads = []
    for i, ax in enumerate(CHANNELS):
        row = M[i]
        if not np.any(row):
            grads.append(None)
            continue
        wf = row[1:-1]
        g = pp.make_arbitrary_grad(channel=ax, waveform=wf, first=row[0], last=row[-1],
                                   delay=start * raster, system=system)
        grads.append(g)
    return grads


def _other_events(blk):
    """All non-gradient events of a block, ready to be passed to add_block."""
    ev = []
    if blk.rf is not None:
        ev.append(blk.rf)
    if blk.adc is not None:
        ev.append(blk.adc)
    for trig in getattr(blk, 'trigger', {}).values():
        ev.append(trig)
    if blk.label is not None:
        ev.extend(blk.label.values())
    if blk.soft_delay is not None:
        ev.append(blk.soft_delay)
    if blk.rf_shim is not None:
        ev.append(blk.rf_shim)
    ev.append(pp.make_delay(blk.block_duration))
    return ev


def factor_rotations(seq: pp.Sequence, tol: float = 1e-5, min_angle: float = 1e-9) -> pp.Sequence:
    """
    Return a new sequence where blocks whose gradients are rotations of an earlier block's
    gradients reuse that block's gradient events plus a rotation extension.

    Parameters
    ----------
    seq : pp.Sequence
        Input sequence (gradients on physical axes, no rotation extensions).
    tol : float
        Maximum allowed error |R @ G_ref - G| relative to max |G| of the block. Blocks above
        it are copied unchanged.
    min_angle : float
        Rotations closer to identity than this (Frobenius norm of R - I) are not written.
    """
    _check_pypulseq()
    t0 = time.time()
    # After Sequence.read() the raster times from the file are only set on the sequence,
    # seq.system keeps the defaults (e.g. rf_raster_time 1 us instead of the file's 5 us).
    # Using those defaults would rescale RF time shapes on write.
    system = copy.deepcopy(seq.system)
    system.rf_raster_time = seq.rf_raster_time
    system.grad_raster_time = seq.grad_raster_time
    system.adc_raster_time = seq.adc_raster_time
    system.block_duration_raster = seq.block_duration_raster
    raster = system.grad_raster_time

    new = pp.Sequence(system=system)
    for key, val in seq.definitions.items():
        if key in ('TotalDuration', 'RequiredExtensions'):
            continue
        new.set_definition(key, val)

    groups = {}  # invariant key -> list of (M_ref, grads_ref)
    n_rot = n_ref = n_plain = n_fail = 0
    max_err = 0.0

    for block_id in seq.block_events:
        blk = seq.get_block(block_id)
        if blk.rotation is not None:
            raise ValueError(f'Block {block_id} already has a rotation extension.')
        others = _other_events(blk)
        bm = _block_matrix(blk, raster)
        if bm is None:
            grads = [getattr(blk, 'g' + ax) for ax in CHANNELS]
            new.add_block(*[g for g in grads if g is not None], *others)
            n_plain += 1
            continue

        start, M = bm
        gmax = np.abs(M).max()
        key = _invariant_key(start, M)
        match = None
        for M_ref, grads_ref in groups.get(key, []):
            R = _kabsch(M_ref, M)
            err = np.abs(R @ M_ref - M).max() / gmax
            if err < tol:
                match = (R, grads_ref, err)
                break

        if match is None:
            grads_ref = _logical_grads(start, M, raster, system)
            groups.setdefault(key, []).append((M, grads_ref))
            new.add_block(*[g for g in grads_ref if g is not None], *others)
            n_ref += 1
            continue

        R, grads_ref, err = match
        max_err = max(max_err, err)
        grads = [g for g in grads_ref if g is not None]
        if np.linalg.norm(R - np.eye(3)) < min_angle:
            new.add_block(*grads, *others)
        else:
            new.add_block(*grads, *others, pp.make_rotation(rot_matrix=R))
            n_rot += 1

    logging.info(
        f'factor_rotations: {len(seq.block_events)} blocks, {n_ref} reference gradient sets, '
        f'{n_rot} rotated blocks, {n_plain} copied unchanged, max rel. error {max_err:.2e} '
        f'({time.time() - t0:.1f}s)'
    )
    new.factor_rotations_stats = SimpleNamespace(
        n_blocks=len(seq.block_events), n_ref=n_ref, n_rot=n_rot, n_plain=n_plain, max_err=max_err
    )
    return new


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='Rewrite a .seq file using the Pulseq 1.5 ROTATIONS extension.')
    parser.add_argument('in_file', help='Input .seq file.')
    parser.add_argument('out_file', help='Output .seq file.')
    parser.add_argument('--tol', type=float, default=1e-5, help='Max relative gradient error per block.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    t0 = time.time()
    seq = pp.Sequence()
    seq.read(args.in_file)
    logging.info(f'read {args.in_file} in {time.time() - t0:.1f}s')
    new = factor_rotations(seq, tol=args.tol)
    t1 = time.time()
    new.write(args.out_file)
    logging.info(f'wrote {args.out_file} in {time.time() - t1:.1f}s')


if __name__ == '__main__':
    main()
