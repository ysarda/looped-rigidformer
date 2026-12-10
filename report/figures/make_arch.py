"""Architecture diagrams for the report: the shared simulator pipeline, and the decoder of every variant tried.

    uv run python report/figures/make_arch.py
writes pipeline.pdf and decoders.pdf next to this file (and .png copies with --png, for checking by eye).
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK = '#222222'
C = {
    'tok': '#ffffff', 'enc': '#e8e8e8', 'layer': '#cfe0f5', 'shared': '#cdebd9', 'pred': '#f3e3c3',
    'phys': '#f6d2c4', 'side': '#e6dcf5', 'loss': '#ffffff',
}


def box(ax, x, y, w, h, text, fc, fs=7, ls='-', bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.6', fc=fc, ec=INK, lw=0.8, ls=ls,
                                mutation_aspect=0.25))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK,
            fontweight='bold' if bold else 'normal', linespacing=1.15)
    return (x, y, w, h)


def arrow(ax, p, q, ls='-', color=INK, rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=lw, color=color, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def line(ax, pts, ls='-', color=INK, lw=0.8):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle='butt')


def plus(ax, x, y, r=1.1):
    # a marker, not a patch, so it stays round whatever the panel's aspect
    ax.plot([x], [y], marker='o', ms=8, mfc='white', mec=INK, mew=0.8, zorder=3)
    ax.plot([x], [y], marker='+', ms=5, mec=INK, mew=0.8, zorder=4)


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])
B = lambda b: (b[0] + b[2] / 2, b[1])


def chain(ax, boxes):
    for a, b in zip(boxes, boxes[1:]):
        arrow(ax, R(a), L(b))


def panel(ax, title, height):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis('off')
    ax.text(0, height, title, ha='left', va='top', fontsize=8, color=INK)


def pipeline(path):
    fig, ax = plt.subplots(figsize=(6.5, 1.35))
    fig.subplots_adjust(0, 0, 1, 1)
    panel(ax, '', 12)
    y, h = 3.2, 5.6
    b = [box(ax, 0.5, y, 13, h, 'last 4 frames\nsurface points\nper object', C['tok']),
         box(ax, 18, y, 15, h, 'Encoder\nPointNet, anchor\npooling', C['enc']),
         box(ax, 37.5, y, 15, h, 'Decoder\nattention over all\nanchor tokens', C['layer'], bold=True),
         box(ax, 57, y, 15, h, 'Predictor\nacceleration\nper anchor', C['pred']),
         box(ax, 76.5, y, 13, h, 'Verlet step,\nKabsch fit to\nrigid motion', C['phys']),
         box(ax, 92.5, y, 7, h, 'frame\n$t{+}1$', C['tok'])]
    chain(ax, b)
    ax.text(45, y + h + 0.5, 'differs between the variants', ha='center', va='bottom', fontsize=6.5, style='italic')
    line(ax, [(96, y), (96, 1.0), (7, 1.0)], ls=(0, (3, 2)))
    arrow(ax, (7, 1.0), (7, y), ls=(0, (3, 2)))
    ax.text(51, 1.35, 'rollout: append the new frame and repeat', ha='center', va='bottom', fontsize=6.5)
    fig.savefig(path)
    return fig


def taps(ax, sources, ybus, target, label):
    """Lines from the bottom of each source down to a bus, and along it into the target's left side."""
    for s in sources:
        line(ax, [B(s), (B(s)[0], ybus)])
    tx, ty = L(target)
    line(ax, [(B(sources[0])[0], ybus), (tx - 2.5, ybus), (tx - 2.5, ty)])
    arrow(ax, (tx - 2.5, ty), (tx, ty))
    ax.text(B(sources[0])[0] + 1, ybus - 0.4, label, ha='left', va='top', fontsize=6.2)


def injected_chain(ax, y, h, n_shown, x0=13, w=9, gap=4.5, dots_after=2, label=lambda i, n: 'L'):
    """x -> L -> (+) -> L -> (+) ... -> L with the tokens x re-injected at every (+). Returns the layer boxes."""
    xin = box(ax, 0.5, y, 8, h, 'tokens\n$x$', C['tok'])
    layers, prev, cx = [], xin, x0
    ytop = y + h + 1.4
    line(ax, [T(xin), (T(xin)[0], ytop)])
    for i in range(n_shown):
        if i > 0:
            px = cx + 1.6
            plus(ax, px, y + h / 2)
            arrow(ax, R(prev), (px - 1.1, y + h / 2))
            line(ax, [(T(xin)[0], ytop), (px, ytop)])
            arrow(ax, (px, ytop), (px, y + h / 2 + 1.1))
            cx += 3.2
            src = (px + 1.1, y + h / 2)
        else:
            src = R(prev)
        if i == dots_after and n_shown > dots_after + 1:
            ax.text(cx + 1.5, y + h / 2, '$\\cdots$', ha='center', va='center', fontsize=8)
            arrow(ax, src, (cx, y + h / 2))
            cx += 3
            src = (cx, y + h / 2)
            arrow(ax, (cx - 3 + 2.6, y + h / 2), (cx + 0.6, y + h / 2))
        b = box(ax, cx + (0.6 if i == dots_after and n_shown > dots_after + 1 else 0), y, w, h, label(i, n_shown),
                C['shared'])
        if not (i == dots_after and n_shown > dots_after + 1):
            arrow(ax, src, L(b))
        layers.append(b)
        prev, cx = b, b[0] + w + gap
    return xin, layers


def decoders(path):
    hs = [9, 9, 11, 7, 18, 17.5]
    fig, axes = plt.subplots(len(hs), 1, figsize=(6.5, 8.6), gridspec_kw={'height_ratios': hs})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005, hspace=0.25)
    y, h = 3.2, 4.0

    # (a) control
    ax = axes[0]
    panel(ax, '(a) Control: four distinct layers, multi-depth readout. 17.9M parameters.', hs[0])
    xin = box(ax, 0.5, y, 8, h, 'tokens\n$x$', C['tok'])
    ls = [box(ax, 13 + 13 * i, y, 9, h, f'$L_{i + 1}$', C['layer']) for i in range(4)]
    chain(ax, [xin] + ls)
    rd = box(ax, 70, y, 11, h, 'concat\n4 outputs', C['tok'])
    pr = box(ax, 86, y, 13, h, 'Predictor', C['pred'])
    arrow(ax, R(rd), L(pr))
    taps(ax, [xin, ls[0], ls[1], ls[3]], 1.3, rd, '')

    # (b) looped v1
    ax = axes[1]
    panel(ax, '(b) Looped v1: one shared layer run $T$ times, same multi-depth readout. 11.6M.', hs[1])
    xin = box(ax, 0.5, y, 8, h, 'tokens\n$x$', C['tok'])
    ls = [box(ax, 13 + 13 * i, y, 9, h, 'L' if i < 3 else 'L\n(pass $T$)', C['shared']) for i in (0, 1, 3)]
    chain(ax, [xin, ls[0], ls[1]])
    ax.text(43.5, y + h / 2, '$\\cdots$', ha='center', va='center', fontsize=8)
    arrow(ax, R(ls[1]), (41.5, y + h / 2))
    arrow(ax, (45.5, y + h / 2), L(ls[2]))
    rd = box(ax, 70, y, 11, h, 'concat passes\n0, 1, 2, $T$', C['tok'])
    pr = box(ax, 86, y, 13, h, 'Predictor', C['pred'])
    arrow(ax, R(rd), L(pr))
    taps(ax, [xin, ls[0], ls[1], ls[2]], 1.3, rd, '')

    # (c) looped v2
    ax = axes[2]
    panel(ax, '(c) Looped v2: input injection, the predictor reads the last pass only. 11.6M.', hs[2])
    xin, ls = injected_chain(ax, y - 0.5, h, 4, label=lambda i, n: 'L' if i < n - 1 else 'L\n(pass $T$)')
    pr = box(ax, 86, y - 0.5, 13, h, 'Predictor', C['pred'])
    arrow(ax, R(ls[-1]), L(pr))
    ax.text(99, 0.1, '$\\oplus$: norm(previous output) + $x$', ha='right', va='bottom', fontsize=6.2)

    # (d) single pass
    ax = axes[3]
    panel(ax, '(d) Single pass: (c) trained and run with $T=1$. Same 11.6M parameters.', hs[3])
    xin = box(ax, 0.5, 1.0, 8, h, 'tokens\n$x$', C['tok'])
    l1 = box(ax, 13, 1.0, 9, h, 'L', C['shared'])
    pr = box(ax, 86, 1.0, 13, h, 'Predictor', C['pred'])
    chain(ax, [xin, l1, pr])

    # (e) re-lookup
    ax = axes[4]
    yt = 10.6
    panel(ax, "(e) Re-lookup: (c) plus the geometry of each pass's provisional answer.", hs[4])
    xin, ls = injected_chain(ax, yt, h, 4, label=lambda i, n: 'L' if i < n - 1 else 'L\n(pass $T$)')
    pr = box(ax, 86, yt, 13, h, 'Predictor', C['pred'])
    arrow(ax, R(ls[-1]), L(pr))
    yb, hb = 1.2, 4.6
    sb = [box(ax, 13, yb, 15, hb, 'Predictor\n(no gradient)', C['pred'], fs=6.5),
          box(ax, 32, yb, 17, hb, 'Verlet + Kabsch:\nprovisional\nnext state', C['phys'], fs=6.5),
          box(ax, 53, yb, 17, hb, 'contact vectors,\nvelocity, accel.\nper vertex', C['side'], fs=6.5),
          box(ax, 74, yb, 10, hb, 'PointNet\n(zero init)', C['side'], fs=6.5)]
    arrow(ax, B(ls[0]), T(sb[0]))
    chain(ax, sb)
    px = ls[1][0] - 1.6
    line(ax, [R(sb[3]), (85.5, yb + hb / 2), (85.5, yb + hb + 1.0), (px + 1.8, yb + hb + 1.0)])
    arrow(ax, (px + 1.8, yb + hb + 1.0), (px + 0.6, yt + h / 2 - 0.9))
    ax.text(84, yb + hb + 1.25, "added to the next pass's input", ha='right', va='bottom', fontsize=6.2)

    # (f) substeps
    ax = axes[5]
    yt = 9.6
    panel(ax, '(f) Substep targets: (c) with $K=5$ supervised passes, pass $k$ trained on the state $k/K$ through the step.', hs[5])
    xin, ls = injected_chain(ax, yt, h, 4, label=lambda i, n: f'L\n(pass {[1, 2, 4, 5][i]})')
    for i, b in enumerate(ls):
        k = [1, 2, 4, 5][i]
        lb = box(ax, b[0] - 2.5, 1.0, b[2] + 5, 4.2, f'predict, step\n$f={k}/5$; loss vs\nframe $t+{k}/5$' if k < 5
                 else 'predict, full\nstep; loss vs\nframe $t+1$', C['loss'], fs=6.0)
        arrow(ax, B(b), T(lb))
    fig.savefig(path)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--png', action='store_true')
    a = ap.parse_args()
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif'})
    for name, fn in (('pipeline', pipeline), ('decoders', decoders)):
        fig = fn(os.path.join(HERE, f'{name}.pdf'))
        if a.png:
            fig.savefig(os.path.join(HERE, f'{name}.png'), dpi=160)
        print('wrote', name)


if __name__ == '__main__':
    main()
