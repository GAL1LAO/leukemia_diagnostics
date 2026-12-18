"""Manim scenes for the leukemia pipeline talk.

Style: black background, thin strokes, low fill, 3b1b palette.
Colour meaning is the same as on the slides:
  blue   = single cell (instance level)
  orange = patient / bag level
  green  = model output / what we measure
  yellow = the one thing to remember

Render:  manim -qm --fps 30 anim/scenes.py <SceneName>
"""

from manim import *
import numpy as np

config.background_color = "#000000"
BLUE_A, ORANGE_A, GREEN_A, YELLOW_A = "#58C4DD", "#F0AC5F", "#83C167", "#F7D96F"
GREY_TXT = "#8A8A8A"
GREY_DIM = "#3A3A3A"
FONT = "Helvetica"


def label(text, size=22, color=GREY_TXT):
    return Text(text, font=FONT, font_size=size, color=color)


def cell(radius=0.16, color=BLUE_A, opacity=0.3):
    body = Circle(radius=radius, stroke_color=color, stroke_width=2,
                  fill_color=color, fill_opacity=opacity * 0.6)
    nucleus = Circle(radius=radius * 0.5, stroke_width=0,
                     fill_color=color, fill_opacity=min(1.0, opacity * 2.2))
    nucleus.move_to(body.get_center() + np.array([radius * 0.15, -radius * 0.1, 0]))
    return VGroup(body, nucleus)


def vector_column(n=6, color=BLUE_A, seed=0, w=0.12, h=0.11):
    rng = np.random.default_rng(seed)
    boxes = VGroup(*[
        Rectangle(width=w, height=h, stroke_width=1, stroke_color=color,
                  fill_color=color, fill_opacity=float(rng.uniform(0.15, 0.85)))
        for _ in range(n)
    ]).arrange(DOWN, buff=0.02)
    return boxes


# ---------------------------------------------------------------- 1
class PipelineFlow(Scene):
    """Smear -> cells -> vectors -> bag -> diagnosis. Loops."""

    def construct(self):
        rng = np.random.default_rng(3)

        # stage headers
        xs = [-5.2, -2.6, 0.0, 2.6, 5.2]
        names = ["smear", "cells", "embeddings", "bag", "diagnosis"]
        heads = VGroup(*[label(n, 22).move_to([x, 2.6, 0]) for x, n in zip(xs, names)])

        smear = Ellipse(width=1.6, height=3.0, stroke_color=GREY_TXT, stroke_width=1.5,
                        fill_color=GREY_TXT, fill_opacity=0.12).move_to([xs[0], 0, 0])
        dots = VGroup(*[
            Dot(point=[xs[0] + rng.uniform(-0.55, 0.55), rng.uniform(-1.2, 1.2), 0],
                radius=0.035, color=BLUE_A, fill_opacity=0.7)
            for _ in range(45)
        ])

        ys = np.linspace(1.5, -1.5, 5)
        cells = VGroup(*[cell().move_to([xs[1], y, 0]) for y in ys])
        vecs = VGroup(*[vector_column(6, BLUE_A, seed=i).move_to([xs[2] - 0.6 + i * 0.3, 0, 0])
                        for i in range(5)])
        bag = RoundedRectangle(corner_radius=0.15, width=1.7, height=1.4,
                               stroke_color=ORANGE_A, stroke_width=2.5,
                               fill_color=ORANGE_A, fill_opacity=0.08).move_to([xs[3], 0, 0])
        bag_vecs = VGroup(*[vector_column(6, BLUE_A, seed=i, w=0.1, h=0.08) for i in range(5)])
        bag_vecs.arrange(RIGHT, buff=0.08).move_to(bag)
        bag_label = label("one patient", 18, ORANGE_A).next_to(bag, DOWN, buff=0.15)

        probs = [0.12, 0.78, 0.10]
        bars = VGroup()
        for i, (p, n) in enumerate(zip(probs, ["ALL", "AML", "CML"])):
            bar = Rectangle(width=0.32, height=max(0.05, p * 2.2), stroke_color=GREEN_A,
                            stroke_width=2, fill_color=GREEN_A, fill_opacity=0.35)
            bar.move_to([xs[4] - 0.5 + i * 0.5, -0.9 + bar.height / 2, 0])
            t = label(n, 16).next_to([xs[4] - 0.5 + i * 0.5, -0.9, 0], DOWN, buff=0.12)
            bars.add(VGroup(bar, t))

        arrows = VGroup(*[
            Arrow([xs[i] + 0.9, 0, 0], [xs[i + 1] - 0.9, 0, 0], buff=0, stroke_width=2,
                  color=GREY_DIM, max_tip_length_to_length_ratio=0.15)
            for i in range(4)
        ])

        self.add(heads)
        self.play(FadeIn(smear), FadeIn(dots), run_time=0.8)
        self.play(GrowArrow(arrows[0]), run_time=0.4)
        picks = VGroup(*[dots[i].copy() for i in range(5)])
        self.play(*[Transform(picks[i], cells[i]) for i in range(5)], run_time=1.1)
        self.play(GrowArrow(arrows[1]), run_time=0.4)
        self.play(*[ReplacementTransform(picks[i].copy(), vecs[i]) for i in range(5)], run_time=1.1)
        self.play(GrowArrow(arrows[2]), run_time=0.4)
        self.play(Create(bag), ReplacementTransform(vecs.copy(), bag_vecs), run_time=1.1)
        self.play(FadeIn(bag_label), run_time=0.3)
        self.play(GrowArrow(arrows[3]), run_time=0.4)
        self.play(*[GrowFromEdge(b[0], DOWN) for b in bars], *[FadeIn(b[1]) for b in bars],
                  run_time=0.9)
        self.wait(1.4)
        self.play(*[FadeOut(m) for m in [smear, dots, picks, vecs, bag, bag_vecs, bag_label,
                                          bars, arrows]], run_time=0.8)
        self.wait(0.2)


# ---------------------------------------------------------------- 2
class TilingDetection(Scene):
    """Tile the slide, drop empty and dense tiles, detect cells, drop bad crops."""

    def construct(self):
        rng = np.random.default_rng(7)
        n_col, n_row, s = 12, 7, 0.62
        x0 = -(n_col - 1) * s / 2
        y0 = (n_row - 1) * s / 2 - 0.2

        # smear thickness: dense core on the left, thin feathered edge in the middle
        def density(c, r):
            d = 1.0 - c / (n_col - 1)
            return d + rng.normal(0, 0.08) - 0.12 * abs(r - 3) / 3

        tiles = VGroup()
        kind = []
        for r in range(n_row):
            for c in range(n_col):
                d = density(c, r)
                k = "dense" if d > 0.62 else ("empty" if d < 0.2 else "mono")
                kind.append(k)
                fill = {"dense": 0.55, "mono": 0.18, "empty": 0.02}[k]
                sq = Square(side_length=s, stroke_width=0.8, stroke_color=GREY_DIM,
                            fill_color=GREY_TXT, fill_opacity=fill)
                sq.move_to([x0 + c * s, y0 - r * s, 0])
                tiles.add(sq)

        head = label("tile the slide  ·  keep the monolayer  ·  detect  ·  drop bad crops",
                     20).to_edge(UP, buff=0.35)
        self.add(head)
        self.play(LaggedStart(*[FadeIn(t) for t in tiles], lag_ratio=0.008), run_time=1.2)

        keep = [t for t, k in zip(tiles, kind) if k == "mono"]
        drop = [t for t, k in zip(tiles, kind) if k != "mono"]
        self.play(*[t.animate.set_fill(opacity=0.0).set_stroke(GREY_DIM, 0.4) for t in drop],
                  *[t.animate.set_stroke(BLUE_A, 1.6) for t in keep], run_time=1.0)

        dots, bad = VGroup(), VGroup()
        for t in keep:
            for _ in range(int(rng.integers(3, 6))):
                p = t.get_center() + np.array([rng.uniform(-0.24, 0.24), rng.uniform(-0.24, 0.24), 0])
                d = Dot(p, radius=0.045, color=BLUE_A)
                (bad if rng.random() < 0.14 else dots).add(d)
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in [*dots, *bad]], lag_ratio=0.01),
                  run_time=1.4)
        self.play(*[d.animate.set_color(GREY_DIM) for d in bad], run_time=0.6)

        legend = VGroup(
            VGroup(Square(0.2, stroke_color=BLUE_A, stroke_width=1.6), label("kept tile", 16)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.05, color=BLUE_A), label("cell", 16)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.05, color=GREY_DIM), label("failed quality", 16)).arrange(RIGHT, buff=0.12),
        ).arrange(RIGHT, buff=0.5).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(legend), run_time=0.4)
        self.wait(1.6)
        self.play(FadeOut(tiles), FadeOut(dots), FadeOut(bad), FadeOut(legend), run_time=0.7)
        self.wait(0.2)


# ---------------------------------------------------------------- 3
class FrozenEmbedding(Scene):
    """192 px crop -> 14 px patches -> transformer -> CLS token = 768 numbers."""

    def construct(self):
        crop = Square(side_length=2.4, stroke_color=GREY_TXT, stroke_width=1.5,
                      fill_color=GREY_TXT, fill_opacity=0.06).move_to([-4.6, 0, 0])
        c = cell(radius=0.85, opacity=0.35).move_to(crop)
        crop_lbl = label("crop, 192 px fixed", 18).next_to(crop, DOWN, buff=0.2)

        grid = VGroup(*[
            Square(side_length=2.4 / 6, stroke_width=0.8, stroke_color=BLUE_A, fill_opacity=0)
            .move_to(crop.get_corner(UL) + np.array([(i + 0.5) * 0.4, -(j + 0.5) * 0.4, 0]))
            for j in range(6) for i in range(6)
        ])

        tokens = VGroup(*[
            Square(side_length=0.22, stroke_width=1, stroke_color=BLUE_A,
                   fill_color=BLUE_A, fill_opacity=0.25) for _ in range(12)
        ]).arrange(RIGHT, buff=0.06)
        cls = Square(side_length=0.22, stroke_width=1.5, stroke_color=YELLOW_A,
                     fill_color=YELLOW_A, fill_opacity=0.5)
        row = VGroup(cls, tokens).arrange(RIGHT, buff=0.12).move_to([0.1, -1.5, 0])
        dotsrow = label("…", 22).next_to(row, RIGHT, buff=0.1)

        vit = RoundedRectangle(corner_radius=0.15, width=4.0, height=1.5, stroke_color=GREY_TXT,
                               stroke_width=1.5, fill_color=GREY_TXT, fill_opacity=0.05).move_to([0.3, 0.6, 0])
        vit_lbl = label("DinoBloom-B  (ViT, frozen)", 20, "#CFCFCF").move_to(vit)
        lines = VGroup(*[
            Line(row[1][i].get_top(), vit.get_bottom() + np.array([-1.5 + i * 0.27, 0, 0]),
                 stroke_width=0.8, stroke_color=GREY_DIM) for i in range(12)
        ])
        line_cls = Line(cls.get_top(), vit.get_bottom() + np.array([-1.8, 0, 0]),
                        stroke_width=1.2, stroke_color=YELLOW_A)

        out = vector_column(14, BLUE_A, seed=4, w=0.28, h=0.17).move_to([4.7, 0.3, 0])
        out_lbl = label("768 numbers", 18).next_to(out, DOWN, buff=0.2)
        arrow = Arrow(vit.get_right(), out.get_left(), buff=0.15, stroke_width=2, color=YELLOW_A,
                      max_tip_length_to_length_ratio=0.12)

        self.play(FadeIn(crop), FadeIn(c), FadeIn(crop_lbl), run_time=0.8)
        self.play(Create(grid), run_time=0.8)
        self.play(TransformFromCopy(grid[:12], tokens), FadeIn(cls), FadeIn(dotsrow), run_time=1.2)
        self.play(FadeIn(vit), FadeIn(vit_lbl), Create(lines), Create(line_cls), run_time=1.0)
        self.play(vit.animate.set_stroke(YELLOW_A, 2), run_time=0.4)
        self.play(GrowArrow(arrow), TransformFromCopy(cls, out), run_time=1.0)
        self.play(FadeIn(out_lbl), vit.animate.set_stroke(GREY_TXT, 1.5), run_time=0.4)
        self.wait(1.8)
        self.play(*[FadeOut(m) for m in [crop, c, crop_lbl, grid, tokens, cls, dotsrow, vit,
                                          vit_lbl, lines, line_cls, out, out_lbl, arrow]],
                  run_time=0.7)
        self.wait(0.2)


# ---------------------------------------------------------------- 4
class GatedAttention(Scene):
    """Gated ABMIL: score every cell, weighted average, classify the patient."""

    def construct(self):
        n = 9
        rng = np.random.default_rng(11)
        att = np.array([0.03, 0.05, 0.30, 0.04, 0.06, 0.22, 0.04, 0.18, 0.08])
        xs = np.linspace(-6.0, 1.6, n)
        lx = 2.5

        cells = VGroup(*[cell(radius=0.22, opacity=float(rng.uniform(0.2, 0.45))).move_to([x, -2.4, 0])
                         for x in xs])
        bag = SurroundingRectangle(cells, color=ORANGE_A, stroke_width=2, buff=0.18, corner_radius=0.12)
        bag_lbl = label("bag of one patient", 18, ORANGE_A).next_to(bag, DOWN, buff=0.12)

        hs = VGroup(*[vector_column(4, BLUE_A, seed=i, w=0.16, h=0.12).move_to([x, -1.2, 0])
                      for i, x in enumerate(xs)])
        h_lbl = label("hᵢ = ReLU(W xᵢ)", 18)
        h_lbl.move_to([lx, -1.2, 0], aligned_edge=LEFT)

        gate = VGroup(
            label("tanh(V hᵢ)", 18, "#CFCFCF"), label("⊙", 24, YELLOW_A), label("sigm(U hᵢ)", 18, "#CFCFCF")
        ).arrange(RIGHT, buff=0.2)
        gate.move_to([lx, -0.05, 0], aligned_edge=LEFT)
        gate_lbl = label("gated score per cell", 16).next_to(gate, DOWN, buff=0.1, aligned_edge=LEFT)

        bars = VGroup(*[
            Rectangle(width=0.32, height=max(0.04, a * 5.0), stroke_color=YELLOW_A, stroke_width=1.5,
                      fill_color=YELLOW_A, fill_opacity=0.35)
            .move_to([x, 0.75 + a * 2.5, 0]) for x, a in zip(xs, att)
        ])
        a_lbl = label("aᵢ  softmax, sums to 1", 18, YELLOW_A)
        a_lbl.move_to([lx, 1.3, 0], aligned_edge=LEFT)

        z = vector_column(4, ORANGE_A, seed=99, w=0.3, h=0.2).move_to([3.0, 2.6, 0])
        z_lbl = label("patient vector  z = Σ aᵢ hᵢ", 18, ORANGE_A).next_to(z, RIGHT, buff=0.25)

        self.play(FadeIn(cells), Create(bag), FadeIn(bag_lbl), run_time=0.9)
        self.play(*[TransformFromCopy(cells[i], hs[i]) for i in range(n)], FadeIn(h_lbl), run_time=1.1)
        self.play(FadeIn(gate), FadeIn(gate_lbl), run_time=0.6)
        self.play(*[GrowFromEdge(b, DOWN) for b in bars], FadeIn(a_lbl), run_time=1.1)
        hi = [2, 5, 7]
        self.play(*[cells[i].animate.scale(1.35) for i in hi],
                  *[hs[i].animate.set_stroke(YELLOW_A, 1.5) for i in hi], run_time=0.6)
        flying = [hs[i].copy() for i in hi]
        self.play(*[f.animate.move_to(z).set_opacity(0.0) for f in flying], FadeIn(z, shift=UP * 0.2),
                  FadeIn(z_lbl), run_time=1.1)
        self.remove(*flying)
        self.wait(1.6)
        self.play(*[cells[i].animate.scale(1 / 1.35) for i in hi], run_time=0.3)
        self.play(*[FadeOut(m) for m in list(self.mobjects)], run_time=0.7)
        self.wait(0.2)


# ---------------------------------------------------------------- 5
class CountsVsMorphology(Scene):
    """Split a bag into how many cells of each type (C) and how they look (M | C)."""

    def construct(self):
        rng = np.random.default_rng(5)
        shapes = ["circle", "square", "triangle"]
        names = ["blasts", "neutrophils", "lymphocytes"]
        counts = [9, 5, 3]

        def make(kind, size):
            if kind == "circle":
                m = Circle(radius=size)
            elif kind == "square":
                m = Square(side_length=size * 1.7)
            else:
                m = Triangle().scale(size * 1.15)
            return m.set_stroke(BLUE_A, 1.8).set_fill(BLUE_A, 0.25)

        items = VGroup()
        types = []
        for k, cnt in enumerate(counts):
            for _ in range(cnt):
                items.add(make(shapes[k], float(rng.uniform(0.12, 0.2))))
                types.append(k)
        order = rng.permutation(len(items))
        for j, i in enumerate(order):
            items[i].move_to([-4.2 + rng.uniform(-1.3, 1.3), rng.uniform(-1.3, 1.6), 0])
        bag = RoundedRectangle(corner_radius=0.2, width=3.4, height=3.6, stroke_color=ORANGE_A,
                               stroke_width=2.5).move_to([-4.2, 0.15, 0])
        bag_lbl = label("bag B", 22, ORANGE_A).next_to(bag, UP, buff=0.15)

        self.play(Create(bag), FadeIn(bag_lbl), LaggedStart(*[FadeIn(m) for m in items], lag_ratio=0.04),
                  run_time=1.2)

        # sort into columns by type
        col_x = [0.2, 1.6, 3.0]
        base = -2.1
        targets = []
        stacks = [0, 0, 0]
        for i, k in enumerate(types):
            targets.append(np.array([col_x[k], base + 0.34 * stacks[k], 0]))
            stacks[k] += 1
        self.play(*[items[i].animate.move_to(targets[i]) for i in range(len(items))], run_time=1.4)
        names_t = VGroup(*[label(n, 16).next_to([x, base - 0.25, 0], DOWN, buff=0.05)
                           for x, n in zip(col_x, names)])
        self.play(FadeIn(names_t), run_time=0.4)

        bars = VGroup(*[
            Rectangle(width=0.5, height=0.34 * c, stroke_color=GREEN_A, stroke_width=2,
                      fill_opacity=0).move_to([x, base - 0.17 + 0.17 * c, 0])
            for x, c in zip(col_x, counts)
        ])
        c_lbl = label("C : how many of each type", 22, GREEN_A).move_to([1.6, 3.1, 0])
        self.play(Create(bars), FadeIn(c_lbl), run_time=0.8)
        self.wait(0.5)

        # morphology: zoom into one type and let shapes differ
        box = SurroundingRectangle(VGroup(*[items[i] for i, k in enumerate(types) if k == 0]),
                                   color=YELLOW_A, stroke_width=2, buff=0.1)
        m_lbl = label("M | C : how cells of one type look", 22, YELLOW_A).move_to([1.6, 2.6, 0])
        self.play(Create(box), FadeIn(m_lbl), run_time=0.7)
        wob = [items[i] for i, k in enumerate(types) if k == 0]
        self.play(*[m.animate.scale(float(rng.uniform(0.7, 1.4))).set_fill(BLUE_A, float(rng.uniform(0.1, 0.6)))
                    for m in wob], run_time=0.8)
        eq = label("I(Y;B) = I(Y;C) + I(Y;M|C)", 24, "#FFFFFF").move_to([-4.2, -2.75, 0])
        self.play(FadeIn(eq), run_time=0.5)
        self.wait(1.8)
        self.play(*[FadeOut(m) for m in [items, bag, bag_lbl, names_t, bars, c_lbl, box, m_lbl, eq]],
                  run_time=0.7)
        self.wait(0.2)
