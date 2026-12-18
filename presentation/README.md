# Presentation: from smear to diagnosis

Marp deck in the black minimal style, animations made with Manim.

```
slides.md        Marp source, speaker notes as HTML comments
media/           figures from the project notebooks, mp4 animations, poster frames
anim/scenes.py   Manim source of the five animations
```

## View and export

```bash
npm i -g @marp-team/marp-cli
marp slides.md --html --allow-local-files -o slides.html     # videos play only here
marp slides.md --html --allow-local-files --pdf              # PDF shows poster frames
```

`--html` is required, otherwise layout divs and videos are missing. In VS Code
(Marp extension) tick "Enable HTML" in the settings.

## Re-render an animation

```bash
pip install manim
manim -qm --fps 30 anim/scenes.py PipelineFlow      # or TilingDetection, FrozenEmbedding,
                                                    # GatedAttention, CountsVsMorphology
cp media/videos/scenes/720p30/PipelineFlow.mp4 media/
ffmpeg -y -sseof -1.3 -i media/PipelineFlow.mp4 -frames:v 1 media/PipelineFlow.png
```

Posters are taken 1.3 s before the end, because each loop fades to black.

## Colours

Blue = one cell, orange = one patient (bag), green = what we measured,
yellow = the takeaway. Same in slides and animations.

## Before presenting

- Fill in the team names on the title slide.
- Gated ABMIL is shown as design only. Replace slide 11 and 12 once results exist.
- Detection numbers on slide 5 come from one wsi2sc run on patient A (NCA detector).
  Add held-out YOLO metrics per ROI if available.
