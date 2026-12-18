---
marp: true
paginate: true
size: 16:9
style: |
  section {
    background: #000; color: #CFCFCF;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 22px;
    padding: 43px 58px 40px 58px;
    display: flex; flex-direction: column;
    justify-content: flex-start !important;
  }
  section::after { left: 58px; right: auto; bottom: 14px; color: #666; font-size: 13px; }
  h1, h2, h3 { font-family: Cambria, Caladea, Georgia, serif; font-weight: 400; color: #fff; margin: 0; }
  h1 { font-size: 40px; margin: 0 0 22px 0; }
  h2 { color: #8A8A8A; font-size: 28px; }
  strong, b { color: #fff; }
  em { color: #F7D96F; font-style: normal; }
  code { background: #161616; color: #EAEAEA; }
  pre { background: #0D0D0D !important; border: 1px solid #3A3A3A; border-radius: 10px; padding: 14px 18px; font-size: 16px; }
  pre code { background: transparent !important; color: #CFCFCF !important; }
  pre code * { color: #CFCFCF !important; }
  ul { margin: 0; padding-left: 1.1em; }
  li { margin: 6px 0; }

  .blue { color: #58C4DD; } .orange { color: #F0AC5F; }
  .green { color: #83C167; } .yellow { color: #F7D96F; }
  .muted { color: #8A8A8A; } .soft { color: #CFCFCF; }
  .note { font-size: 15px; color: #8A8A8A; }

  .tag { font-size: 14px; letter-spacing: .14em; text-transform: uppercase; color: #8A8A8A; margin-bottom: 6px; }

  table { border-collapse: collapse; width: 100%; font-size: 19px; }
  table, thead, tbody, tr, th, td { background: transparent !important; }
  section table, section table td, section table th { border: 0 !important; }
  section table td, section table th { border-bottom: 1px solid #333 !important; padding: 8px 12px; text-align: left; vertical-align: top; }
  th { color: #8A8A8A; font-weight: 400; font-size: 15px; letter-spacing: .06em; text-transform: uppercase; }

  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 36px; align-items: center; }
  .wide { display: grid; grid-template-columns: 3fr 2fr; gap: 28px; align-items: center; }
  .narrow { display: grid; grid-template-columns: 2fr 3fr; gap: 28px; align-items: center; }
  .three { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 22px; align-items: stretch; }
  .card { border: 1px solid #3A3A3A; border-radius: 10px; background: #0D0D0D; padding: 14px 22px; }
  .card h3 { font-size: 23px; margin-bottom: 8px; }
  .card p { margin: 4px 0; font-size: 19px; }
  .box  { border: 1px solid #83C167; border-radius: 8px; padding: 6px 16px; background: rgba(131,193,103,.10); margin-top: 14px; }
  .warn { border: 1px solid #F7D96F; border-radius: 8px; padding: 6px 16px; background: rgba(247,217,111,.08); margin-top: 14px; }
  .foot { position: absolute; left: 58px; right: 58px; bottom: 44px; }
  .foot.hl { color: #F7D96F; font-size: 18px; }
  .big { font-family: Cambria, Caladea, Georgia, serif; font-size: 46px; color: #fff; line-height: 1.1; }
  .eq { font-family: Cambria, Caladea, Georgia, serif; font-size: 30px; color: #fff; text-align: center; margin: 10px 0; }

  .paper { background: #fff; border-radius: 10px; padding: 10px 14px; display: table; }
  .paper img { display: block; }
  video { border-radius: 8px; display: block; }

  section.title { justify-content: center !important; }
  section.title h1 { font-size: 54px; margin: 0; }
  section.title .sub { font-size: 22px; color: #8A8A8A; margin-top: 18px; }
  section.title .names { font-size: 19px; margin-top: 64px; }
---

<!-- _class: title -->
<!-- _paginate: false -->

<div class="tag">Computational Methods in Single Cell Biology</div>

# From a bone marrow smear<br>to a diagnosis, and what the model sees

<div class="sub">End-to-End AI for Bone Marrow Smear-Based Leukemia Diagnostics · Helmholtz Munich (Marr Lab) · TUM · December 2026</div>
<div class="names">[Name] · [Name] · [Name] · [Name]</div>

<!--
Today we walk once through the whole project. Where the data comes from, how we get from a gigapixel slide to single cells, how we turn cells into numbers, how a patient-level model will use them, and the research question we want to write a paper about.
-->

---

<div class="tag">Overview</div>

# One slide, five steps

<video src="media/PipelineFlow.mp4" poster="media/PipelineFlow.png" autoplay loop muted width="900" style="margin: 0 auto;"></video>

<div class="cols" style="margin-top: 8px; font-size: 19px;">
<div>

<span class="blue">Blue</span> is one cell. <span class="orange">Orange</span> is one patient.

</div>
<div>

<span class="green">Green</span> is what we measured. <span class="yellow">Yellow</span> is the takeaway.

</div>
</div>

<!--
This is the whole pipeline. A smear holds hundreds of thousands of cells. We detect them, cut each one out, turn every cell into a vector with a frozen foundation model, and collect all vectors of one patient into a bag. A multiple instance learning model reads the bag and predicts the diagnosis. The colours stay the same for the rest of the talk.
-->

---

<div class="tag">Data</div>

# PedsLeukBM: 246 children, three diagnoses

<div class="wide">
<div>

- **246 whole slide images**, bone marrow smears, 40x, Pappenheim stain
- Diagnoses: **ALL 40 %, AML 40 %, CML 20 %**, plus age, sex, blood counts
- Cell labels exist for **114 patients**, in two expert ROIs per slide
- Zenodo has only a 2 patient sample. The full set is on NCI **Imaging Data Commons**
- Format is **DICOM**: images and annotations are separate files

</div>
<div>

<div class="paper"><img src="media/de_overview.png" width="440"></div>
<div class="note" style="margin-top:6px;">Patient A: glass slide photo, thumbnail, 64x level</div>

</div>
</div>

<div class="foot hl">The diagnosis is known for every slide. Cell labels only for half of them.</div>

<!--
The dataset is PedsLeukBM from Höfener and colleagues. 246 pediatric patients, scanned at 40x. Every slide has a diagnosis, but only 114 patients have expert cell labels, and only inside two small square regions per slide. That asymmetry shapes the whole project: the cell classifier can only learn from 114 patients, while a patient-level model needs no cell labels at all.
-->

---

<div class="tag">Data exploration</div>

# One slide is 186,257 × 446,170 pixels

<div class="paper"><img src="media/de_zoom.png" width="1100"></div>

<div class="cols" style="margin-top: 14px; font-size: 19px;">
<div>

- **5.4 GB** at full resolution, 0.11 µm per pixel
- A **pyramid**: every level is exactly 4x smaller
- Cells are only recognisable at the two finest levels

</div>
<div>

- Annotations hold **no pixels**, only rectangles in full resolution coordinates
- To draw them on a smaller level: divide by 4, 16, 64, 256
- The usable cells sit in the thin **monolayer**, not in the dark core

</div>
</div>

<!--
Before building anything we took one patient apart. A single slide is about 83 billion pixels. It is stored as a pyramid where each level is four times smaller. Annotations are vector shapes in full resolution coordinates, so they have to be rescaled for every level. And the dark areas on the thumbnail are not disease, they are thick smear where cells overlap. The cells you can actually read sit at the thin feathered edge.
-->

---

<div class="tag">Step 1 · Cell detection</div>

# Find every usable cell on the slide

<div class="narrow">
<div>

- **Tile** at 0.97 µm/px, 640 px tiles, 160 px overlap
- **Monolayer filter** drops empty and too dense tiles
- **Detector**: YOLO11n, fine-tuned on Höfener ROIs as one class `cell`. NCA as alternative
- **Quality CNN** marks bad crops, then a 192 px window per cell
- Pipeline: `wsi2sc`, wired into `develop`

</div>
<div>

<video src="media/TilingDetection.mp4" poster="media/TilingDetection.png" autoplay loop muted width="640"></video>

</div>
</div>

<div class="three" style="margin-top: 10px; font-size: 18px;">
<div class="card"><p class="muted">Patient A, one run</p><p><span class="green">233 of 4,200</span> tiles kept</p></div>
<div class="card"><p class="muted">detections</p><p><span class="green">33,916</span> cells, 29,196 pass quality</p></div>
<div class="card"><p class="muted">YOLO training split</p><p>90 / 22 slides, split by slide</p></div>
</div>

<!--
Detection runs in Tim's wsi2sc pipeline. The slide is read at about one micrometre per pixel and cut into overlapping tiles. A brightness filter keeps only monolayer tiles. On patient A that is 233 of 4,200 tiles, so about five percent of the slide. The detector finds cell centres and boxes, coordinates go back to full resolution, and a small quality network flags bad crops. On patient A this gave almost 34,000 cells, compared with a few hundred that were annotated. The YOLO model was fine-tuned on the Höfener ROIs, split by slide, and patient A was held out. Held-out detection metrics per ROI are computed with IoU against the consensus boxes. Note: the counts here come from an NCA run of the same pipeline.
-->

---

<div class="tag">Step 2 · Feature extraction</div>

# Every cell becomes 768 numbers

<div class="wide">
<div>

<video src="media/FrozenEmbedding.mp4" poster="media/FrozenEmbedding.png" autoplay loop muted width="680"></video>

</div>
<div>

- **Fixed 192 px window** (21 µm), not the box. Size separates myelocyte from metamyelocyte
- **DinoBloom-B**, a vision transformer trained without labels on about 380k blood and marrow cells
- Used **frozen**. We never train it
- Output: the CLS token, one vector per cell

</div>
</div>

<div class="foot hl">Frozen features plus a small model is what 18k labelled cells can support.</div>

<!--
Each cell is cut with a fixed window instead of its bounding box, because resizing a box would erase absolute cell size, and size is diagnostic. The crop goes through DinoBloom, a foundation model from the Marr lab trained by self-supervision on hematology images. We do not fine-tune it. It is a fixed function from an image to 768 numbers. With eighteen thousand labelled cells, training an image model is not realistic, but fitting a small model on good features is.
-->

---

<div class="tag">Step 2 · What the embedding knows</div>

# DinoBloom sorts cells like a hematologist, without labels

<div class="cols">
<div>

<div class="paper"><img src="media/emb_cells.png" width="500"></div>

</div>
<div>

- t-SNE of 18,413 cells, each drawn as its own crop
- Lineages form their own regions
- The neutrophil series comes out **in biological order** along one axis

<div class="paper" style="margin-top:10px;"><img src="media/emb_maturation.png" width="400"></div>
<div class="note">promyelocyte → segmented, Spearman ρ = 0.84</div>

</div>
</div>

<!--
Before any classifier, we checked whether the features carry biology. On the left every point of the projection is drawn as the actual cell, and you can walk from blasts to mature neutrophils. On the right we take the direction from promyelocyte to segmented neutrophil and project every neutrophil onto it. The five maturation stages land in the right order, with a Spearman correlation of 0.84. Nothing about this order was given to the model.
-->

---

<div class="tag">Step 2 · A warning</div>

# The embedding also knows which slide a cell came from

<div class="wide">
<div>

<div class="paper"><img src="media/fe_pca_patient.png" width="660"></div>

</div>
<div>

| PCA axis | between patients | between cell types |
|---|---|---|
| PC 1 | **84 %** | 82 % |
| PC 2 | 33 % | 30 % |

- Part of this is biology: an ALL slide is full of blasts
- Part is scanner, stain and handling
- Our reading: **both are entangled** and must be separated before we trust a patient model

</div>
</div>

<div class="foot hl">A model can learn the slide instead of the disease.</div>

<!--
The same features carry a strong patient signal. On the first principal axis, 84 percent of the variance lies between patients, slightly more than between cell types. Some of that is real, because patients differ in composition. Some of it is batch: scanner, stain, how long the smear dried. We cannot separate the two yet, and this is exactly the confound the paper idea at the end has to control. Per-patient centring is already implemented as one variant.
-->

---

<div class="tag">Step 2 · Cell type classifier</div>

# A linear model on frozen features, tested on unseen patients

<div class="narrow">
<div>

- Logistic regression, class weights balanced, C = 0.05
- **113 patients, 18,413 cells, 38 types**, split by patient
- 33 types scored. 5 are too rare and kept in the model

| | |
|---|---|
| balanced accuracy | <span class="green">**0.43**</span> |
| chance | 0.03 |
| accuracy | 0.70 |
| per slide, median | 0.51 (0.24 to 0.87) |

</div>
<div>

<div class="paper"><img src="media/clf_confusion.png" width="470"></div>
<div class="note">Errors sit next to the diagonal: neighbouring maturation stages</div>

</div>
</div>

<!--
On top of the features we fit a plain logistic regression and evaluate it only on patients it has never seen. We read balanced accuracy, because answering lymphocytic blast for every cell already gives thirty percent plain accuracy. Balanced accuracy is 0.43 against a chance level of 0.03 over 33 scored classes. Most errors are between neighbouring maturation stages, where human annotators disagree too. The spread across slides is large, from 0.24 to 0.87, which is the batch effect from the previous slide showing up again. For reference, Höfener report 0.75 top-1 accuracy with a fully fine-tuned ResNet on 33 classes, which is a different metric and setup.
-->

---

<div class="tag">Handover</div>

# One bag per patient, with a contract

<div class="cols">
<div>

```text
run_slide(level-0 slide, detector CSV)
        │
        ▼
{patient_id: CellFeatures}
  embeddings     (N, 768)   frozen DinoBloom
  probabilities  (N, 38)    cell type vector
  cell_ids, classes, provenance
```

- `CONTRACT.md` fixes shapes and invariants, checked on every bag
- `develop`: detection and feature extraction run as one call

</div>
<div>

<div class="card"><h3 class="yellow">Out of fold, or in sample?</h3>
<p>For annotated cells we pass the probabilities from the fold that <b>did not</b> see them.</p>
<p class="muted">Otherwise the MIL model inherits a classifier that has memorised its own training cells.</p></div>

<div class="card" style="margin-top:14px;"><h3 class="orange">Bag size today</h3>
<p>ROI cohort: about <b>160 cells</b> per patient (2 to 549).</p>
<p class="muted">Whole slide bags hold tens of thousands.</p></div>

</div>
</div>

<!--
Our part ends with a fixed interface. For every patient we hand over a matrix of embeddings and a matrix of cell type probabilities, one row per cell, plus provenance so every result can be traced back. One detail matters for correctness: for annotated cells we only pass out-of-fold probabilities. Otherwise the downstream model gets probabilities that look better than they are. On develop, detection and feature extraction now run as one call. Today the bags come from the ROI cohort, about 160 cells per patient. With our own detector, bags from the whole slide are the next step.
-->

---

<div class="tag">Step 3 · Patient model, next</div>

# Gated attention MIL: which cells matter for this patient

<div class="wide">
<div>

<video src="media/GatedAttention.mp4" poster="media/GatedAttention.png" autoplay loop muted width="680"></video>

</div>
<div style="font-size: 19px;">

- Project: 768 → 128, ReLU, dropout 0.25
- Score each cell with **tanh ⊙ sigmoid** gating
- Softmax over the bag gives weights aᵢ
- Weighted mean z, then 3 classes
- About **115k parameters**, Marr lab standard (SCEMILA)

</div>
</div>

<div class="warn" style="font-size: 18px;">Status: designed, <b>not yet implemented</b> in the repository. No MIL results yet.</div>

<!--
The patient model is gated attention-based MIL from Ilse and colleagues, the same family the Marr lab used in SCEMILA. Each cell vector is projected to 128 dimensions. Two small branches, a tanh and a sigmoid, are multiplied to give each cell a score. A softmax turns the scores into weights that sum to one, and the patient vector is the weighted mean. A last linear layer predicts ALL, AML or CML. To be clear, this is the design. It is not in the repository yet, so there are no MIL numbers in this talk.
-->

---

<div class="tag">Step 3 · Evaluation plan</div>

# Beat the simple baselines, on the same folds

| Model | Input | Why |
|---|---|---|
| Mean pooling + logistic regression | average embedding | lower bound |
| <span class="green">Differential count</span> + gradient boosting | mean probability vector | what Höfener do, F1 0.90 |
| **Gated ABMIL** | all cell embeddings | main model |

<div class="cols" style="margin-top: 16px; font-size: 19px;">
<div>

- 5 fold stratified CV on patients, **repeated 5 times**
- Balanced accuracy, macro F1, bootstrap CI
- Label permutation must fall to chance

</div>
<div>

- At n ≈ 100, CV error bars are about **±10 %**
- ALL vs AML vs CML is easy: expect a ceiling near 0.9
- The interesting question is not the score

</div>
</div>

<div class="foot hl">If counts alone reach 0.9, what is attention adding?</div>

<!--
A MIL score alone means little. We compare against two baselines on identical folds. Mean pooling is the lower bound. The differential count baseline averages our cell type probabilities per patient, which is essentially the Höfener approach that reaches an F1 of 0.90. With about a hundred patients, cross-validation error bars are around ten percent, so we repeat the CV and report confidence intervals. And because the three diagnoses are easy to separate, all models will likely land near 0.9. That leads directly to the research question.
-->

---

<div class="tag">Outlook · Paper</div>

# What do hematology MIL models actually see?

<div class="wide">
<div>

<video src="media/CountsVsMorphology.mp4" poster="media/CountsVsMorphology.png" autoplay loop muted width="680"></video>

</div>
<div>

- A hematologist reads a smear twice: **how many** cells of each type, and **how** they look
- MIL sees both at once. Attention does not say which one it uses
- Chain rule of mutual information:

<div class="eq">I(Y;B) = I(Y;C) + I(Y;M|C)</div>

<span class="green">C</span> counts · <span class="yellow">M | C</span> morphology beyond counts

</div>
</div>

<div class="foot hl">Our pipeline already delivers C and M for every patient.</div>

<!--
This is the proposal from Michi in the Marr lab. In his B-ALL data, a MIL model separates a genotype that humans cannot see, but attention is spread out and the doctors find nothing special in the top cells. So the question is: is the signal in the composition, how many cells of each type, or in how cells of one type look? The chain rule of mutual information splits the information in the bag exactly into these two parts. Our pipeline already produces both: the probability vectors give the counts, the embeddings give the morphology.
-->

---

<div class="tag">Outlook · How to measure it</div>

# Two models, one difference in log-loss

<div class="cols">
<div>

<div class="eq" style="font-size: 26px;">Δ = mean<sub>j</sub> [ ℓ<sub>A</sub>(j) − ℓ<sub>B</sub>(j) ]</div>

- **Model A**: counts only. Must be the strongest we can build
- **Model B**: full MIL on embeddings
- Δ out of fold estimates I(Y; M | C)
- Per cell type: **add-one** and **leave-one-out**
- **Swap test**: replace one cell type with cells from another patient, similar stain

</div>
<div>

<div class="card"><h3 class="orange">Open points we raised</h3>
<p>1. I(Y;B) is bounded by what DinoBloom keeps. A data property, or a model property?</p>
<p>2. Why condition on C and not look at I(Y;M) directly?</p>
<p>3. Counts come from a classifier trained on morphology. Does Model A leak morphology?</p></div>

<div class="box" style="font-size: 18px;">"Mostly counting" is also a publishable answer, if measured rigorously.</div>

</div>
</div>

<!--
Conditional mutual information can be written as a difference of conditional entropies, and the best achievable log-loss of a model estimates that entropy. So we train a counts-only model and a full MIL model and compare their out-of-fold log-loss per patient. The estimate is conservative only if the counts model is at least as well fitted as the full model, which is why Model A has to be strong. The same trick per cell type tells us where the signal sits. On the right are three points we sent back to Michi. The third one is the most important for us: our counts come from a classifier that was itself trained on morphology, so a fine-grained count may already contain appearance.
-->

---

<div class="tag">Next steps</div>

# Where we go from here

| | What | Status |
|---|---|---|
| 1 | Detection + feature extraction as one call | <span class="green">on develop</span> |
| 2 | Diagnosis labels joined to bags, gated ABMIL with baselines | next |
| 3 | Whole slide bags with our detector, all 246 patients | next |
| 4 | Batch effect: per patient centring, stain matched donors | started |
| 5 | Counts vs morphology: Model A, Model B, Δ with CI | paper |

<div class="foot hl">From replicating a hematologist to measuring what the model uses.</div>

<!--
Detection and feature extraction already run together on develop. Next we join the diagnosis labels to the bags and train gated ABMIL against the two baselines. Then whole slide bags, which also unlock all 246 patients, because MIL needs no cell labels. In parallel we control the batch effect. And on top of that we build the counts versus morphology framework for the paper.
-->

---

<div class="tag">Sources</div>

# References

<div style="font-size: 17px;">

- Höfener H. et al. From data to diagnosis: a large, comprehensive bone marrow dataset and AI methods for childhood leukemia prediction. arXiv 2509.15895 (2025)
- Koch V. et al. DinoBloom: a foundation model for generalizable cell embeddings in hematology. MICCAI 2024, arXiv 2404.05022
- Ilse M., Tomczak J., Welling M. Attention-based deep multiple instance learning. ICML 2018, arXiv 1802.04712
- Hehr M. et al. Explainable AI identifies diagnostic cells of genetic AML subtypes. PLOS Digital Health 2(3): e0000187 (2023)
- Kalkhof J. et al. Med-NCA: robust and lightweight segmentation with neural cellular automata. IPMI 2023, arXiv 2302.03473
- Deutges M. et al. HemAutomaton (NCA cell detection across whole slides). medRxiv preprint
- Kockwelp et al. 2024, as cited in the project proposal: CBFB::MYH11 predicted from marrow eosinophils
- Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. NeuroImage (2018)
- Ultralytics YOLO11. `wsi2sc` pipeline (T. Knupfer), repository `GAL1LAO/leukemia_diagnostics`, branch `develop`

</div>

<div class="note" style="margin-top: 14px;">Figures: project notebooks <code>01_data_exploration</code>, <code>02_cell_feature_extraction</code>, <code>02b_embedding_space</code>, <code>03_cell_classifier</code>. Animations: own work (Manim).</div>
