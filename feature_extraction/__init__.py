"""Cell feature extraction: annotated crops -> DinoBloom embeddings -> classifier.

Pipeline steps (each one is a CLI module, run with ``python -m``):

1. ``feature_extraction.idc_data``     list / download data from NCI IDC
2. ``feature_extraction.annotations``  parse consensus bounding boxes
3. ``feature_extraction.crops``        cut single-cell crops (local or streamed)
4. ``feature_extraction.embed``        DinoBloom embeddings per crop
5. ``feature_extraction.train``        cell type classifier on the embeddings
6. ``feature_extraction.predict``      per-cell probability vectors + features
"""
