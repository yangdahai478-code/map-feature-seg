"""Thin wrapper around Meta's Segment Anything Model (SAM)."""

import numpy as np


class SAMSegmenter:
    def __init__(self, model_type="vit_b", checkpoint_path=None, device=None):
        import torch
        from segment_anything import sam_model_registry, SamPredictor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if checkpoint_path is None:
            _defaults = {
                "vit_b": "sam_vit_b_01ec64.pth",
                "vit_l": "sam_vit_l_0b3195.pth",
                "vit_h": "sam_vit_h_4b8939.pth",
            }
            checkpoint_path = _defaults.get(model_type, f"sam_{model_type}.pth")

        sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        sam.to(device)
        self.predictor = SamPredictor(sam)
        self.device = device
        self._image_set = False

    def set_image(self, image: np.ndarray):
        """image: (H, W, 3) uint8 RGB array"""
        self.predictor.set_image(image)
        self._image_set = True

    @property
    def is_ready(self):
        return self._image_set

    def predict(self, points, labels, prefer_small=True):
        """
        points: list of (x, y) pixel coords
        labels: list of 1 (foreground) / 0 (background)
        prefer_small: when True and only one foreground point with no
            background points, pick the smallest mask above a score
            threshold rather than the highest-score (often oversized) mask.
        Returns: (best_mask, best_score, all_masks, all_scores)
        """
        if not self._image_set:
            raise RuntimeError("Call set_image() before predict()")

        pts = np.array(points, dtype=np.float32)
        lbl = np.array(labels, dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=pts,
            point_labels=lbl,
            multimask_output=True,
        )

        n_fg = int((lbl == 1).sum())
        n_bg = int((lbl == 0).sum())
        single_click = (n_fg == 1 and n_bg == 0)

        if prefer_small and single_click and len(masks) > 1:
            min_score_threshold = 0.5
            areas = [int(m.sum()) for m in masks]
            candidates = [
                (i, areas[i]) for i in range(len(masks))
                if scores[i] >= min_score_threshold
            ]
            if candidates:
                best = min(candidates, key=lambda x: x[1])[0]
            else:
                best = int(np.argmax(scores))
        else:
            best = int(np.argmax(scores))

        return masks[best], float(scores[best]), masks, scores
