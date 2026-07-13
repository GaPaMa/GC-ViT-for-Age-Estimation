import random

import numpy as np

from age_estimation.face_region_replace import FaceRegionReplacer


def test_arr_accepts_list_region_range():
    image = np.full((64, 64, 3), 127, dtype=np.uint8)
    augmenter = FaceRegionReplacer(p=1.0, use_donor_prob=0.0, num_regions=[1, 2])
    output, label = augmenter(image, 42.0, rng=random.Random(0))
    assert output.shape == image.shape
    assert label == 42.0
