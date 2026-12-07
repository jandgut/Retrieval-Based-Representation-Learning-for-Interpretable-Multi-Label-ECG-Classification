from collections import Counter
import numpy as np


def defragment_prediction(pred_mask, min_region_length=15, max_zero_gap=7):
    """
    Merge contiguous non-zero segments allowing short class-0 gaps inside.
    Then apply majority voting to assign a single class to the region.
    """
    pred_mask = np.array(pred_mask)
    result = np.zeros_like(pred_mask)
    n = len(pred_mask)
    i = 0

    while i < n:
        if pred_mask[i] == 0:
            i += 1
            continue

        start = i
        end = i
        zero_count = 0

        while end < n:
            if pred_mask[end] == 0:
                zero_count += 1
                if zero_count > max_zero_gap:
                    break
            else:
                zero_count = 0

            end += 1

        actual_end = end - zero_count if zero_count > 0 else end
        region = pred_mask[start:actual_end]
        nonzero = region[region != 0]

        if len(nonzero) >= min_region_length:
            dominant_class = Counter(nonzero).most_common(1)[0][0]
            result[start:actual_end] = dominant_class

        i = end

    return result
