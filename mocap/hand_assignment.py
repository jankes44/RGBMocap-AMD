"""One-to-one, handedness-aware assignments for AMD hand observations."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(boxes, confidence, classes, wrists, actor):
    boxes = np.asarray(boxes).reshape(-1, 4)
    confidence = np.asarray(confidence)
    classes = np.asarray(classes)
    span = max(float(actor[3]-actor[1]), 40.)
    count = len(boxes)
    # Missing observations are preferable to confidently mirroring the other
    # hand. Two dummy columns allow either or both sides to remain unobserved.
    cost = np.full((2, count+2), .10)
    for side in range(2):
        for j, box in enumerate(boxes):
            center = np.linalg.norm((box[:2]+box[2:])/2-wrists[side, :2])/span
            outside = np.linalg.norm(np.maximum(np.maximum(
                box[:2]-wrists[side, :2], wrists[side, :2]-box[2:]), 0))/span
            cost[side, j] = (.35*center + .5*outside + .18*(classes[j] != side)
                             - .10*confidence[j]) if center < .22 and wrists[side, 2] >= .1 else 10.
    result = np.zeros((2, 4), np.float32)
    valid = np.zeros(2, bool)
    scores = np.zeros(2, np.float32)
    rows, cols = linear_sum_assignment(cost)
    for side, j in zip(rows, cols):
        if j < count and cost[side, j] < .10:
            result[side], valid[side], scores[side] = boxes[j], True, confidence[j]
    for side in range(2):
        if not valid[side]:
            radius = max(span*.055, 12.)
            result[side] = [*(wrists[side, :2]-radius), *(wrists[side, :2]+radius)]
    return result, valid, scores
