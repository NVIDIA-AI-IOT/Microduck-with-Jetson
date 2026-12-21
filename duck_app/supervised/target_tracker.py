# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Follow a Cosmos-grounded image patch between semantic observations."""
import math
import time

import cv2
import numpy as np

from ..perception.approach_geometry import box_iou


class TargetTracker:
    def __init__(self, image, box):
        frame = cv2.imread(str(image))
        self.template = None
        self.hue = None
        self.confirmed_at = time.monotonic()
        self.box = box
        if frame is not None:
            h, w = frame.shape[:2]
            left, top, right, bottom = box
            patch = frame[round(top*h):round(bottom*h), round(left*w):round(right*w)]
            if min(patch.shape[:2]) >= 8 and max(cv2.meanStdDev(patch)[1].flat) >= 5:
                self.template = patch
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                saturated = hsv[:, :, 1] >= 80
                hues = hsv[:, :, 0][saturated]
                if hues.size:
                    hue = int(np.bincount(hues, minlength=180).argmax())
                    if np.count_nonzero(self._color_mask(hsv, hue)) >= .60 * saturated.size:
                        self.hue = hue
                        # Only use color when it isolates the anchored object from its surroundings.
                        seed = self._color_box(frame)
                        if seed is not None:
                            if box_iou((left, top, right, bottom), seed) >= .5:
                                self.box = seed
                                return
                        self.hue = None

    @staticmethod
    def _color_mask(hsv, hue):
        delta = np.abs(hsv[:, :, 0].astype(np.int16) - hue)
        return ((np.minimum(delta, 180 - delta) <= 8) & (hsv[:, :, 1] >= 80)).astype(np.uint8)

    def _color_box(self, frame):
        height, width = frame.shape[:2]
        left, top, right, bottom = self.box
        bw, bh = (right - left) * width, (bottom - top) * height
        mx, my = max(24., bw), max(24., bh)
        x0, y0 = max(0, int(left * width - mx)), max(0, int(top * height - my))
        x1, y1 = min(width, math.ceil(right * width + mx)), min(height, math.ceil(bottom * height + my))
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        mask = self._color_mask(hsv, self.hue)
        _, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        matches = []
        for x, y, w, h, area in components[1:].tolist():
            if (not .55 * bw <= w <= 1.8 * bw or not .55 * bh <= h <= 1.8 * bh
                    or area < .45 * w * h):
                continue
            # A crop boundary can truncate a component even while the object is fully on screen.
            if ((x == 0 and x0 > 0) or (y == 0 and y0 > 0) or (x+w == x1-x0 and x1 < width)
                    or (y+h == y1-y0 and y1 < height)):
                return None
            matches.append(((x0+x)/width, (y0+y)/height, (x0+x+w)/width, (y0+y+h)/height))
        return matches[0] if len(matches) == 1 else None

    def locate(self, image):
        """Return a unique nearby appearance match, keeping the original template fixed."""
        if self.template is None or time.monotonic() - self.confirmed_at > 8:
            return None
        frame = cv2.imread(str(image))
        if frame is None:
            return None
        if self.hue is not None:
            box = self._color_box(frame)
            if box is not None:
                self.box = box
            return box
        h, w = frame.shape[:2]
        left, top, right, bottom = self.box
        bw, bh = (right-left)*w, (bottom-top)*h
        mx, my = max(24, bw), max(24, bh)
        x, y = max(0, int(left*w-mx)), max(0, int(top*h-my))
        crop = frame[y:math.ceil(bottom*h+my), x:math.ceil(right*w+mx)]
        candidates = []
        for scale in (.82, 1., 1.22):
            tw, th = round(bw*scale), round(bh*scale)
            if min(tw, th) < 8 or tw > crop.shape[1] or th > crop.shape[0]:
                continue
            patch = cv2.resize(self.template, (tw, th))
            scores = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            # Adjacent offsets belong to the same peak. A distinct equally good
            # copy elsewhere in the search window makes the identity ambiguous.
            scores[max(0, py-th//2):py+th//2+1, max(0, px-tw//2):px+tw//2+1] = -1
            second = cv2.minMaxLoc(scores)[1]
            candidates.append((score, second, px+x, py+y, tw, th))
        if not candidates:
            return None
        score, second, x, y, tw, th = max(candidates)
        if score < .78 or score-second < .07:
            return None
        self.box = (x/w, y/h, (x+tw)/w, (y+th)/h)
        return self.box
