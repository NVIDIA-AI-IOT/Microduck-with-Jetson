# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse movement quantities supplied as tool arguments."""
import math
import re


_SMALL = dict(zip(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(),
    range(20)))
_TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10)))
_WORDS = '|'.join(_SMALL)
_NUMBER = (r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)|(?<![a-z])(?:(?:' + '|'.join(_TENS) +
           r')(?:[ -](?:' + '|'.join(list(_SMALL)[1:10]) + r'))?|' + _WORDS + ')')
_TIME_PATTERN = (r'(?P<value>' + _NUMBER + r')\s*'
                 r'(?P<unit>milliseconds?|msecs?|ms|seconds?|secs?|s|minutes?|mins?)')
_TIME = re.compile(_TIME_PATTERN, re.I)
_ANGLE_PATTERN = r'(?P<value>' + _NUMBER + r')\s*(?:degrees?|deg|°)'
_ANGLE = re.compile(_ANGLE_PATTERN, re.I)

_FACTORS = {'ms': .001, 'millisecond': .001, 'milliseconds': .001, 'msec': .001, 'msecs': .001,
            's': 1, 'sec': 1, 'secs': 1, 'second': 1, 'seconds': 1,
            'min': 60, 'mins': 60, 'minute': 60, 'minutes': 60}


def _number(text):
    try:
        return float(text)
    except ValueError:
        words = text.lower().replace('-', ' ').split()
        if len(words) == 1:
            if words[0] in _SMALL:
                return _SMALL[words[0]]
            if words[0] in _TENS:
                return _TENS[words[0]]
        if len(words) == 2 and words[0] in _TENS and words[1] in _SMALL and 0 < _SMALL[words[1]] < 10:
            return _TENS[words[0]] + _SMALL[words[1]]
        raise ValueError('Use a duration such as "3 seconds". Distance, angle, steps and speed are not durations.') from None


def duration_seconds(text):
    match = _TIME.fullmatch(text.strip()) if isinstance(text, str) and len(text) <= 80 else None
    if match is None:
        raise ValueError('Supply a positive duration with time units, such as "3 seconds"')
    seconds = _number(match['value']) * _FACTORS[match['unit'].lower()]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Duration must be finite and positive')
    return seconds


def turn_degrees(text):
    match = _ANGLE.fullmatch(text.strip()) if isinstance(text, str) and len(text) <= 80 else None
    if match is None:
        raise ValueError('Use an angle such as "30 degrees" or "30°"')
    degrees = _number(match['value'])
    if not 0 < degrees <= 180:
        raise ValueError('Specify a turn angle greater than zero and at most 180 degrees')
    return degrees
