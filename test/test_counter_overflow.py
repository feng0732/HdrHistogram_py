'''
Regression tests for narrow (16-bit and 32-bit) counter overflow.

Counters live in a ctypes array whose element type is selected by the
histogram `word_size`. ctypes silently wraps unsigned values on assignment,
so recording more samples than a counter can hold used to corrupt the
histogram: the bucket wrapped around while `total_count` kept growing, which
made percentiles collapse to zero and the mean drop below every observation.

The histogram now validates every counter update before mutating anything and
raises `OverflowError` when a counter would not fit, leaving the object in its
pre-operation state. These tests pin that behavior down for recording,
corrected recording, merging and encode/decode round trips.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
'''
import pytest

from ctypes import addressof
from ctypes import c_uint16
from ctypes import c_uint32
from ctypes import sizeof

from pyhdrh import add_array  # pylint: disable=no-name-in-module,import-error

from hdrh.histogram import HdrHistogram


LOWEST = 1
HIGHEST = 3_600_000_000
SIGNIFICANT = 3

WORD_SIZE_MAX = {
    2: (1 << 16) - 1,
    4: (1 << 32) - 1,
    # the V2 wire format only round-trips positive 63-bit zigzag values
    8: (1 << 62) - 1,
}


def histogram(word_size):
    return HdrHistogram(LOWEST, HIGHEST, SIGNIFICANT, word_size=word_size)


def counts_sum(hist):
    return sum(hist.get_count_at_index(index)
               for index in range(hist.counts_len))


def snapshot(hist):
    return {
        'total': hist.get_total_count(),
        'sum': counts_sum(hist),
        'min': hist.get_min_value(),
        'max': hist.get_max_value(),
        'mean': hist.get_mean_value(),
        'p50': hist.get_value_at_percentile(50.0),
        'p99': hist.get_value_at_percentile(99.0),
    }


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4])
def test_record_at_capacity_then_overflow(word_size):
    hist = histogram(word_size)
    limit = WORD_SIZE_MAX[word_size]
    assert hist.record_value(1000, limit)
    assert hist.get_count_at_value(1000) == limit
    assert hist.get_total_count() == limit
    before = snapshot(hist)

    with pytest.raises(OverflowError):
        hist.record_value(1000)

    # the failed operation must not have changed anything
    assert snapshot(hist) == before
    assert hist.get_total_count() == counts_sum(hist) == limit


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4])
def test_record_batch_overflow_is_atomic(word_size):
    hist = histogram(word_size)
    limit = WORD_SIZE_MAX[word_size]
    hist.record_value(1000, limit - 1)
    before = snapshot(hist)

    with pytest.raises(OverflowError):
        hist.record_value(1000, 2)

    assert snapshot(hist) == before
    assert hist.get_total_count() == counts_sum(hist)


@pytest.mark.basic
def test_record_16bit_seventy_thousand_samples():
    """The scenario from the bug report: 70000 identical samples overflow a
    16-bit counter, and must raise instead of corrupting the histogram."""
    hist = histogram(2)
    recorded = 0
    with pytest.raises(OverflowError):
        for _ in range(70000):
            hist.record_value(1000)
            recorded += 1

    # the histogram is left exactly at the counter capacity
    assert recorded == WORD_SIZE_MAX[2] == 65535
    assert hist.get_total_count() == 65535
    assert hist.get_count_at_value(1000) == 65535
    assert hist.get_total_count() == counts_sum(hist)
    assert hist.get_value_at_percentile(50.0) == 1000
    assert hist.get_max_value() == 1000
    assert hist.get_mean_value() == 1000


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4])
def test_record_corrected_value_overflow_is_atomic(word_size):
    hist = histogram(word_size)
    limit = WORD_SIZE_MAX[word_size]
    # 1000 is recorded and then 1000 - 100 = 900 for the corrected interval
    hist.record_value(900, limit)
    before = snapshot(hist)

    with pytest.raises(OverflowError):
        hist.record_corrected_value(1000, 100, limit)

    assert snapshot(hist) == before
    assert hist.get_total_count() == counts_sum(hist)


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4])
def test_add_overflow_is_atomic(word_size):
    limit = WORD_SIZE_MAX[word_size]
    dest = histogram(word_size)
    src = histogram(word_size)
    dest.record_value(1000, limit - 10)
    dest.record_value(2000, 3)
    src.record_value(1000, 11)
    src.record_value(3000, 1)
    before = snapshot(dest)

    with pytest.raises(OverflowError):
        dest.add(src)

    assert snapshot(dest) == before
    assert dest.get_total_count() == counts_sum(dest)


@pytest.mark.basic
def test_add_overflow_from_wide_counter_histogram():
    """A 64-bit source must not be able to silently wrap a 16-bit destination."""
    dest = histogram(2)
    src = histogram(8)
    dest.record_value(1000, 60000)
    src.record_value(1000, 60000)
    before = snapshot(dest)

    with pytest.raises(OverflowError):
        dest.add(src)

    assert snapshot(dest) == before


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4, 8])
def test_non_overflowing_values_match_64bit_statistics(word_size):
    reference = histogram(8)
    hist = histogram(word_size)
    values = [1, 1000, 1000, 2000, 3000, 250_000, 1_500_000_000]
    for value in values:
        reference.record_value(value)
        hist.record_value(value)

    assert hist.get_total_count() == reference.get_total_count() == len(values)
    assert hist.get_total_count() == counts_sum(hist)
    assert hist.get_min_value() == reference.get_min_value()
    assert hist.get_max_value() == reference.get_max_value()
    assert hist.get_mean_value() == reference.get_mean_value()
    assert hist.get_stddev() == reference.get_stddev()
    for percentile in (0, 50, 90, 99, 99.9, 100):
        assert hist.get_value_at_percentile(percentile) == \
            reference.get_value_at_percentile(percentile)


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4, 8])
def test_encode_decode_round_trip_preserves_sample_count(word_size):
    hist = histogram(word_size)
    hist.record_value(1000, WORD_SIZE_MAX[word_size])
    hist.record_value(1_000_000, 2)
    total = hist.get_total_count()

    decoded = HdrHistogram.decode(hist.encode())
    assert decoded.get_total_count() == total
    assert decoded.get_count_at_value(1000) == WORD_SIZE_MAX[word_size]
    assert decoded.get_count_at_value(1_000_000) == 2


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4, 8])
def test_add_to_self_preserves_total_and_sum(word_size):
    hist = histogram(word_size)
    hist.record_value(1000, 5)
    hist.record_value(2000, 7)
    hist.add(hist)
    assert hist.get_total_count() == 24
    assert hist.get_total_count() == counts_sum(hist)
    assert hist.get_count_at_value(1000) == 10
    assert hist.get_count_at_value(2000) == 14


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4])
def test_decode_and_add_overflow_is_atomic(word_size):
    limit = WORD_SIZE_MAX[word_size]
    source = histogram(word_size)
    source.record_value(1000, limit)
    blob = source.encode()

    dest = histogram(word_size)
    dest.record_value(1000, 1)
    before = snapshot(dest)

    with pytest.raises(OverflowError):
        dest.decode_and_add(blob)

    assert snapshot(dest) == before


@pytest.mark.basic
def test_encode_rejects_unrepresentable_counter():
    """The V2 zigzag format only carries positive 63-bit counters."""
    hist = histogram(8)
    hist.counts[1000] = 1 << 62
    hist.total_count = 1 << 62
    hist.max_value = 1000
    with pytest.raises(OverflowError):
        hist.encode()

    # the histogram itself is untouched by the failed encode
    assert hist.get_total_count() == 1 << 62
    assert hist.get_count_at_value(1000) == 1 << 62


@pytest.mark.basic
@pytest.mark.parametrize('word_size', [2, 4])
def test_add_array_enforces_caller_supplied_limit(word_size):
    """The optional limit must apply even when the word size is wider."""
    int_type = c_uint16 if word_size == 2 else c_uint32
    src = (int_type * 1)()
    dst = (int_type * 1)()
    src[0] = 5
    dst[0] = 5
    with pytest.raises(OverflowError):
        add_array(addressof(dst), addressof(src), 1, sizeof(int_type), 9)
    # destination untouched on failure
    assert dst[0] == 5

    # a limit high enough for the addition succeeds
    added = add_array(addressof(dst), addressof(src), 1, sizeof(int_type),
                      WORD_SIZE_MAX[word_size])
    assert added == 5
    assert dst[0] == 10


@pytest.mark.basic
def test_narrow_encoded_histogram_decodes_to_matching_total():
    """Encoding a 16-bit histogram at capacity then decoding must preserve the
    total, and the decoded total must equal the sum of the decoded counters."""
    hist = histogram(2)
    hist.record_value(1000, 65535)
    hist.record_value(5000, 17)

    decoded = HdrHistogram.decode(hist.encode())
    assert decoded.get_total_count() == hist.get_total_count()
    assert decoded.get_total_count() == counts_sum(decoded)
    assert decoded.get_count_at_value(1000) == 65535
