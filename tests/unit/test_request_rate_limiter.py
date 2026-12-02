import pytest

from experiments.scheduler import RequestRateLimiter


def test_request_rate_limiter_enforces_provider_and_model_limits():
    current_time = [0.0]
    delays = []

    def sleep(delay):
        delays.append(delay)
        current_time[0] += delay

    limiter = RequestRateLimiter(
        provider_rpm_limits={"test": 2},
        model_rpm_limits={"test/model-a": 1},
        clock=lambda: current_time[0],
        sleep=sleep,
    )
    limiter.acquire("TEST", "model-a")
    limiter.acquire("test", "model-b")
    limiter.acquire("test", "model-a")

    assert delays == [60.0]


def test_request_rate_limiter_rejects_non_positive_limits():
    with pytest.raises(ValueError, match="must be positive"):
        RequestRateLimiter(provider_rpm_limits={"test": 0})


def test_request_rate_limiter_does_not_delay_unconfigured_providers():
    delays = []
    limiter = RequestRateLimiter(sleep=delays.append)

    limiter.acquire("test", "model")

    assert delays == []
