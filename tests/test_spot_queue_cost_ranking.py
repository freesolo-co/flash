"""The Spot queue picks the offer that finishes the job for the least money, not the cheapest hour."""

from types import SimpleNamespace

from flash.providers.nebius import jobs, queue
from flash.providers.nebius.prices import Offer


def _offers():
    return [
        Offer("H100", 1, 0.90, "eu-north1"),
        Offer("H200", 1, 0.80, "eu-north1"),
        Offer("RTX Pro 6000", 1, 0.79, "uk-south2"),
    ]


def test_without_a_cost_model_the_cheapest_hour_wins():
    best = min(_offers(), key=lambda offer: queue._offer_key(offer, None))
    assert best.gpu == "RTX Pro 6000"


def test_a_faster_card_at_a_higher_hourly_price_wins_on_job_cost():
    seconds = {"H100": 100.0, "H200": 100.0, "RTX Pro 6000": 300.0}

    def cost_of(offer):
        return offer.hourly_usd * offer.count * seconds[offer.gpu] / 3600

    offers = [Offer("H100", 1, 0.90, "eu-north1"), Offer("RTX Pro 6000", 1, 0.79, "uk-south2")]
    assert min(offers, key=lambda o: queue._offer_key(o, cost_of)).gpu == "H100"


def test_unpriceable_offers_rank_after_priced_ones_and_errors_fall_back():
    def cost_of(offer):
        if offer.gpu == "RTX Pro 6000":
            raise RuntimeError("no step-time model")
        return 1.0 if offer.gpu == "H100" else None

    keys = {o.gpu: queue._offer_key(o, cost_of) for o in _offers()}
    assert keys["H100"][0] == 0
    assert keys["H200"][0] == keys["RTX Pro 6000"][0] == 1  # fall back to $/hr
    assert min(_offers(), key=lambda o: queue._offer_key(o, cost_of)).gpu == "H100"


def _spec(algorithm, train, model="Qwen/Qwen3.5-9B"):
    return SimpleNamespace(
        model=model, algorithm=algorithm, train=train, thinking=False, model_revision=""
    )


def test_real_cost_model_prefers_h200_over_a_cheaper_hour_rtx_pro_6000():
    for algorithm, train in (
        ("sft", {"batch_size": 8, "max_context_tokens": 4096}),
        ("grpo", {"prompts_per_step": 16, "group_size": 8, "max_completion_tokens": 1024}),
    ):
        cost_of = jobs._offer_cost(_spec(algorithm, train))
        assert cost_of is not None
        best = min(_offers(), key=lambda o: queue._offer_key(o, cost_of))
        assert best.gpu == "H200", algorithm
        assert cost_of(Offer("RTX Pro 6000", 1, 0.79, "uk-south2")) > cost_of(
            Offer("H100", 1, 0.90, "eu-north1")
        )


def test_custom_runs_have_no_cost_model():
    assert jobs._offer_cost(_spec("custom", {})) is None
