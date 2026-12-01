from scripts.model_dims import (activation_mib_per_token, dense_update_gib, lora_params,
                                max_full_rank, orthogonal_params, relative_load, relative_speed,
                                rough_peak_gib, total_params, weights_gib)


def test_totals_match_the_published_model_sizes():
    for model, billions in (('qwen3-4b', 4.02), ('qwen3-1.7b', 1.72), ('qwen3-0.6b', 0.60)):
        assert abs(total_params(model) / 1e9 - billions) < 0.01


def test_four_b_numbers_quoted_in_the_plan_doc():
    assert lora_params('qwen3-4b', 8) == 16_515_072
    assert orthogonal_params('qwen3-4b', 8) == 7_683_840
    assert abs(orthogonal_params('qwen3-4b', 16) / lora_params('qwen3-4b', 8) - 0.93) < 0.01
    assert abs(dense_update_gib('qwen3-4b') - 13.5) < 0.1


def test_multiplicative_rank_cap_is_the_hidden_size():
    assert [max_full_rank(m) for m in ('qwen3-4b', 'qwen3-1.7b', 'qwen3-0.6b')] == [2560, 2048, 1024]


def test_smaller_models_are_cheaper_but_not_in_proportion():
    speeds = [relative_speed(m) for m in ('qwen3-4b', 'qwen3-1.7b', 'qwen3-0.6b')]
    assert speeds[0] == 1.0 and speeds[0] > speeds[1] > speeds[2] > 0.3  # launches do not shrink
    loads = [relative_load(m) for m in ('qwen3-4b', 'qwen3-1.7b', 'qwen3-0.6b')]
    assert loads[0] == 1.0 and loads[0] > loads[1] > loads[2]
    assert abs(weights_gib('qwen3-4b') - 7.49) < 0.02


def test_logits_are_a_large_share_of_memory_at_every_size():
    """Vocabulary logits do not shrink with the model, so a 0.6B model's per-token
    memory is far above 0.6/4 of the 4B's."""
    small, big = activation_mib_per_token('qwen3-0.6b'), activation_mib_per_token('qwen3-4b')
    assert small > 0.4 * big


def test_memory_story_at_20_gib():
    assert rough_peak_gib('qwen3-4b', 320) < 20       # Symbol-QA-sized batch fits
    assert rough_peak_gib('qwen3-4b', 1200) < 20      # a typical Real-QA batch fits
    assert rough_peak_gib('qwen3-4b', 3072) > 20      # the worst case (8 x 384) does not
    assert rough_peak_gib('qwen3-1.7b', 3072) < 20    # the smaller model has headroom
