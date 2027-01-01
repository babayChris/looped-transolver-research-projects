import numpy as np
import pytest
from scipy.special import softmax
import torch

from scripts import compare_allocation_models as compare
from scripts import trace_allocation as trace


def test_fractional_credit_for_bfloat_ties():
    lp = np.array([[2, 2, 1, 1], [1, 2, 2, 2], [3, 2, 2, 1]])
    ties, credit = compare.tie_credit(lp, np.array([1, 0, 0]))
    np.testing.assert_array_equal(ties, [True, True, False])
    np.testing.assert_allclose(credit, [.5, 0, 1])


def test_measurement_masks_padding_and_carries_between_chunks():
    valid = torch.tensor([[True, False], [True, True]])
    a = torch.tensor([[[1., 0.], [200., 200.]], [[2., 2.], [1., 0.]]])
    states = [a * (1 + j) for j in range(1, 10)]
    result = trace.measures(a, states, valid).numpy()
    np.testing.assert_allclose(result[:, :, 0], np.arange(1, 10)[None, :] * np.array([[1], [3]]))
    np.testing.assert_allclose(result[:, :, 1], np.tile([[1], [3]], (1, 9)))
    np.testing.assert_allclose(result[:, :, 2], np.tile(1 / np.arange(1, 10), (2, 1)))
    assert np.isnan(result[:, :, 3]).all()
    np.testing.assert_allclose(result[:, :, 4], 1.)
    states[-1] = states[-2]
    last = trace.measures(a, states, valid)[:, -1]
    assert (last[:, [1, 2, 4]] == 0).all()


def test_rotations_average_probabilities_not_logits():
    s = np.array([[[10, 0, 0, 0]] + [[0, 2, 0, 0]] * 3], dtype=float)
    z = {"answer": np.array([1]), "rotated_logits": s, "logits": s[:, 0].copy()}
    out = compare.dense_readouts(z)
    assert out["once"][0, 1] == 0 and out["rotated"][0, 1] == 1
    assert out["rotated"][0, 0] == pytest.approx(-np.log(softmax(s, axis=2)[:, :, 1].mean()))
    z["logits"] += 1
    with pytest.raises(ValueError, match="Identity"):
        compare.dense_readouts(z)


def test_trace_alignment_and_label_guard():
    reference = dict(id=np.array(["a", "b"]), task=np.array(["t", "t"]),
                     bucket=np.array(["s", "s"]), answer=np.array([0, 1]))
    shuffled = {k: v[::-1].copy() for k, v in reference.items()}
    np.testing.assert_array_equal(compare.verify_rows(shuffled, reference), [1, 0])
    shuffled["answer"][0] = 2
    with pytest.raises(ValueError, match="answer"):
        compare.verify_rows(shuffled, reference)


def test_projection_cost():
    simple = dict(hidden_size=12, num_attention_heads=3, num_key_value_heads=1, head_dim=4,
                  intermediate_size=16, num_hidden_layers=2)
    expected = 2 * 2 * (2*12*12 + 2*12*4 + 3*12*16)
    assert compare.block_gflops(simple, 3)*1e9 == pytest.approx(3 * expected)
    recurrent = dict(simple, n_layers_in_recurrent_block=2, n_layers_in_prelude=1,
                     n_layers_in_coda=1)
    values = compare.block_gflops(recurrent, np.array([1, 2]))
    np.testing.assert_allclose(values*1e9, [2*expected+4*12**2, 3*expected+8*12**2])
