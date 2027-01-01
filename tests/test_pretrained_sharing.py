"""In-memory checks of the post-training folding rules. No pretrained files needed."""
import unittest

import torch

from scripts.check_pretrained_sharing import DEPTH, attention, forward, shared_layers, split_state


def dummy_model():
    """A small random state with the same names and routing shape."""
    g = torch.Generator().manual_seed(19)
    params = {"placeholder": torch.randn(128, generator=g) * .01}

    def linear(name, cin, cout):
        params[name + ".weight"] = torch.randn(cout, cin, generator=g) * .04
        params[name + ".bias"] = torch.zeros(cout)

    def norm(name):
        params[name + ".weight"] = torch.ones(128)
        params[name + ".bias"] = torch.zeros(128)

    linear("preprocess.linear_pre.0", 2, 256)
    linear("preprocess.linear_post", 256, 128)
    for i in range(DEPTH):
        prefix = f"blocks.{i}."
        norm(prefix + "ln_1")
        norm(prefix + "ln_2")
        linear(prefix + "mlp.linear_pre.0", 128, 128)
        linear(prefix + "mlp.linear_post", 128, 128)
        name = prefix + "Attn."
        params[name + "bias"] = torch.ones(1, 8, 1, 1)
        for key in ("x", "fx"):
            linear(name + "in_project_" + key, 128, 128)
        linear(name + "in_project_slice", 16, 64)
        linear(name + "proj_temperature.0", 16, 64)
        linear(name + "proj_temperature.2", 64, 1)
        for key in ("q", "k", "v"):
            params[name + "to_" + key + ".weight"] = torch.randn(16, 16, generator=g) * .04
        linear(name + "to_out.0", 128, 128)
    norm("blocks.7.ln_3")
    linear("blocks.7.mlp2", 128, 1)
    return split_state(params)


class PostTrainingSharingTests(unittest.TestCase):
    def test_static_attention_matches_explicit_irregular_mesh_equations(self):
        _, layers = dummy_model()
        p = layers[0]
        p["Attn.bias"] = torch.linspace(.2, 1.4, 8).reshape(1, 8, 1, 1)
        x = torch.randn(2, 7, 128)

        def project(t, key):
            prefix = "Attn." + key
            return t @ p[prefix + ".weight"].T + p.get(prefix + ".bias", 0)

        route, value = (project(x, name).view(2, 7, 8, 16).permute(0, 2, 1, 3)
                        for name in ("in_project_x", "in_project_fx"))
        slices = (project(route, "in_project_slice") / p["Attn.bias"].clamp(.01, 1)).softmax(-1)
        tokens = torch.einsum("bhnd,bhns->bhsd", value, slices)
        tokens = tokens / (slices.sum(2)[..., None] + 1e-5)
        q, k, v = (project(tokens, "to_" + key) for key in "qkv")
        similarities = (q @ k.transpose(-1, -2)) / 4
        pooled = similarities.softmax(-1) @ v
        points = torch.einsum("bhsd,bhns->bnhd", pooled, slices).reshape(2, 7, 128)
        expected = project(points, "to_out.0")
        torch.testing.assert_close(attention(x, p, projected=False, noisy=False), expected,
                                   rtol=1e-5, atol=1e-7)

    def test_means_use_cyclic_groups_not_neighbors(self):
        layers = [{"a": torch.tensor(float(i)), "b": torch.full((2, 2), 2. * i)} for i in range(8)]
        for k in (1, 2, 4, 8):
            first = shared_layers(layers, k, "first")
            means = shared_layers(layers, k, "mean")
            self.assertEqual(len(means), k)
            for i in range(k):
                self.assertIs(first[i], layers[i])
                self.assertEqual(means[i]["a"].item(), i + (8 - k) / 2)
                self.assertEqual(means[i]["b"][1, 1].item(), 2 * i + 8 - k)
        with self.assertRaises(ValueError):
            shared_layers(layers, 3, "mean")

    def test_outer_readout_and_cyclic_equivalence(self):
        outer, layers = dummy_model()
        self.assertEqual(len(outer), 9)
        self.assertIn("ln_3.weight", outer)
        self.assertIn("mlp2.weight", outer)
        self.assertNotIn("mlp2.weight", layers[7])
        x = torch.randn(2, 7, 2)
        with torch.random.fork_rng(devices=[]):
            for projected, noisy in [(False, False), (True, False), (True, True)]:
                for k in (1, 2, 4, 8):
                    reduced = shared_layers(layers, k, "first")
                    torch.random.default_generator.manual_seed(1001)
                    actual = forward(x, outer, reduced, projected, noisy)
                    torch.random.default_generator.manual_seed(1001)
                    explicit = forward(x, outer, reduced * (8 // k), projected, noisy)
                    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)

    def test_static_mode_does_not_consume_noise_or_projector(self):
        outer, layers = dummy_model()
        x = torch.randn(2, 7, 2)
        rng = torch.random.get_rng_state()
        expected = forward(x, outer, layers, False, False)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        for p in layers:
            p["Attn.proj_temperature.0.weight"].fill_(float("nan"))
        observed = forward(x, outer, layers, False, False)
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
