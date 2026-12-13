import unittest
from unittest.mock import patch

import torch
from zachvit import create_model, load_checkpoint, HZACHViTKlein

GEOMETRIC = ("hzachvit_poincare", "hzachvit_klein", "hzachvit_spherical")
MODELS = ("zachvit_linear", "zachvit_euclidean", *GEOMETRIC)


class ModelTests(unittest.TestCase):
    def test_default_model(self):
        from zachvit import ZACHViT
        model = create_model()
        self.assertIsInstance(model, ZACHViT)
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertEqual(model.num_classes, 2)
        self.assertIsInstance(create_model(model="ZACH-ViT"), ZACHViT)
        self.assertIsInstance(create_model(name="zachvit_linear"), ZACHViT)

    def test_geometry_selection(self):
        self.assertEqual(create_model(model="hZACH-ViT").geometry, "poincare")
        for geometry in ("Poincaré", "klein", "spherical"):
            key = geometry.lower().replace("é", "e")
            model = create_model(model="hZACH-ViT", geometry=geometry, curvature=0.1)
            self.assertIsInstance(model, type(create_model("hzachvit_" + key)))
            self.assertAlmostEqual(model.hyper_head.c.item(), 0.1)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            create_model(model="hZACH-ViT", geometry="unknown")
        with self.assertRaises(ValueError):
            create_model(geometry="klein")

    def test_default_cpu_even_if_cuda_available(self):
        with patch("torch.cuda.is_available", return_value=True):
            for name in MODELS:
                model = create_model(name)
                for tensor in [*model.parameters(), *model.buffers()]:
                    self.assertEqual(tensor.device.type, "cpu")

    def test_binary_and_multiclass(self):
        for name in MODELS:
            for classes in (2, 8):
                with self.subTest(name=name, classes=classes):
                    model = create_model(name, num_classes=classes)
                    images = torch.rand(2, 3, 224, 224)
                    logits = model(images)
                    self.assertEqual(logits.shape, (2, 1 if classes == 2 else classes))
                    self.assertTrue(torch.isfinite(logits).all())
                    logits.square().mean().backward()
                    for param in model.parameters():
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(torch.isfinite(param.grad).all())

    def test_parameter_counts(self):
        for name in MODELS:
            model = create_model(name, num_classes=8)
            size = sum(p.numel() for p in model.parameters())
            self.assertEqual(size, 248712 if name == "zachvit_linear" else 248705)

    def test_fixed_curvature(self):
        for name in GEOMETRIC:
            self.assertEqual(create_model(name).hyper_head.c.item(), 1.0)
            self.assertAlmostEqual(create_model(name, curvature=0.1).hyper_head.c.item(), 0.1)
        self.assertAlmostEqual(HZACHViTKlein(c=0.5).hyper_head.c.item(), 0.5)

    def test_learnable_curvature(self):
        for name in GEOMETRIC:
            model = create_model(name, curvature=0.1, learnable_curvature=True)
            head = model.hyper_head
            rep = torch.randn(3, 64) * 0.1
            head(rep).square().mean().backward()
            grad = head.log_c.grad
            self.assertTrue(torch.isfinite(grad))
            self.assertGreater(grad.abs().item(), 0)

    def test_invalid_curvature(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                create_model("hzachvit_poincare", curvature=value)
        with self.assertRaises(ValueError):
            create_model("hzachvit_klein", curvature=0.1, c=1)
        with self.assertRaises(ValueError):
            create_model("zachvit_linear", curvature=1)

    def test_unavailable_gpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            for name in MODELS:
                with self.assertRaisesRegex(RuntimeError, "CUDA device 0"):
                    create_model(name, gpu=0)

    def test_invalid_gpu(self):
        for gpu in (True, -1, 1.2, "0"):
            with self.assertRaises(ValueError):
                create_model("zachvit_linear", gpu=gpu)

    def test_gpu_index_selection(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=4), \
             patch.object(torch.nn.Module, "to", autospec=True) as move:
            for name in MODELS:
                model = create_model(name, gpu=3)
                move.assert_called_with(model, torch.device("cuda", 3))
            with self.assertRaises(RuntimeError):
                create_model("zachvit_linear", gpu=4)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA hardware")
    def test_cuda_forward(self):
        for name in MODELS:
            model = create_model(name, gpu=0)
            scores = model(torch.rand(1, 3, 224, 224, device="cuda:0"))
            self.assertEqual(scores.device, torch.device("cuda", 0))

    def test_checkpoint(self):
        original = create_model("hZACH-Poincare", curvature=0.1)
        model = create_model("hzachvit_poincare")
        load_checkpoint(model, {"state_dict": original.state_dict()})
        self.assertAlmostEqual(model.hyper_head.c.item(), 0.1)
        with self.assertRaises(RuntimeError):
            load_checkpoint(model, {})
