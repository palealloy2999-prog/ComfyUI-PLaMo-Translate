from pathlib import Path
import types
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from test_translation import spec as package_spec
ops = __import__(package_spec.name + ".plamo.safetensors.inference_ops", fromlist=["PLaMoRMSNorm"])


class InferenceOpsTests(unittest.TestCase):
    def test_norm_preserves_offset_dtype_and_reference_values(self):
        generator = torch.Generator().manual_seed(42)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for offset in (1.0, 0.2, 1 / 5 ** 1.5):
                x = torch.randn(2, 3, 128, generator=generator).to(dtype)
                weight = torch.nn.Parameter(torch.randn(128, generator=generator).to(dtype))
                norm = ops.PLaMoRMSNorm(types.SimpleNamespace(weight=weight, variance_epsilon=1e-6, offset=offset))
                normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
                expected = normalized.to(dtype) * (offset + weight)
                actual = norm(x)
                self.assertEqual(actual.dtype, dtype)
                torch.testing.assert_close(actual, expected, rtol=0.02 if dtype == torch.bfloat16 else 0.002, atol=0.002)

    @unittest.skipUnless(torch.cuda.is_available(), "NVFP4 requires CUDA")
    def test_kernel_failure_does_not_expand_weights(self):
        import comfy_kitchen as kitchen
        from comfy.quant_ops import QuantizedTensor
        from comfy import model_management

        device = torch.device("cuda")
        if not model_management.supports_nvfp4_compute(device):
            self.skipTest("Native NVFP4 unsupported")
        linear_type = ops.nvfp4_linear_type(torch.bfloat16, device)
        linear = linear_type(128, 32, bias=False, device=device)
        linear.layout_type = "TensorCoreNVFP4Layout"
        linear.quant_format = "nvfp4"
        weight = QuantizedTensor.from_float(torch.ones(32, 128, device=device, dtype=torch.bfloat16), linear.layout_type)
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        x = torch.ones(1, 1, 128, device=device, dtype=torch.bfloat16)
        with patch.object(kitchen, "scaled_mm_nvfp4", side_effect=RuntimeError("kernel unavailable")), patch.object(kitchen, "dequantize_nvfp4", side_effect=AssertionError("must not expand")) as expand:
            with self.assertRaisesRegex(RuntimeError, "kernel unavailable"):
                linear(x)
            expand.assert_not_called()


if __name__ == "__main__":
    unittest.main()
