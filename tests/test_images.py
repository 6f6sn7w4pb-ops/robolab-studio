"""Policy image resize-with-pad, compared with openpi's client function when an openpi checkout exists."""
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np

try:
    from PIL import Image  # noqa: F401
except ImportError as error:        # the NumPy-only CI job
    raise unittest.SkipTest('Pillow is not installed') from error

from robolab.images import RENDER_SIZE, content_box, resize_with_pad

OPENPI_IMAGE_TOOLS = Path(os.environ.get('OPENPI_ROOT', Path.home()/'VLA'/'openpi'))/(
    'packages/openpi-client/src/openpi_client/image_tools.py')


def openpi_image_tools():
    """openpi_client.image_tools loaded from its file (it needs NumPy and PIL only), or None."""
    if not OPENPI_IMAGE_TOOLS.is_file():
        return None
    spec = importlib.util.spec_from_file_location('openpi_client_image_tools', OPENPI_IMAGE_TOOLS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_images():
    rng = np.random.default_rng(20261130)
    width, height = RENDER_SIZE
    yield rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ramp = np.linspace(0, 255, width*height*3).reshape(height, width, 3).astype(np.uint8)
    yield ramp
    yield rng.integers(0, 256, (800, 1280, 3), dtype=np.uint8)


class ResizeWithPadTests(unittest.TestCase):
    def test_padding_rows_are_black_and_the_picture_fills_the_middle(self):
        white = np.full((RENDER_SIZE[1], RENDER_SIZE[0], 3), 255, np.uint8)
        out = resize_with_pad(white)
        u0, v0, u1, v1 = content_box(*RENDER_SIZE)
        self.assertEqual(out.shape, (224, 224, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.all(out[:v0] == 0) and np.all(out[v1:] == 0))
        self.assertTrue(np.all(out[v0:v1, u0:u1] == 255))

    def test_square_policy_images_pass_through(self):
        image = np.arange(224*224*3, dtype=np.uint8).reshape(224, 224, 3)
        self.assertIs(resize_with_pad(image), image)

    def test_byte_identical_to_openpi_client(self):
        tools = openpi_image_tools()
        if tools is None:
            self.skipTest('no openpi checkout (set OPENPI_ROOT)')
        for image in sample_images():
            with self.subTest(shape=image.shape):
                expected = tools.resize_with_pad(image, 224, 224)
                np.testing.assert_array_equal(resize_with_pad(image), expected)
                batch = tools.resize_with_pad(np.stack([image, image[::-1]]), 224, 224)
                np.testing.assert_array_equal(resize_with_pad(image[::-1]), batch[1])


if __name__ == '__main__':
    unittest.main()
