"""Policy images framed the way the lab's RealSense D455 reaches openpi.

The D455 colour stream is 1280 x 800 (16:10). openpi's client keeps the aspect ratio, resizes it to
224 x 140 and pads 42 black rows above and below to get 224 x 224
(``openpi_client.image_tools.resize_with_pad``, PIL bilinear). Simulated lab cameras render 16:10 at
RENDER_SIZE and go through the same arithmetic, so a model sees the same framing in simulation and on
the robot. 640 x 400 and 1280 x 800 both resize to exactly 224 x 140.

``resize_with_pad`` reproduces openpi_client's function (Apache-2.0, Physical Intelligence) step for
step; tests compare the two byte for byte when an openpi checkout is available. PIL is imported
lazily, so the intrinsics helpers need NumPy only.
"""
import math

import numpy as np

POLICY_SIZE = 224
RENDER_SIZE = (640, 400)               # width, height: 16:10 like the D455 colour stream
PROFILE_D455 = 'd455_16x10_resize_with_pad_224'


def padded_geometry(width, height, out_height=POLICY_SIZE, out_width=POLICY_SIZE):
    """(resized_width, resized_height, pad_x, pad_y) exactly as openpi_client computes them."""
    ratio = max(width/out_width, height/out_height)
    resized_height = int(height/ratio)
    resized_width = int(width/ratio)
    pad_height = max(0, int((out_height-resized_height)/2))
    pad_width = max(0, int((out_width-resized_width)/2))
    return resized_width, resized_height, pad_width, pad_height


def resize_with_pad(image, out_height=POLICY_SIZE, out_width=POLICY_SIZE):
    """One H x W x 3 uint8 image -> out_height x out_width, aspect kept, zero padding (PIL bilinear)."""
    from PIL import Image

    image = np.asarray(image)
    if image.shape[:2] == (out_height, out_width):
        return image
    pil = Image.fromarray(image)
    width, height = pil.size
    resized_width, resized_height, pad_width, pad_height = padded_geometry(width, height, out_height, out_width)
    resized = pil.resize((resized_width, resized_height), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (out_width, out_height), 0)
    canvas.paste(resized, (pad_width, pad_height))
    return np.asarray(canvas)


def render_intrinsics(fovy_deg, width, height):
    """Pinhole K of a MuJoCo camera rendered at width x height; pixel centres at integer coordinates."""
    focal = (height/2)/math.tan(math.radians(fovy_deg)/2)
    return np.array([[focal, 0., (width-1)/2], [0., focal, (height-1)/2], [0., 0., 1.]])


def padded_intrinsics(fovy_deg, width, height, out_height=POLICY_SIZE, out_width=POLICY_SIZE):
    """K of the padded policy image made from a width x height render (same pixel-centre convention).

    PIL maps the input image's extent onto the resized extent, so a pixel coordinate u becomes
    (u + 0.5) * scale - 0.5, then shifts by the padding.
    """
    resized_width, resized_height, pad_width, pad_height = padded_geometry(width, height, out_height, out_width)
    sx, sy = resized_width/width, resized_height/height
    k = render_intrinsics(fovy_deg, width, height)
    return np.array([[k[0, 0]*sx, 0., (k[0, 2]+.5)*sx-.5+pad_width],
                     [0., k[1, 1]*sy, (k[1, 2]+.5)*sy-.5+pad_height],
                     [0., 0., 1.]])


def content_box(width, height, out_height=POLICY_SIZE, out_width=POLICY_SIZE):
    """(u0, v0, u1, v1): the pixels of the padded image that carry the camera picture (end exclusive)."""
    resized_width, resized_height, pad_width, pad_height = padded_geometry(width, height, out_height, out_width)
    return pad_width, pad_height, pad_width+resized_width, pad_height+resized_height
