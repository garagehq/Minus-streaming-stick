"""d1-omni-600M decision model on the RK3588's own NPU — a drop-in for VLMManager.

Liquid's d1-omni-600M, fine-tuned on Minus's frames to answer two questions about a TV
frame in one forward pass, with no generated tokens:

  - "Is this TV frame an advertisement?"                (yes / no)
  - "What state is this TV screen in?"                  (PLAYING / PAUSED / DIALOG / MENU / SCREENSAVER)

It runs on the Rock 5B+'s NPU core 2 (OCR uses core 0, ASR core 1), so the box needs no
Axera card. Three RKNN graphs (fp16): the vision encoder, then one small trunk + decision
head per question, which read the vision encoder's output.

Same interface as `vlm.VLMManager` (load_model / is_ready / detect_ad / query_image /
release), so `vlm_worker` can run either engine: MINUS_DECIDER=d1.

Preprocessing matches d1's own for a square frame: squash to SIZE x SIZE (bilinear), scale
to [-1, 1], cut into 16x16 patches in (row, column, channel) order.
"""

import logging
import os
import threading
import time

import numpy as np

from config import D1_MODEL_DIR, D1_INPUT_SIZE

logger = logging.getLogger(__name__)

SCREEN_CLASSES = ["PLAYING", "PAUSED", "DIALOG", "MENU", "SCREENSAVER"]


def patches(image, size):
    """PIL image -> (1, (size/16)^2, 768) float32, d1's patch layout."""
    from PIL import Image
    x = np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
    x = (x - 127.5) / 127.5
    g = size // 16
    return x.reshape(g, 16, g, 16, 3).transpose(0, 2, 1, 3, 4).reshape(1, g * g, 16 * 16 * 3)


def softmax(z):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    e = np.exp(z - z.max())
    return e / e.sum()


class D1Manager:
    """d1-omni on the RK3588 NPU, with VLMManager's interface."""

    AD_THRESHOLD = float(os.environ.get("MINUS_D1_AD_THRESHOLD", "0.5"))
    NPU_CORE = os.environ.get("MINUS_D1_NPU_CORE", "NPU_CORE_2")
    GRAPHS = ("vision_fp16.rknn", "decide_ad_fp16.rknn", "decide_screen_fp16.rknn")

    def __init__(self, model_dir=None, size=None):
        self.model_dir = model_dir or D1_MODEL_DIR
        self.size = int(size or D1_INPUT_SIZE)
        self.is_ready = False
        self._lock = threading.Lock()
        self.vision = self.ad = self.screen = None

    def load_model(self):
        try:
            from rknnlite.api import RKNNLite
            mask = getattr(RKNNLite, self.NPU_CORE)
            graphs = []
            for name in self.GRAPHS:
                path = os.path.join(self.model_dir, name)
                r = RKNNLite(verbose=False)
                if r.load_rknn(path) != 0 or r.init_runtime(core_mask=mask) != 0:
                    logger.error(f"[d1] failed to load {path}")
                    return False
                graphs.append(r)
            self.vision, self.ad, self.screen = graphs
            self.is_ready = True
            logger.info(f"[d1] loaded {self.model_dir} ({self.size}x{self.size}, {self.NPU_CORE})")
            return True
        except Exception as e:
            logger.error(f"[d1] load failed: {e}")
            return False

    def _prefix(self, image_path):
        from PIL import Image
        with Image.open(image_path) as im:
            pix = patches(im, self.size)
        return self.vision.inference(inputs=[pix])[0].astype(np.float32)

    def detect_ad(self, image_path):
        """(is_ad, response_text, elapsed, confidence) — same contract as VLMManager.detect_ad."""
        if not self.is_ready:
            return False, "d1 not ready", 0, 0.0
        if not os.path.exists(image_path):
            return False, f"Image not found: {image_path}", 0, 0.0
        with self._lock:
            t0 = time.time()
            try:
                z = self.ad.inference(inputs=[self._prefix(image_path)])[0]
                p_yes = float(softmax(z)[1])                 # head order: (no, yes)
                is_ad = p_yes > self.AD_THRESHOLD
                confidence = p_yes if is_ad else 1.0 - p_yes
                return is_ad, f"{'Yes' if is_ad else 'No'} (p={p_yes:.4f})", time.time() - t0, confidence
            except Exception as e:
                logger.error(f"[d1] inference error: {e}")
                return False, str(e), time.time() - t0, 0.0

    def query_image(self, image_path, prompt, max_new_tokens=8):
        """(class_name, elapsed) for the screen-state question; prompt/max_new_tokens kept for API
        compatibility (d1 has a fixed screen question)."""
        if not self.is_ready:
            return "d1 not ready", 0.0
        if not os.path.exists(image_path):
            return f"Image not found: {image_path}", 0.0
        with self._lock:
            t0 = time.time()
            try:
                p = softmax(self.screen.inference(inputs=[self._prefix(image_path)])[0])
                return SCREEN_CLASSES[int(p.argmax())], time.time() - t0
            except Exception as e:
                logger.error(f"[d1] screen query error: {e}")
                return str(e), time.time() - t0

    def release(self):
        for g in (self.vision, self.ad, self.screen):
            try:
                if g is not None:
                    g.release()
            except Exception:
                pass
        self.vision = self.ad = self.screen = None
        self.is_ready = False
