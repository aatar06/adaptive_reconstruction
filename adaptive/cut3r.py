"""Streaming adapter to the unmodified, pinned CUT3R source tree."""
import os
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from .assets import WEIGHT_SHA256, digest


def load_weights(root, checkpoint, device):
    source = Path(root).resolve() / "src"
    if not (source / "dust3r/model.py").is_file():
        raise FileNotFoundError(f"Missing CUT3R source in {source}. Run scripts/setup_cut3r.sh")
    sys.path.insert(0, str(source))
    from dust3r.model import load_model

    # Upstream uses torch.load with pickled configuration and eval. Reject other files.
    if digest(checkpoint) != WEIGHT_SHA256:
        raise ValueError("Unexpected SHA-256 for CUT3R 512 checkpoint")
    flag = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    prior = os.environ.get(flag)
    os.environ[flag] = "1"
    try:
        return load_model(str(checkpoint), device, verbose=False).eval()
    finally:
        if prior is None:
            os.environ.pop(flag)
        else:
            os.environ[flag] = prior


def commit(old, candidates, write):
    """Only global state is gated. Local pose memory receives every decoded view."""
    state, pose_memory = candidates
    return (state if write else old), pose_memory


def signed_rope(module, tokens, positions):
    """Torch equivalent of CUT3R kernels.cu, including pose token coordinates (-1,-1)."""
    d = tokens.shape[-1] // 2
    key = ("signed", d, tokens.device)
    if key not in module.cache:
        module.cache[key] = module.base ** (-torch.arange(0, d, 2, device=tokens.device).float() / d)
    angle = positions.float().unsqueeze(-1) * module.cache[key]
    angle = angle[:, None, ...]
    a, b = tokens.float().unflatten(-1, (2, d)).chunk(2, dim=-1)
    c, s = angle.cos(), angle.sin()
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1).flatten(-2).to(tokens.dtype)


class Cut3r:
    def __init__(self, root, checkpoint, device="cuda"):
        self.device = torch.device(device)
        self.net = load_weights(root, checkpoint, self.device)
        # The upstream Torch fallback passes the special position -1 to embedding().
        # Only replace that fallback. Native cuRoPE supports signed positions directly.
        for module in self.net.modules():
            if type(module).__name__ == "RoPE2D" and hasattr(module, "apply_rope1d"):
                module.forward = MethodType(signed_rope, module)
        from dust3r.utils.camera import pose_encoding_to_camera
        from dust3r.utils.image import load_images_for_eval
        self.decode, self.load = pose_encoding_to_camera, load_images_for_eval

    def image(self, path):
        view = self.load([str(path)], 512, verbose=False, crop=True)[0]
        image = view["img"].to(self.device)
        shape = torch.as_tensor(view["true_shape"], device=self.device)
        return image, shape

    @torch.inference_mode()
    def predict_iter(self, paths, gate):
        """Yield one pose per input. A None marker skips both the network and memory."""
        model = self.net
        masks = dict(img_mask=torch.ones(1, device=self.device, dtype=torch.bool),
                     reset=torch.zeros(1, device=self.device, dtype=torch.bool))
        views = []
        for path in paths:
            if path is None:
                yield None
                continue
            i = len(views)
            views.append(masks)
            image, shape = self.image(path)
            features, pos, _ = model._encode_image(image, shape)
            feat = features[-1]
            if i == 0:
                state, state_pos = model._init_state(feat, pos)
                mem = model.pose_retriever.mem.expand(1, -1, -1)
                initial, initial_mem = state.clone(), mem.clone()
            # Request both candidate states. Delay the decision until the pose is available.
            out, candidates = model._forward_decoder_step(
                views, i, feat, pos, shape, initial, initial_mem, state, state_pos, mem)
            pose = self.decode(out["camera_pose"].float())[0].cpu().double().numpy()
            depth = None
            if i == 0:
                z = out["pts3d_in_self_view"][0, ..., 2].float()
                depth = z[torch.isfinite(z) & (z > 0)].median().item()
            state, mem = commit(state, candidates, gate.accept(pose, depth))
            yield pose
