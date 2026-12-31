"""Adapter for SAM 2.1 video predictor at revision 2b90b9f."""
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import logging
import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor
from app.runtime import MODELS, checkpoint


@dataclass(frozen=True)
class Settings:
    model: str = "Small"
    size: int = 768
    cpu: bool = False


class Frames:
    """Lazy CPU tensors. SAM requests one image at a time in tracking order."""

    def __init__(self, read, order: range, size: int):
        self.read, self.order, self.size = read, order, size
        self.mean = torch.tensor([.485, .456, .406])[:, None, None]
        self.std = torch.tensor([.229, .224, .225])[:, None, None]

    def __getitem__(self, index: int) -> torch.Tensor:
        rgb = self.read(self.order[index])
        image = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        return tensor.div_(255).sub_(self.mean).div_(self.std)


def new_state(predictor, images: Frames, width: int, height: int) -> dict:
    # Equivalent to the predictor's init_state after loading, with our decoder
    # instead of a JPEG directory or whole-file decord buffer. No monkeypatches.
    # SAM consolidates the prompt masks immediately. Keep the rolling state
    # state on the predictor device so CPU reads cannot race async CUDA copies.
    return dict(images=images, num_frames=len(images.order), video_width=width,
                video_height=height, device=predictor.device, storage_device=predictor.device,
                offload_video_to_cpu=True, offload_state_to_cpu=False,
                point_inputs_per_obj={}, mask_inputs_per_obj={}, cached_features={},
                constants={}, obj_id_to_idx={}, obj_idx_to_id={}, obj_ids=[],
                output_dict_per_obj={}, temp_output_dict_per_obj={}, frames_tracked_per_obj={})


def trim_memory(state, index, model):
    """Keep the clicked reference plus the complete attention window for SAM 2.1."""
    horizon = max(model.max_obj_ptrs_in_encoder,
                  model.num_maskmem * model.memory_temporal_stride_for_eval)
    expired = index - horizon
    if expired > 0:
        for obj, outputs in state["output_dict_per_obj"].items():
            outputs["non_cond_frame_outputs"].pop(expired, None)
            state["frames_tracked_per_obj"][obj].pop(expired, None)


class Engine:
    def __init__(self):
        self.predictor = self.config = None
        self.device = "cpu"

    def release(self):
        self.predictor = self.config = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, config: Settings):
        if self.config == config:
            return
        self.release()
        self.device = "cuda" if torch.cuda.is_available() and not config.cpu else "cpu"
        if config.size not in (384, 512, 768, 1024):
            raise ValueError("Unsupported inference size")
        key = MODELS[config.model][0]
        self.predictor = build_sam2_video_predictor(
            f"configs/sam2.1/sam2.1_hiera_{key}.yaml", str(checkpoint(config.model)),
            device=self.device, apply_postprocessing=False,
            # Use SAM's stable-mask fallback and encode the actual clicked
            # selection. Local cleanup does not require the SAM CUDA extension.
            hydra_overrides_extra=[f"++model.image_size={config.size}",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
                "++model.binarize_mask_from_pts_for_mem_enc=true"])
        if config.size==384 and config.model=="Tiny" and self.device=="cuda":
            import os
            from app.runtime import HOME
            if os.getenv("MAGICLARP_TRT","1")=="1" and (HOME/"bench-trt-10.12/tiny384.plan").is_file():
                try:
                    from app.trt_adapter import LocalEncoder
                    self.predictor.image_encoder=LocalEncoder(self.predictor.image_encoder)
                except Exception:
                    logging.exception("TensorRT unavailable, keeping the PyTorch encoder")
        self.config = config

    def predict(self, config: Settings, read, dimensions: tuple[int, int],
                order: range, prompt: dict, seed=None):
        """Yield source-aligned scores with bounded memory until the next correction."""
        self.load(config)
        amp = self.device == "cuda" and torch.cuda.is_bf16_supported()
        stream = self._predict(read,dimensions,order,prompt,seed,amp)
        try:
            first, scores = next(stream)
            if amp and seed is None and (scores.max()<128 or scores.min()>=128):
                # Retry only the prompted frame. Subsequent tracking must use
                # the new prediction's memory, never the discarded state.
                stream.close()
                stream = self._predict(read,dimensions,order,prompt,seed,False)
                first, scores = next(stream)
            yield first, scores
            yield from stream
        finally:
            stream.close()

    def _predict(self, read, dimensions, order, prompt, seed, amp):
        model = self.predictor
        config = self.config
        frames = Frames(read, order, config.size)
        state = new_state(model, frames, *dimensions)
        points = prompt.get("points", [])
        box = prompt.get("box")
        # Never suspend an inference/autocast context across yields. The shared
        # worker may resume a different node (or CPU fallback) on this thread.
        def precision():
            return torch.autocast("cuda", dtype=amp if isinstance(amp,torch.dtype) else torch.bfloat16) if amp else nullcontext()
        with torch.inference_mode(), precision():
            if seed is not None:
                result = model.add_new_mask(state, 0, 1, seed > 127)
            elif box or any(p[2] for p in points):
                hook=None
                if points and prompt.get("rank") and "rgb" in prompt:
                    from app.mask_quality import choose_candidate
                    hook=model.sam_mask_decoder.register_forward_hook(
                        choose_candidate(prompt["rgb"],points,prompt.get("whole",False),prompt.get("part",False)))
                try:
                    result = model.add_new_points_or_box(
                        state, 0, 1, points=[p[:2] for p in points] or None,
                        labels=[p[2] for p in points] or None, box=box)
                finally:
                    if hook is not None:hook.remove()
                    prompt.pop("rgb",None)
            else:
                raise ValueError("Start with a positive point or a box.")
            outputs = [result] if len(order) == 1 else model.propagate_in_video(state, start_frame_idx=0)
            outputs = iter(outputs)
        while True:
            with torch.inference_mode(), precision():
                item = next(outputs, None)
                if item is None:
                    return
                index, _, logits = item
                trim_memory(state,index,model)
                if prompt.get("observe") is not None:
                    prompt["observe"](state,index)
                # Preserve confidence for adjustable thresholding. 128 means foreground.
                scores = (logits[0, 0].float().sigmoid() * 255).round().byte()
                result_scores = scores.cpu().numpy()
            yield order[index], result_scores

    def run(self, config: Settings, operation, report):
        try:
            return operation(config)
        except torch.cuda.OutOfMemoryError:
            if self.device == "cpu":
                raise
            logging.exception("GPU memory exhausted")
        self.release()
        report("GPU memory exhausted. Retrying on CPU.")
        return operation(Settings(config.model, config.size, True))
