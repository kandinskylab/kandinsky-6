"""Reproducible native Pro benchmark; one worker per otherwise idle H100.

Example: CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_dicache.py
         --mode baseline --repeats 2 --output outputs/dicache_pro_20261117
Run modes baseline, 0.1, 0.2, 0.4 on identical GPUs. Timed regions exclude
model loading, serialization, and video encoding. Quality is evaluated offline.
"""
import argparse
import copy
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from dataclasses import asdict

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from kandinsky.pipeline.config import load_config
from kandinsky.pipeline.factory import _build_pipeline, bind_checkpoint_paths
from kandinsky.core.algo.mux import mux_video_audio


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--mode', default='baseline')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/dicache_pro_20261117')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--prompt', default='A golden retriever runs along a sunny beach, waves crashing, cinematic footage. <AUDCAP> Ocean waves crash and the dog splashes through shallow water. <ENDAUDCAP>')
    args = parser.parse_args()
    out = args.output.resolve() / args.mode
    out.mkdir(parents=True, exist_ok=True)
    os.environ['KANDINSKY_PROFILE_DIR'] = str(out / 'profiles')
    os.environ['KANDINSKY_LOG_DIR'] = str(out / 'logs')
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    cfg = load_config(ROOT / 'kandinsky/configs/devices/h100-dicache.yaml')
    cfg = cfg.model_copy(update={
        'cache': cfg.cache.model_copy(update={'mode': 'none'}),
        'profile': cfg.profile.model_copy(update={'mode': 'time_mem_module'})})
    if args.checkpoint_dir is not None:
        from kandinsky.runtime.weights import _snapshot_ready
        snapshot = args.checkpoint_dir.resolve()
        if not _snapshot_ready(snapshot):
            raise ValueError(f'Incomplete Pro checkpoint: {snapshot}')
        cfg = cfg.model_copy(update={
            'paths': cfg.paths.model_copy(update={k: str(snapshot / v) for k, v in cfg.paths.model_dump().items() if v is not None}),
            'audio_vae': cfg.audio_vae.model_copy(update={'tod_vae_ckpt': str(snapshot / cfg.audio_vae.tod_vae_ckpt)}),
            'vocoder': cfg.vocoder.model_copy(update={'ckpt': str(snapshot / cfg.vocoder.ckpt)})})
    report = dict(mode=args.mode, settings=cfg.model_dump(mode='json'), prompt=args.prompt,
                  seed=args.seed, runs=[], environment=dict(
                      gpu=torch.cuda.get_device_name(), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                      torch=torch.__version__, cuda=torch.version.cuda,
                      model_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                      dicache_reference='fdbe20b669c9174bbed5ec994de073fd881c8010'),
                  checkpoint_paths=bind_checkpoint_paths(cfg).paths.model_dump())

    def save():
        temp = out / 'results.json.tmp'
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(out / 'results.json')

    save()
    print('BUILD', args.mode, flush=True)
    start = time.perf_counter()
    pipe = _build_pipeline(cfg, 'cuda', 'flash_attention_3')
    report['loading_s'] = time.perf_counter() - start
    print('LOADED', report['loading_s'], flush=True)
    # Warm all kernels with actual sequence lengths; short schedule saves runtime.
    with torch.inference_mode():
        warm = pipe(text=args.prompt, seed=args.seed, num_steps=2, save_path=None, show_progress=True)
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    report['warmup'] = dict(steps=2, profile=asdict(pipe.profile.report))
    save()

    pipeline_module = importlib.import_module('kandinsky.pipeline.pipeline')
    original_loop = pipeline_module.denoise_loop
    capture = {}

    def timed_loop(*a, **kw):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        result = original_loop(*a, **kw)
        torch.cuda.synchronize()
        capture['denoise_s'] = time.perf_counter() - begin
        capture['latents'] = result
        return result

    pipeline_module.denoise_loop = timed_loop
    try:
        for repeat in range(args.repeats):
            pipe.set_cache(None if args.mode == 'baseline' else 'dicache',
                           **({} if args.mode == 'baseline' else dict(thresh=float(args.mode))))
            report['effective_cache'] = dict(
                mode=pipe.dit.mode,
                parameters=None if pipe.dit._di is None else pipe.dit._di.config.model_dump())
            capture.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                result = pipe(text=args.prompt, seed=args.seed, save_path=None, show_progress=True)
            torch.cuda.synchronize()
            row = dict(repeat=repeat, wall_s=time.perf_counter() - start,
                       denoise_s=capture['denoise_s'], profile=asdict(pipe.profile.report),
                       cache_stats=copy.deepcopy(pipe.dit.last_generation_stats))
            report['runs'].append(row)
            save()
            print('MEASURED', json.dumps(row), flush=True)
            frames = result.frames.cpu()
            bundle = capture.pop('latents')
            torch.save(dict(frames=frames, video_latents=bundle.video.cpu(),
                            audio_latents=bundle.audio.cpu()), out / f'run_{repeat}.pt')
            np.save(out / f'audio_{repeat}.npy', result.audio[0])
            if repeat == 0:
                mux_video_audio(frames[0], result.audio, out / 'output.mp4')
            del result, frames, bundle
            print('SAVED', repeat, flush=True)
    finally:
        pipeline_module.denoise_loop = original_loop
    print('COMPLETE', args.mode, flush=True)


if __name__ == '__main__':
    main()
