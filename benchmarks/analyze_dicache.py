"""Compare saved, uncompressed DiCache outputs against the baseline."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import lpips


def latent_error(a, b):
    delta = a.float() - b.float()
    return dict(relative_l2=float(delta.norm() / b.float().norm().clamp_min(1e-8)),
                rmse=float(delta.square().mean().sqrt()))


def audio_error(a, b):
    import librosa
    a, b = a.astype(np.float64) / 32768, b.astype(np.float64) / 32768
    delta = a - b
    mel = lambda x: librosa.power_to_db(librosa.feature.melspectrogram(
        y=x, sr=44100, n_fft=2048, hop_length=512, n_mels=80, fmin=20, fmax=20000),
        ref=1., top_db=None)
    return dict(snr_db=float(10 * np.log10(max(np.mean(b*b), 1e-15) / max(np.mean(delta*delta), 1e-15))),
                correlation=float(np.corrcoef(a, b)[0, 1]),
                log_mel_mae_db=float(np.abs(mel(a) - mel(b)).mean()))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    root = args.root
    torch.set_num_threads(8)
    baseline_report = json.loads((root / 'baseline/results.json').read_text())
    reference = torch.load(root / 'baseline/run_0.pt', map_location='cpu', weights_only=True)
    reference_audio = np.load(root / 'baseline/audio_0.npy')
    metric = lpips.LPIPS(net='alex', verbose=False).eval()
    base_frames = reference['frames'][0].permute(1, 2, 3, 0).numpy()
    sampled = np.unique(np.linspace(0, len(base_frames)-1, 16, dtype=int))
    mean_base = statistics.mean(r['wall_s'] for r in baseline_report['runs'])
    mean_base_dn = statistics.mean(r['denoise_s'] for r in baseline_report['runs'])
    rows, details, sheets = [], {}, [('baseline', base_frames)]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/'results.json').exists():
            continue
        report = json.loads((folder/'results.json').read_text())
        runs = report['runs']
        if not runs or not (folder/'run_0.pt').exists():
            continue
        gpu = report['environment']['physical_gpu']
        paired_root = root / f'paired_gpu{gpu}' / 'baseline'
        paired_path = paired_root / 'results.json'
        paired = json.loads(paired_path.read_text()) if paired_path.exists() else None
        paired_runs = [] if paired is None else paired['runs']
        ref = reference
        ref_audio = reference_audio
        if paired_runs and (paired_root/'run_0.pt').exists():
            ref = torch.load(paired_root/'run_0.pt', map_location='cpu', weights_only=True)
            ref_audio = np.load(paired_root/'audio_0.npy')
        ref_frames = ref['frames'][0].permute(1, 2, 3, 0).numpy()
        data = torch.load(folder/'run_0.pt', map_location='cpu', weights_only=True)
        frames = data['frames'][0].permute(1, 2, 3, 0).numpy()
        delta = frames.astype(np.float32) - ref_frames.astype(np.float32)
        mse = float(np.square(delta).mean())
        ssim = statistics.mean(structural_similarity(a, b, channel_axis=2, data_range=255)
                               for a, b in zip(frames, ref_frames, strict=True))
        perceptual = []
        with torch.inference_mode():
            for i in sampled:
                a = torch.from_numpy(frames[i].copy()).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
                b = torch.from_numpy(ref_frames[i].copy()).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
                perceptual.append(float(metric(a, b)))
        walls = [r['wall_s'] for r in runs]
        denoises = [r['denoise_s'] for r in runs]
        cache = runs[0]['cache_stats']
        row = dict(mode=folder.name, n=len(runs), wall_mean_s=statistics.mean(walls),
                   wall_min_s=min(walls), wall_max_s=max(walls),
                   denoise_mean_s=statistics.mean(denoises), speedup=mean_base/statistics.mean(walls),
                   denoise_speedup=mean_base_dn/statistics.mean(denoises),
                   peak_allocated_gib=max(r['profile']['total_peak_allocated_mem'] for r in runs)/2**30,
                   dit_peak_allocated_gib=max(r['profile']['modules']['dit']['peak_allocated_mem'] for r in runs)/2**30,
                   computed_forwards=100 if cache is None else cache['computed_forwards'],
                   skipped_forwards=0 if cache is None else cache['skipped_forwards'],
                   psnr_db=None if mse == 0 else 10*math.log10(255**2/mse),
                   ssim=ssim, lpips_alex_16=statistics.mean(perceptual))
        row.update({f'video_latent_{k}':v for k,v in latent_error(data['video_latents'],ref['video_latents']).items()})
        row.update({f'audio_latent_{k}':v for k,v in latent_error(data['audio_latents'],ref['audio_latents']).items()})
        row.update({f'audio_{k}':v for k,v in audio_error(np.load(folder/'audio_0.npy'),ref_audio).items()})
        paired_mean = statistics.mean(r['wall_s'] for r in paired_runs) if paired_runs else None
        row['same_gpu_baseline_s'] = paired_mean
        row['same_gpu_speedup'] = None if paired_mean is None else paired_mean / row['wall_mean_s']
        rows.append(row)
        details[folder.name] = dict(lpips_frame_indices=sampled.tolist(), lpips_values=perceptual,
                                    wall_s=walls, denoise_s=denoises, environment=report['environment'],
                                    reference=str(paired_root if ref is not reference else root/'baseline'),
                                    reference_frame_max_abs_vs_gpu0=int((ref['frames'].to(torch.int16) - reference['frames'].to(torch.int16)).abs().max()))
        if folder.name != 'baseline':
            sheets.append((folder.name, frames))
        if (folder/'run_1.pt').exists():
            repeat = torch.load(folder/'run_1.pt', map_location='cpu', weights_only=True)
            details[folder.name]['repeat_frame_max_abs'] = int((data['frames'].to(torch.int16) - repeat['frames'].to(torch.int16)).abs().max())
        print(json.dumps(row), flush=True)
    (root/'summary.json').write_text(json.dumps(dict(rows=rows, details=details), indent=2))
    with (root/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # A contact sheet is a quick audit of content and motion, not a quality score.
    positions = [0, 30, 60, 90, 120]
    image = Image.new('RGB', (5*346, len(sheets)*226), '#15181d')
    draw = ImageDraw.Draw(image)
    for row, (name, frames) in enumerate(sheets):
        for col, index in enumerate(positions):
            thumb = Image.fromarray(frames[index]).resize((346, 192))
            image.paste(thumb, (col*346, row*226+28))
            draw.text((col*346+8, row*226+7), f'{name} / frame {index}', fill='white')
    image.save(root/'comparison.png')


if __name__ == '__main__':
    main()
