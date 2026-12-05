"""Training and inference FLOPs for our recurrent model and for NCM, measured.

Counts with torch.utils.flop_counter.FlopCounterMode on the real models and the
real training/decoding code paths, so the compute comparison in the README is a
measurement rather than a parameter-count estimate.

    python ncm/count_flops.py --upstream /path/to/HazyResearch-ncm \
        --ours runs/rec1-full-s0 --ncm-config runs/ncm-same-data-s0/config.yaml \
        --data data/sudoku_hard --out ncm/results/compute_flops.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
sys.path.insert(0, str(HERE))


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upstream', type=Path, required=True)
    ap.add_argument('--ours', type=Path, required=True)
    ap.add_argument('--ncm-config', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = a.device
    sys.path.insert(0, str(a.upstream.resolve()))
    import diffusion as dfn
    from eval_ours import load_ours
    from omegaconf import OmegaConf
    from models.vqvae import VQVAE
    from models.next_concept import NextConceptTransformer
    from train_same_data import generator_batch, grid_tokens

    Ptr = torch.from_numpy(np.load(a.data / 'train_puz.npy')[:256]).long().to(dev)
    Str = torch.from_numpy(np.load(a.data / 'train_sol.npy')[:256]).long().to(dev)
    Pte = torch.from_numpy(np.load(a.data / 'test_puz.npy')[:1]).long().to(dev)
    Ste = torch.from_numpy(np.load(a.data / 'test_sol.npy')[:1]).long().to(dev)
    out = {'counter': 'torch.utils.flop_counter.FlopCounterMode', 'batch': 256}

    # ---- ours: one training step at R=32, inference at R=64 for K passes
    model, tok, cfg = load_ours(str(a.ours), dev)
    model.train()
    model.recurrences = 32
    model.zero_grad(set_to_none=True)
    out['ours_train_step'] = flops(lambda: dfn.recurrent_cond_loss(
        model, Str - 1, Ptr == 0, tok, 'full', 8, 1.0, deep_sup=True).backward())
    out['ours_train_steps'] = 120000
    model.eval()
    model.recurrences = 64
    bl = Pte == 0
    x = torch.where(bl, torch.full_like(Ste, tok.mask), Ste - 1)
    with torch.no_grad():
        out['ours_infer_per_puzzle'] = {str(K): flops(lambda: dfn.fixed_k_decode(
            model, x, tok, dev, K, fillable=bl)) for K in (1, 12, 61)}
    out['ours_params'] = sum(p.numel() for p in model.parameters())
    del model
    torch.cuda.empty_cache()

    # ---- NCM: tokenizer and generator steps (micro-batch 64 x 4 = global 256)
    cfgn = OmegaConf.load(a.ncm_config)
    codec = VQVAE(**cfgn.tokenizer.vqvae).to(dev).train()
    P, S = Ptr[:64], Str[:64]

    def tok_step():
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            t = grid_tokens(S)
            logits, vq, *_ = codec(t)
            (F.cross_entropy(logits.float().reshape(-1, 12), t.reshape(-1)) + vq).backward()
    out['ncm_tokenizer_step'] = 4 * flops(tok_step)
    codec.eval().requires_grad_(False)
    gen = NextConceptTransformer(codec, cfgn.model).to(dev).train()

    def gen_step():
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            inp, tgt = generator_batch(codec, gen, P, S)
            F.cross_entropy(gen(inp).float().reshape(-1, 16), tgt.reshape(-1)).backward()
    out['ncm_generator_step'] = 4 * flops(gen_step)
    gen.eval().requires_grad_(False)

    def infer():
        _, latent = gen.generate(None, grid_tokens(Pte, prefix=True), temperature=0., top_k=0,
                                 top_p=1., soft_decisions=True, soft_temperature=3.75,
                                 return_latent=True, use_kv_cache=True)
        codec.decoder(latent)
    with torch.no_grad():
        out['ncm_infer_per_puzzle'] = flops(infer)
    out['ncm_params'] = {'generator': sum(p.numel() for p in gen.parameters()),
                         'codec': sum(p.numel() for p in codec.parameters())}

    E = 1e18
    out['training_total_eflop'] = {
        'ours_rec1_full_120k': out['ours_train_step'] * 120000 / E,
        'ncm_our_data_22405': (out['ncm_tokenizer_step'] * 1e4 + out['ncm_generator_step'] * 22405) / E,
        'ncm_our_data_50000': (out['ncm_tokenizer_step'] * 1e4 + out['ncm_generator_step'] * 5e4) / E,
        'ncm_paper_budget_batch1024': 4 * (out['ncm_tokenizer_step'] * 1e4 + out['ncm_generator_step'] * 5e4) / E,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
