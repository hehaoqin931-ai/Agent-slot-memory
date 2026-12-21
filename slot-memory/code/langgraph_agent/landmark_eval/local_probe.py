"""Small local HF diagnostic. One frozen checkpoint for every condition, no service required."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from .recognition import CODES, FULL, CROP, caption, crop, hybrid, parse_code, text_prompt
from .world import at, layout, marks, renderer
from .vision import WRITER
from .report import save, load, csv_table


class HF:
    def __init__(self, path):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = 'left'
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.float32, local_files_only=True).eval()

    def inputs(self, prompts, frames):
        conversations = []
        for prompt, images in zip(prompts, frames, strict=True):
            content = [dict(type='image', image=Image.fromarray(f)) for f in images]
            conversations.append([dict(role='user', content=content+[dict(type='text', text=prompt)])])
        return self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, processor_kwargs={"padding":True},
            enable_thinking=False, return_dict=True, return_tensors='pt')

    @torch.inference_mode()
    def generate(self, prompts, frames, constrained):
        batch = self.inputs(prompts, frames)
        width = batch.input_ids.shape[1]
        extra = {}
        if constrained:
            trie = {}
            for code in CODES:
                ids = self.tok.encode(code, add_special_tokens=False)+[self.tok.eos_token_id]
                for i, token in enumerate(ids):
                    trie.setdefault(tuple(ids[:i]), set()).add(token)
            def allowed(_, seq):
                return sorted(trie.get(tuple(seq[width:].tolist()), {self.tok.eos_token_id}))
            extra['prefix_allowed_tokens_fn'] = allowed
        out = self.model.generate(**batch, max_new_tokens=12, do_sample=False,
                                  eos_token_id=self.tok.eos_token_id, **extra)
        return [self.tok.decode(t.tolist(), skip_special_tokens=True).strip() for t in out[:, width:]]

    @torch.inference_mode()
    def margins(self, prompts, frames, choices):
        # Compare first-token scores only when both verbalizers are exactly one token.
        ids = [self.tok.encode(x, add_special_tokens=False) for x in choices]
        if any(len(x) != 1 for x in ids):
            raise ValueError('need single-token choices')
        y = self.model(**self.inputs(prompts, frames), logits_to_keep=1, use_cache=False)
        return (y.logits[:, -1, ids[0][0]]-y.logits[:, -1, ids[1][0]]).float().tolist()


def cases(g, markers, env, count, offset=0):
    # Fixed Latin diagonal plus cyclic shifts. Each block spans every color and glyph.
    from .recognition import COLORS, SHAPES
    for i in range(offset, offset+count):
        code = COLORS[i%8]+'_'+SHAPES[(i+i//8)%8]
        cell = next(c for c, m in markers.items() if m['id'] == code)
        yield code, at(env, cell, i%4) if env is not None else None


def writer(args, model, g, markers, env):
    items = list(cases(g, markers, env, args.count, args.offset))
    rows = []
    for mode in args.modes:
        for constrained in ([False] if mode == 'legacy' or args.free_only else [False, True]):
            for i in range(0, len(items), args.batch):
                path = args.out/f'{mode}_{int(constrained)}_{i}.json'
                if path.exists():
                    rows.extend(load(path))
                    continue
                part = items[i:i+args.batch]
                prompts = [dict(text=text_prompt(caption(code)), full=FULL,
                                crop=CROP, legacy=WRITER)[mode] for code, _ in part]
                images = [[] if mode == 'text' else [crop(rgb) if mode == 'crop' else rgb]
                          for _, rgb in part]
                raw = model.generate(prompts, images, constrained)
                block = [dict(mode=mode, constrained=constrained, truth=truth, raw=s,
                              strict=s.lower() in CODES, valid=parse_code(s) in CODES,
                              correct=parse_code(s) == truth)
                         for (truth, _), s in zip(part, raw, strict=True)]
                if mode == 'crop':
                    for row, (_, rgb) in zip(block, part):
                        row['hybrid'] = hybrid(rgb, row['raw'])
                        row['hybrid_correct'] = row['hybrid'] == row['truth']
                save(path, block)
                rows.extend(block)
                print(mode, constrained, i, sum(r['correct'] for r in block), flush=True)
            csv_table(args.out/'writer.csv', rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['writer', 'actor'])
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=41001)
    p.add_argument('--count', type=int, default=16)
    p.add_argument('--modes', nargs='+', choices=['text','full','crop','legacy'],
                   default=['text','full','crop','legacy'])
    p.add_argument('--actor-modes', nargs='+', choices=['text','rgb'], default=['text','rgb'])
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--free-only', action='store_true')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.count <= (64 if args.task == 'writer' else 20) or args.batch <= 0:
        p.error('invalid count or batch size')
    if args.offset < 0 or args.count+args.offset > 64 or (args.task == 'actor' and args.offset):
        p.error('invalid offset')
    cfg = {k: v for k, v in vars(args).items() if k != 'out'}
    path = args.out/'config.json'
    if path.exists() and load(path) != cfg:
        p.error('choose a fresh output directory')
    save(path, cfg)
    torch.set_num_threads(args.threads)
    model = HF(args.model)
    g = layout(args.seed)
    m = marks(g, 'L2')
    use_rgb = ('rgb' in args.actor_modes if args.task == 'actor' else
               any(mode != 'text' for mode in args.modes))
    env = renderer(g, m) if use_rgb else None
    try:
        if args.task == 'writer':
            writer(args, model, g, m, env)
        else:
            from .actor_probe import actor
            actor(args, model, g, m, env)
    finally:
        if env is not None:
            env.close()
            env.shadow_window.close()


if __name__ == '__main__':
    main()
