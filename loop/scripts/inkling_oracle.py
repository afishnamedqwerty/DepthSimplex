"""Evaluate the project's frozen Qwen activation oracle on paired Inkling lookup traces."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from phase0 import CONF
from phase0.analysis.inkling import DEPTHS
from phase0.analysis.oracle import OracleQuery, collect_residuals, load_base_with_oracle, snapshot_path


def evaluate(rows, native, oracle, layer, fit_pass=3, native_only=False):
    """Label-free paired-prompt ridge alignment in the dual. Target vectors come from base Qwen."""
    # Each pair shares an endpoint. Swap the activation within the pair to retain that endpoint.
    by_case = {(r['case']['group'], r['case']['variant']): i for i, r in enumerate(rows)}
    train = torch.tensor([r['case']['group'] % 4 != 0 for r in rows])
    if not native_only:
        x_fit = torch.stack([r['states'][fit_pass-1].flatten().float() for r in rows])[train]
        x_mean = x_fit.mean(0)
        x = x_fit - x_mean
        y = native[train].float()
        y_mean = y.mean(0)
        gram = x @ x.T
        penalty = gram.diagonal().mean().clamp_min(1e-8) * 0.01
        coeff = torch.linalg.solve(gram + penalty * torch.eye(len(y)), y-y_mean)

        def align(state):
            return ((state.flatten().float()-x_mean) @ x.T) @ coeff + y_mean
    question = 'Which letter is reached immediately after following the first link from the starting letter? Answer with one letter.'
    labels = {k: [] for k in 'ABCDEFGHIJKLMNOP'}
    for i in torch.where(~train)[0].tolist():
        case = rows[i]['case']
        partner = 'same' if case['variant'] == 'base' else 'base'
        j = by_case[case['group'], partner]
        truth = ord(case['route'][1])-ord('A')
        def score(depth, condition, vector, prompt=question):
            vectors = None if vector is None else vector.reshape(1, 1, -1)
            lp = oracle.label_logprobs(prompt, layer, vectors, labels, n=1)[0]
            conditional = torch.tensor(lp).softmax(0)
            return dict(group=case['group'], variant=case['variant'], depth=depth, condition=condition,
                        fit_pass=fit_pass if depth is not None else None, label=truth, predicted=int(np.argmax(lp)),
                        label_mass=float(np.exp(lp).sum()), conditional_p=conditional.tolist())
        yield score(None, 'question_only', None)
        yield score(None, 'prompt_and_question', None, case['prompt']+'\n'+question)
        yield score(None, 'native_qwen', native[i])
        yield score(None, 'native_qwen_swap', native[j])
        if native_only:
            continue
        for depth in DEPTHS:
            for condition, idx in [('inkling_aligned', i), ('inkling_aligned_swap', j)]:
                yield score(depth, condition, align(rows[idx]['states'][depth-1]))
            if case['variant'] == 'base' and 'swapped_states' in rows[j]:
                yield score(depth, 'inkling_writer_intervention', align(rows[j]['swapped_states'][depth-1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--native-only', action='store_true', help='Test native Qwen controls on prepared lookup cases')
    args = p.parse_args()
    manifest = json.loads((args.capture/'manifest.json').read_text())
    if args.native_only:
        cases = map(json.loads, (args.capture/'cases.jsonl').read_text().splitlines())
        rows = [dict(case=c) for c in cases if c['group'] % 4 == 0 and c['variant'] in ('base', 'same')]
    else:
        if manifest['status'] != 'complete':
            p.error('A completed checkpoint capture is required')
        rows = [r for i in range(manifest['groups']) for r in torch.load(args.capture/f'group_{i}.pt')
                if r['case']['variant'] in ('base', 'same')]
    cfg = yaml.safe_load((CONF/'process/bridge.yaml').read_text())
    model = load_base_with_oracle(cfg)
    tok = AutoTokenizer.from_pretrained(snapshot_path(cfg['model']['id'], cfg['model']['revision']))
    layer = cfg['oracle']['layer']
    seqs = [np.array(tok.encode(r['case']['prompt'], add_special_tokens=False)) for r in rows]
    pos = [np.array([len(seq)-1]) for seq in seqs]
    native = collect_residuals(model, seqs, pos, [layer+1], tok.pad_token_id)[layer+1]
    with args.out.open('x') as f:
        for record in evaluate(rows, native, OracleQuery(model, tok), layer, native_only=args.native_only):
            f.write(json.dumps(record)+'\n')


if __name__ == '__main__':
    main()
