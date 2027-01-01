import re, math, torch
import numpy as np
from . import require

def blind(r):
    require(set(r) == {'pool_id', 'query', 'now', 'candidates'}, 'encoder input or numeric error')
    cs = r['candidates']
    require(len(cs) == len({c['id'] for c in cs}) and 0 < len(cs) <= 240, 'encoder input or numeric error')
    for c in cs:
        require(set(c) - {'context'} == {'id', 'timestamp', 'role', 'text', 'v4_raw'} and math.isfinite(c['v4_raw']), 'encoder input or numeric error')
    order = sorted(range(len(cs)), key=lambda i: -cs[i]['v4_raw'])[:120]

    def doc(c):
        return '[' + c['timestamp'] + '] ' + c['role'] + ': ' + c['text']

    def key(c):
        m = re.fullmatch('(.*?)(\\d+)', c['id'])
        return (m[1], int(m[2])) if m else (c['id'], 0)
    loc = {key(c): c for c in cs}
    require(len(loc) == len(cs), 'encoder input or numeric error')
    q = '[' + r['now'] + '] ' + r['query']
    for j, i in enumerate(order):
        c = cs[i]
        prefix, tid = key(c)
        ctx = []
        if j < 64:
            for delta in [-1, 1]:
                v = loc.get((prefix, tid + delta))
                if v and v['timestamp'][:10] == c['timestamp'][:10]:
                    ctx.append(('Earlier: ' if delta < 0 else 'Later: ') + doc(v))
        aux = 'Target evidence: ' + doc(c) + '\nContext only to resolve references, not evidence: ' + '\n'.join(ctx) if ctx else None
        yield (i, q, doc(c), aux, len(ctx))

def build_encoder(root, device):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval().requires_grad_(False)
    cfg = model.config
    require(cfg.model_type == 'qwen3' and cfg.hidden_size == 1024 and (cfg.num_hidden_layers == 28) and (sum((p.numel() for p in model.parameters())) < 610000000), 'unexpected backbone dimensions')
    prefix = tok.encode('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n', add_special_tokens=False)
    suffix = tok.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False)
    yesno = model.lm_head.weight.detach()[tok.convert_tokens_to_ids(['yes', 'no'])].float()

    def safe(s):
        return s.replace('<|', '< |')

    def encode(pairs):
        lim = 1024 - len(prefix) - len(suffix)
        t = [f'<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {safe(q)}\n<Document>: {safe(d)}' for q, d in pairs]
        seq = tok(t, add_special_tokens=False, return_attention_mask=False, verbose=False)['input_ids']
        cuts = np.array([len(x) > lim for x in seq], bool)
        encoded = [prefix + x[:lim] + suffix for x in seq]
        height = len(encoded)
        hidden = np.zeros((height, 1024), dtype=np.float16)
        scores = np.full(height, np.nan, dtype=np.float32)

        @torch.inference_mode()
        def run(batch):
            x = tok.pad(dict(input_ids=[encoded[i] for i in batch]), padding=True, return_tensors='pt').to(device)
            u = model.model(input_ids=x.input_ids, attention_mask=x.attention_mask, use_cache=False, return_dict=True).last_hidden_state[:, -1, :].contiguous()
            logits = torch.nn.functional.linear(u.float(), yesno)
            hidden[batch] = u.half().cpu().numpy()
            scores[batch] = (logits[:, 0] - logits[:, 1]).cpu().numpy()

        def safe_run(batch):
            try:
                return run(batch)
            except torch.cuda.OutOfMemoryError:
                if len(batch) < 2:
                    raise
            torch.cuda.empty_cache()
            m = len(batch) // 2
            safe_run(batch[:m])
            safe_run(batch[m:])
        b = []
        for i in sorted(range(height), key=lambda i: len(encoded[i])):
            if b and (len(b) >= 192 or (len(b) + 1) * len(encoded[i]) > 16384):
                safe_run(b)
                b = []
            b.append(i)
        if b:
            safe_run(b)
        require(np.isfinite(scores).all() and np.isfinite(hidden).all(), 'encoder input or numeric error')
        return (hidden, scores, cuts)
    TASK = 'Does this conversation turn provide any direct or indirect evidence for the question? A partial clue counts; it need not answer the whole question. Match the person asked about and who did or experienced what. Use first-person statements, reports, dates, and references in context. A shared topic alone is not evidence.'

    def encode_memory(pairs):
        lim = 1024 - len(prefix) - len(suffix)
        t = [f'<Instruct>: {TASK}\n<Query>: {safe(q)}\n<Document>: {safe(d)}' for q, d in pairs]
        seq = tok(t, add_special_tokens=False, return_attention_mask=False, verbose=False)['input_ids']
        cuts = np.array([len(x) > lim for x in seq], bool)
        encoded = [prefix + x[:lim] + suffix for x in seq]
        height = len(encoded)
        hidden = np.zeros((height, 1024), dtype=np.float16)
        scores = np.full(height, np.nan, dtype=np.float32)

        @torch.inference_mode()
        def run(batch):
            x = tok.pad(dict(input_ids=[encoded[i] for i in batch]), padding=True, return_tensors='pt').to(device)
            u = model.model(input_ids=x.input_ids, attention_mask=x.attention_mask, use_cache=False, return_dict=True).last_hidden_state[:, -1, :].contiguous()
            logits = torch.nn.functional.linear(u.float(), yesno)
            hidden[batch] = u.half().cpu().numpy()
            scores[batch] = (logits[:, 0] - logits[:, 1]).cpu().numpy()

        def safe_run(batch):
            try:
                return run(batch)
            except torch.cuda.OutOfMemoryError:
                if len(batch) < 2:
                    raise
            torch.cuda.empty_cache()
            m = len(batch) // 2
            safe_run(batch[:m])
            safe_run(batch[m:])
        b = []
        for i in sorted(range(height), key=lambda i: len(encoded[i])):
            if b and (len(b) >= 192 or (len(b) + 1) * len(encoded[i]) > 16384):
                safe_run(b)
                b = []
            b.append(i)
        if b:
            safe_run(b)
        require(np.isfinite(scores).all() and np.isfinite(hidden).all(), 'encoder input or numeric error')
        return (hidden, scores, cuts)
    return encode,encode_memory,model

def memory_blind(r):
    require(set(r) == {'pool_id', 'query', 'now', 'candidates'}, 'encoder input or numeric error')
    cs = r['candidates']
    require(len(cs) == len({c['id'] for c in cs}) and 0 < len(cs) <= 240, 'encoder input or numeric error')
    for c in cs:
        require(set(c) - {'context'} == {'id', 'timestamp', 'role', 'text', 'v4_raw'} and math.isfinite(c['v4_raw']), 'encoder input or numeric error')
    order = sorted(range(len(cs)), key=lambda i: -cs[i]['v4_raw'])[:120]

    def doc(c):
        return '[' + c['timestamp'] + '] ' + c['role'] + ': ' + c['text']

    def key(c):
        m = re.fullmatch('(.*?)(\\d+)', c['id'])
        return (m[1], int(m[2])) if m else (c['id'], 0)
    loc = {key(c): c for c in cs}
    require(len(loc) == len(cs), 'encoder input or numeric error')
    q = '[' + r['now'] + '] ' + r['query']
    for j, i in enumerate(order):
        c = cs[i]
        prefix, tid = key(c)
        ctx = []
        if j < 64:
            for delta in [-1, 1]:
                v = loc.get((prefix, tid + delta))
                if v and v['timestamp'][:10] == c['timestamp'][:10]:
                    ctx.append(('Earlier: ' if delta < 0 else 'Later: ') + doc(v))
        aux = 'Target: ' + doc(c) + '\nContext for references only:\n' + '\n'.join(ctx) if ctx else None
        yield (i, q, doc(c), aux, len(ctx))

