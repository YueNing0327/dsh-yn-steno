"""V15 + V16 near-lossless adaptive selector; no caller-supplied scores."""
from . import ROOT, require, stack15, context15
from reme.twinwake.steno_v3.v16_pruner import choose_v16_short_drop_ids

MODES = ('s15_031', 'rank14', 'v16_champ')
_model = stack15.load_model(ROOT)


def choose(desc, mode):
    require(mode in MODES, 'unsupported selector')
    if mode == 'rank14':
        return {'drop': []}
    if mode == 'v16_champ':
        blocks = desc['blocks']
        xs, sigs = context15.design(desc['query'], blocks)
        joint_net = _model[1]['joint']
        lex_net = _model[1]['lex']
        c15_scores = [
            context15.score(joint_net if sigs[i] else lex_net, xs[i])
            for i in range(len(blocks))
        ]
        return {'drop': choose_v16_short_drop_ids(desc, c15_scores)}
    return stack15.policy(_model, desc, mode='s15_031', budget=800)
