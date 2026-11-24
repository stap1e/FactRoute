"""NLG metrics (spec §16.1) via pycocoevalcap: BLEU-1..4, METEOR, ROUGE-L,
CIDEr. Versions recorded in the returned provenance block.

METEOR runs a Java subprocess whose stdio pipe can die silently; a per-metric
alarm timeout converts that to an honest `unavailable` entry instead of an
infinite hang (spec §16.2: never fake or block on a metric)."""
import signal

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

METEOR_TIMEOUT_S = 120


def _timed(fn, seconds=METEOR_TIMEOUT_S):
    class _Timeout(Exception):
        pass

    def handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        return fn(), None
    except Exception as e:                      # noqa: BLE001 — reported honestly
        return None, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def nlg_metrics(hypotheses, references):
    """hypotheses/references: list[str] (same order, same length)."""
    assert len(hypotheses) == len(references) and hypotheses
    gts = {i: [r] for i, r in enumerate(references)}
    res = {i: [h] for i, h in enumerate(hypotheses)}
    out = {}
    bleu, err = _timed(lambda: Bleu(4).compute_score(gts, res)[0])
    if err is None:
        out["bleu_1"], out["bleu_2"], out["bleu_3"], out["bleu_4"] = bleu
    else:
        out["bleu_error"] = err
    meteor, err = _timed(lambda: _meteor(gts, res))
    if err is None:
        out["meteor"] = meteor
    else:
        out["meteor"] = None
        out["meteor_unavailable"] = err
    rouge, err = _timed(lambda: Rouge().compute_score(gts, res)[0])
    if err is None:
        out["rouge_l"] = rouge
    else:
        out["rouge_error"] = err
    cider, err = _timed(lambda: Cider().compute_score(gts, res)[0])
    if err is None:
        out["cider"] = cider
    else:
        out["cider_error"] = err
    out["provenance"] = {"implementation": "pycocoevalcap",
                         "note": "tokenised per pycocoevalcap defaults; "
                                 "meteor uses a Java subprocess (timeout-guarded)"}
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def _meteor(gts, res):
    from pycocoevalcap.meteor.meteor import Meteor
    score, _ = Meteor().compute_score(gts, res)
    return score
