"""NLG metrics (spec §16.1) via pycocoevalcap: BLEU-1..4, METEOR, ROUGE-L,
CIDEr on PTB-TOKENISED text. Versions and the tokenizer are recorded in the
returned provenance block.

Why tokenise (review MJ-01): pycocoevalcap expects pre-tokenised input. v1 fed
the raw report strings, so (a) metrics were case- and punctuation-sensitive and
not comparable with the literature, and (b) METEOR — a line-based Java stdio
protocol — fails or BLOCKS FOREVER whenever a report contains a newline
(146,956 of 148,832 MIMIC reports do). v1 documented that as "in-script
flakiness".

A per-metric alarm converts a hanging Java/Perl subprocess into an honest
`unavailable` entry with the raw error (spec §16.2: never fake or block on a
metric); the subprocess is killed explicitly.
"""
import re
import signal

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

TOKENIZER_TIMEOUT_S = 600
METEOR_TIMEOUT_S = 120
_PUNCT = re.compile(r"[^\w\s]")


class MetricUnavailable(RuntimeError):
    pass


def threading_in_main():
    import threading
    return threading.current_thread() is threading.main_thread()


def _timed(fn, seconds, name):
    """Run fn() under an alarm; returns (value, None) or (None, raw error).
    The alarm only exists in the main thread; elsewhere fn() runs unguarded."""
    in_main_thread = hasattr(signal, "SIGALRM") and threading_in_main()
    if not in_main_thread:
        try:
            return fn(), None
        except Exception as e:                      # noqa: BLE001 — reported, not hidden
            return None, f"{type(e).__name__}: {e}"
    class _Timeout(Exception):
        pass

    def handler(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        return fn(), None
    except BaseException as e:                       # noqa: BLE001 — reported, not hidden
        if isinstance(e, _Timeout):
            return None, f"Timeout: {name} exceeded {seconds}s (subprocess killed)"
        return None, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _kill(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    except Exception:                               # noqa: BLE001 — best-effort cleanup
        pass
    for stream in ("stdin", "stdout", "stderr"):
        try:
            getattr(proc, stream, None) and getattr(proc, stream).close()
        except Exception:                           # noqa: BLE001
            pass


def simple_tokenize(text):
    """Fallback approximating the COCO PTB tokeniser: lowercase, punctuation
    removed, whitespace-split. Used only when the Java tokeniser fails."""
    return " ".join(_PUNCT.sub(" ", (text or "").lower()).split())


def _ptb_tokenize(texts):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    return PTBTokenizer().tokenize({i: [{"caption": t}] for i, t in enumerate(texts)})


def tokenize_reports(hypotheses, references):
    """-> (hyp_tokens, ref_tokens, tokenizer_name)."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must be aligned")
    value, err = _timed(lambda: (_ptb_tokenize(hypotheses), _ptb_tokenize(references)),
                        TOKENIZER_TIMEOUT_S, "PTBTokenizer")
    if err is None:
        hyp = [value[0][i][0] for i in range(len(hypotheses))]
        ref = [value[1][i][0] for i in range(len(references))]
        return hyp, ref, "pycocoevalcap PTBTokenizer"
    value, err2 = _timed(lambda: ([simple_tokenize(t) for t in hypotheses],
                                  [simple_tokenize(t) for t in references]),
                         TOKENIZER_TIMEOUT_S, "simple_tokenize")
    if err2 is not None:
        raise MetricUnavailable(f"tokenisation failed: PTB: {err} | fallback: {err2}")
    return value[0], value[1], f"simple_tokenize (PTBTokenizer unavailable: {err})"


def _bleu(gts, res):
    return Bleu(4).compute_score(gts, res)[0]


def _meteor(gts, res):
    from pycocoevalcap.meteor.meteor import Meteor
    m = Meteor()
    try:
        return m.compute_score(gts, res)[0]
    finally:
        _kill(getattr(m, "meteor_p", None))


def _rouge(gts, res):
    return Rouge().compute_score(gts, res)[0]


def _cider(gts, res):
    return Cider().compute_score(gts, res)[0]


def nlg_metrics(hypotheses, references, meteor_timeout_s=METEOR_TIMEOUT_S):
    """hypotheses/references: list[str] (same order, same length)."""
    if not hypotheses or len(hypotheses) != len(references):
        raise ValueError("nlg_metrics needs non-empty, aligned hypothesis/reference lists")
    hyp, ref, tokenizer = tokenize_reports(hypotheses, references)
    n_empty = sum(1 for h in hyp if not h.strip())
    hyp = [h.strip() or "empty" for h in hyp]       # keep scorers defined for blank outputs
    ref = [r.strip() or "empty" for r in ref]
    gts = {i: [r] for i, r in enumerate(ref)}
    res = {i: [h] for i, h in enumerate(hyp)}
    out = {"tokenizer": tokenizer, "n_empty_hypotheses": n_empty}
    bleu, err = _timed(lambda: _bleu(gts, res), TOKENIZER_TIMEOUT_S, "BLEU")
    if err is None:
        out["bleu_1"], out["bleu_2"], out["bleu_3"], out["bleu_4"] = bleu
    else:
        out["bleu_error"] = err
    meteor, err = _timed(lambda: _meteor(gts, res), meteor_timeout_s, "METEOR")
    out["meteor"] = None if err is not None else meteor
    if err is not None:
        out["meteor_unavailable"] = err
    rouge, err = _timed(lambda: _rouge(gts, res), TOKENIZER_TIMEOUT_S, "ROUGE")
    if err is None:
        out["rouge_l"] = rouge
    else:
        out["rouge_error"] = err
    cider, err = _timed(lambda: _cider(gts, res), TOKENIZER_TIMEOUT_S, "CIDEr")
    if err is None:
        out["cider"] = cider
    else:
        out["cider_error"] = err
    out["unavailable"] = sorted(k.rsplit("_", 1)[0] for k in out if k.endswith("_error")) + \
        (["meteor"] if out["meteor"] is None else [])
    try:
        import pycocoevalcap
        version = getattr(pycocoevalcap, "__version__", None)
    except Exception:                               # noqa: BLE001
        version = None
    out["provenance"] = {"implementation": "pycocoevalcap", "version": version,
                         "tokenisation": "PTB (lowercase, punctuation removed) before "
                                         "BLEU/METEOR/ROUGE-L/CIDEr",
                         "note": "constrained-readout / NLG numbers are agreement with the "
                                 "reference report, not clinical correctness"}
    return {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in out.items()}


__all__ = ["nlg_metrics", "tokenize_reports", "simple_tokenize", "MetricUnavailable"]
