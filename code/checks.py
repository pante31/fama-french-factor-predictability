"""Registry of numerical verifications.

Each verification is printed as one line when it runs and collected, so that
run_all.py can write them to overleaf/tables/verifications.tex: the report
quotes every check in one line, with the number the code produced.
"""
import numpy as np

_RECORDS = []
_CLAIMS = []          # statements of the text asserted by claim()


def record(task, label, value, tol=None, passed=None, fmt="{:.1e}"):
    """Store one verification line and stop the run if it fails.

    value  : the number that documents the check (e.g. a max |difference|)
    tol    : if given, the check passes when value <= tol
    passed : alternatively, an explicit boolean
    """
    if passed is None:
        passed = bool(np.isfinite(value) and value <= tol)
    text = fmt.format(value) if isinstance(value, (float, np.floating)) else str(value)
    status = "OK" if passed else "FAIL"
    line = f"[{status}] Task {task}: {label} = {text}"
    _RECORDS.append({"task": task, "label": label, "value": value,
                     "text": text, "passed": passed})
    print(line)
    if not passed:
        raise AssertionError(line)
    return value


def claim(task, text, passed):
    """Assert a statement the report makes in words about the results (e.g.
    'the classical F rejects at 5% only for MKT and HML'). Not listed in the
    appendix: it only stops the run if a rerun would make the text wrong."""
    line = f"[{'OK' if passed else 'FAIL'}] Task {task} text: {text}"
    _CLAIMS.append(text)
    print(line)
    if not passed:
        raise AssertionError(line)


def records():
    return list(_RECORDS)


def n_claims():
    return len(_CLAIMS)
