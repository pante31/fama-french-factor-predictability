"""Single entry point. From the project folder run:

    python code/run_all.py

It reads only the files in data/ and rewrites every table, figure and macro
used by the report in overleaf/tables/ and overleaf/figures/.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # import sibling modules

import config as C                                         # noqa: E402
import data                                                # noqa: E402
import task1                                               # noqa: E402
import task2                                               # noqa: E402
import task3                                               # noqa: E402
import task4                                               # noqa: E402
import task5                                               # noqa: E402
from checks import records, n_claims                       # noqa: E402
from latex_out import write                                # noqa: E402


def write_verifications():
    """Appendix table: one row per verification, in the order of the tasks
    (tables/verifications.tex). The labels are the ones printed by the run."""
    rows = []
    for rec in sorted(records(), key=lambda rec: rec["task"]):   # stable within a task
        rows.append(rf"{rec['task']} & \texttt{{\detokenize{{{rec['label']}}}}} & "
                    rf"{rec['text']} & {'pass' if rec['passed'] else 'FAIL'} \\")
    head = (r"\toprule" "\n" r"Task & Identity or comparison & Value & \\" "\n" r"\midrule")
    lines = ["% Written by code/run_all.py -- do not edit.",
             r"{\small",
             r"\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{0.60\textwidth}rl@{}}",
             r"\caption{Verifications run by \texttt{code/run\_all.py} at every execution.}"
             r"\label{tab:checks}\\",
             head, r"\endfirsthead",
             r"\multicolumn{4}{@{}l}{\footnotesize\emph{Table \ref{tab:checks}, continued}}\\",
             head, r"\endhead",
             r"\bottomrule", r"\endlastfoot",
             *rows,
             r"\end{longtable}}",
             r"\vspace{-0.5em}{\footnotesize Value: largest absolute difference, or the"
             r" quantity checked. Tolerance $10^{-10}$ ($10^{-8}$ for Wald statistics"
             r" recomputed with \texttt{statsmodels}). A failure stops \texttt{run\_all.py}"
             rf" with exit code 1. The run also asserts the {n_claims()} statements that"
             r" the text makes about the results (e.g.\ which tests reject at 5\%), so a"
             r" rerun cannot contradict the text.\par}"]
    write(C.TABLES / "verifications.tex", "\n".join(lines) + "\n")


def main():
    t0 = time.time()
    print("== Task 1: data ==")
    df, ff, gw, info = data.build_dataset()
    task1.run(df, gw, info)
    print("== Task 2: one factor at a time ==")
    task2.run(df)
    print("== Task 3: the five factors as a system ==")
    r3 = task3.run(df)
    print("== Task 4: through the market? ==")
    task4.run(df)
    print("== Task 5: is the predictability stable? ==")
    task5.run(df, r3["a"])
    write_verifications()
    print(f"Done in {time.time() - t0:.1f} s. Outputs in {C.ROOT / 'overleaf'}")


if __name__ == "__main__":
    main()
