# Report workspace

This directory follows the original Overleaf project layout.

| Path | Role | Availability in this prepared copy |
| --- | --- | --- |
| `main.tex` | Main report source | Add from the original project |
| `references.bib` | Bibliography | Add from the original project |
| `sections/` | Report section sources | Add from the original project |
| `tables/` | Generated LaTeX tables and numerical macros | Populated by `python code/run_all.py` once the input CSVs are added |
| `figures/` | Generated PDF figures | Populated by the same pipeline |

Run the Python pipeline from the repository root before compiling the original LaTeX document. The generated tables are fragments intended for the report, rather than standalone LaTeX documents. The task macros require the corresponding original report sources.

The original `main.tex`, bibliography, section sources, and generated outputs were not attached when this repository was prepared. They have not been reconstructed. A readable public copy of the supplied report is available at [`../report.pdf`](../report.pdf).

Running the Python analysis does **not** rebuild the report PDF. After restoring the original sources, use the original Overleaf project's compilation settings. Remove student identifiers and complete or omit unfilled contribution placeholders in those sources before replacing the public report.
