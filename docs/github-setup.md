# Publishing on GitHub

Suggested repository name: **`fama-french-factor-predictability`**

Suggested repository description:

> Bocconi MAFINRISK econometrics project on Fama–French factor predictability using Goyal–Welch variables, OLS, SUR, robust inference, and stability tests.

Suggested topics: `econometrics`, `asset-pricing`, `fama-french`, `predictive-regression`, `time-series`, `python`, `bocconi`, `mafinrisk`.

## Complete the original project files

1. Copy `ff5_monthly.csv` and `goyal_welch_monthly.csv` into `data/` if those course snapshots can be redistributed. Otherwise, keep the input documentation and arrange data access separately.
2. Copy the original `main.tex`, `references.bib`, and section sources into `overleaf/` if you want to include the editable report.
3. If you add the data, install the requirements and run `python code/run_all.py`. Review the generated output and checks before committing it.
4. If you restore student identifiers or unfinished cover text through the LaTeX sources, remove or complete that material before generating a replacement public report.
5. Update the README's availability statements when the missing files have been added.

No license has been chosen on behalf of the four contributors. If the group wants to allow reuse under an open-source license, agree on the terms and add a `LICENSE` file before describing the repository as open source. Third-party input datasets retain their own terms.

## Create the remote repository

Create an empty GitHub repository with the chosen name. Because this folder already contains a README and `.gitignore`, leave GitHub's automatic README, `.gitignore`, and license initialization disabled.

From the prepared project folder:

```bash
git init -b main
git add .
git status
git commit -m "Prepare Bocconi MAFINRISK econometrics project"
```

Then copy and run the remote commands shown by GitHub under **Push an existing repository from the command line**. Use the repository URL belonging to your own account. No remote URL or account name has been guessed in this prepared copy.

Alternatively, upload the extracted folder's contents through GitHub's web interface, including `.gitignore` and `.gitattributes`.

This preparation does not create or publish a repository on your GitHub account.
