# Project website

A one-page summary of the method and results. Every number on it is read from `outputs/` and from the printed output of the last `run_all.ipynb` run; none is typed by hand, except the one Kaggle late-submission score, copied from the Kaggle CLI into `kaggle_late_submission.json`.

- **View:** open `index.html` in a browser.
- **Change the text or layout:** edit `template.html`. Slots such as `{{FINAL_SCORE}}` are filled in by the build script.
- **Change what is filled in:** edit `build_site.py`. `FINAL`, `PREVIOUS` and `AVERAGE_SEX` name the Table 1 rows the page is about.
- **Rebuild** after every notebook run, or after editing either file: `python website/build_site.py` from the repository folder (standard library only). Commit the new `index.html` with your change.

This folder is not part of the course submission: leave it out of the `rollno_code` zip.
