# Project website

A one-page summary of the EDA, method and results. Result metrics are read from `outputs/` and the printed output of the last `run_all.ipynb` run; EDA aggregates are exported from the competition data into `eda_data.json` without participant IDs. The Kaggle late-submission score is copied from the Kaggle CLI into `kaggle_late_submission.json`.

- **View:** open `index.html` in a browser.
- **Change the text or layout:** edit `template.html`. Slots such as `{{FINAL_SCORE}}` are filled in by the build script.
- **Refresh EDA aggregates** after changing the competition data or the notebook's EDA: `python website/build_eda_data.py` from the repository folder. This uses `src.data` cleaning and split rules, and exports aggregate distributions and metadata-to-target associations without participant IDs.
- **Change what is filled in:** edit `build_site.py`. `FINAL`, `PREVIOUS` and `AVERAGE_SEX` name the Table 1 rows the page is about.
- **Rebuild** after refreshing EDA data or editing either website source file: `python website/build_site.py` from the repository folder (the page builder uses the Python standard library only). Commit the new `index.html` and `eda_data.json` with your change.

This folder is not part of the course submission: leave it out of the `rollno_code` zip.

**Report and slides:** the page shows `docs/ADHD_sex_prediction_report.pdf` and `docs/ADHD_sex_prediction_slides.pdf` as page images in `pages/`, because the hosted page runs in a sandboxed frame where browsers will not open a PDF. After replacing either PDF, run `python website/build_doc_pages.py` (needs PyMuPDF), then rebuild. Publish `index.html` together with the `pages/` folder.
