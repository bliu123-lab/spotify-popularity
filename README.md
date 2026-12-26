# What makes a song popular?
An interactive case study by Bihan Liu, based on Columbia IEOR 4523, Group 7, Fall 2026.

Open **index.html** directly in a browser. The page works offline. No build, external scripts, cookies or API keys are required.

## Research question
How much does genre add to a model based on sound? In a test set of 17,061 tracks by held-out primary artists, gradient boosting achieved ROC-AUC 0.690 with audio features, 0.856 with genre and 0.858 with the explicit-content flag as well.

## Evidence
- Group 7 final report, section 5.2 and final presentation, appendix 05. Separate within-genre regressions estimated danceability coefficients of +7.3 for electro and −6.3 for hip-hop, in popularity points per standard deviation.
- Appendix 06 and the notebook's test metrics table. Five classifier configurations use the same test sample. Select a metric in the chart to inspect all five runs.
- The original Spotify Tracks file included 114,000 rows. After cleaning, 81,343 tracks remained. No primary artist crossed the training and test sets.

## Verification
With Python 3 and the original course archive, run
`python3 verify.py "/path/to/Group 7_ Final Project Report_Spotify Popularity.zip"`.
This checks 20 reported values against stored notebook output. It does not run the notebook or retrain the models.
The group notebook, slides, report and datasets remain private.

## Publishing
Upload the three project files to a GitHub repository. In Settings → Pages choose Deploy from a branch, main, / (root). Use the published site address in the application once verified.
