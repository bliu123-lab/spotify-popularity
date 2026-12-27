# What makes a song popular?

[Explore the interactive study](https://bliu123-lab.github.io/spotify-popularity/)

How much can sound tell us about a track’s popularity when its primary artist is absent from the training data? This independent presentation of a team study compares regression, hit classification and cross-platform engagement. It uses a 2022 snapshot, with no listener-level data.

## Three findings

| Question | Original evidence | Interpretation |
|---|---|---|
| Does danceability matter equally across genres? | Estimated change per standard deviation was +7.3 points in electro and −6.3 in hip-hop. | A pooled association can hide differences between genres. |
| Which features improved hit ranking? | Gradient boosting ROC-AUC went from 0.690 to 0.856 with genre and 0.858 with explicit status. | Genre accounted for most of the increase. |
| Does video engagement add information? | On 797 matched test tracks, R² increased from 0.354 to 0.450. | Engagement can follow success. This is a retrospective comparison. |

## Explore the analysis

Open **index.html** offline or use the link above. Choose among 114 genres and ten audio features, inspect the correlation grid, compare five classifiers and explore false positives and missed hits.

- **analysis.py** cleans both tables, splits by primary artist, fits within-genre regressions, trains five classifiers and evaluates matched YouTube tracks. It exports aggregate JSON only.
- **verify.py** validates the embedded data and checks the 20 original scores against the stored notebook outputs when supplied with the private archive. It never executes notebook cells.
- **requirements.txt** records the numerical environment used for this rerun.

## Reproduce locally

Use Python 3.13 and your own authorized copies of the Spotify Tracks and Spotify–YouTube tables. The source data, original notebook, report and slide decks are excluded. No account or network access is needed once dependencies are installed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py dataset.csv Spotify_Youtube.csv > results.json
python verify.py --results results.json
python verify.py --archive project.zip
```

The last command is optional and requires the original project archive. Run the commands from the repository root. To inspect the public artifact without data files, run `python verify.py`.

## Methods and audit trail

1. **Sampling.** Of 114,000 records, 113,999 had complete identifiers, 89,740 distinct track IDs remained, and 81,343 unique title–artist pairings survived. The original shuffle assigns one genre to multiply listed songs. A seeded group split produced 64,282 training and 17,061 test tracks with zero primary artist overlap. Collaborators may recur.
2. **Within genres.** Fit OLS separately for each genre, adjusting for other audio features, key, mode and time signature. The analysis uses the original full-sample scaling convention for comparable units. The explorer displays point estimates only. Small groups and high leverage can make robust uncertainty estimates unreliable. The heatmap uses the entire cleaned sample.
3. **Hit classification.** A popularity score of 50 or more met the training-set upper-quartile cutoff. Both algorithms use balanced class weights. The decision threshold is 0.50. ROC-AUC uses all scores. The curve samples 101 false-positive rates.
4. **Artist benchmark.** The slide deck’s 0.581 R² uses scores of other tracks by the same artist. Those scores can include other held-out outcomes. This benchmark is unsuitable for estimating performance on an unknown artist.
5. **Cross-platform.** Align track IDs, retain the most-viewed video, drop missing engagement counts and use log(1 + count). Compare OLS models within the matched sample only.

## Original study and rerun

The final report establishes the research questions. The presentation deck and PDF provide the original regression table, genre contrasts and classifier metrics. Saved notebook outputs anchor the original model comparisons. Both CSV files feed the new analysis.

| Quantity | Original | Rerun |
|---|---:|---:|
| Electro danceability coefficient | +7.3 | +6.84 |
| Hip-hop danceability coefficient | −6.3 | −6.27 |
| Full boosting ROC-AUC | 0.858 | 0.856 |
| Matched tracks | 3,728 in notebook, 3,730 in report | 3,732 |
| Matched model R² with engagement | 0.450 | 0.451 |

The precise cause of the differences is unresolved. Row ordering in tied scores, duplicate selection and software versions are possible sources. Original and rerun values are labeled separately. There is no evidence here of causal effects on purchases, streams or ad performance.
