# Arm movement assessment — project team brief

**Status:** working research prototype · **Updated:** 23 October 2026

## The project in one minute

We are building a system that uses **existing arm movement coordinates to estimate a clinician's dystonia amplitude score** in people with dyskinetic cerebral palsy (CP). Dystonia involves involuntary contractions associated with abnormal postures or movements. Our task focuses on the upper arm during sitting at rest.

- **Input:** CSV files containing shoulder, elbow, and wrist positions over time. The researchers have already extracted these from videos. **We do not need to process videos or install DeepLabCut.**
- **Output:** a separate estimated score for each arm, on a **0–1 scale**.
- **Completed:** data preparation, movement measurements, model training, evaluation, saved models, and a local interactive app.
- **Data used:** **120 usable arm samples from 65 recordings and 34 participants**, using one clinician's ratings.

**Main results — lower error is better:**

| Model | Average absolute error, or MAE | Role |
|---|---:|---|
| Mean-score baseline | 0.2315 | Simple comparison: predicts the training-set average |
| Random Forest | 0.1764 | Model currently used by the demo |
| Ridge regression | **0.1626** | Lowest error in the main comparison |

**Main limitation:** both learned models improve overall error, but substantially overestimate some low scores. This is a research demonstration, with no established clinical validity.

## What the score means

Clinicians originally rated arm dystonia amplitude from **0 to 4**. We divide that rating by 4, giving labels of **0, 0.25, 0.50, 0.75, and 1.00**. The model estimates a continuous value on that scale.

For example, if the clinician score is **0.75** and the prediction is **0.60**, the absolute error is **0.15**. MAE averages that difference over the evaluated samples.

**A prediction of 0.75 does not mean a 75% chance of disease.** This project estimates one arm-rating item; it does not diagnose cerebral palsy or measure total disability.

## What is already implemented

| Component | What it does |
|---|---|
| Data loader | Downloads the existing coordinates and ratings, then matches the correct recording, participant, and arm |
| Quality checks | Rejects unreliable tracking and missing labels |
| Movement processing | Cleans coordinates and calculates 12 posture and movement measurements |
| Model evaluation | Compares the baseline, Ridge, and Random Forest while keeping participants separated |
| Saved prediction pipeline | Loads a trained model and applies the same processing used during training |
| Demo app | Shows arm scores, tracking quality, a skeleton animation, movement plots, and evaluation results |

**Verification completed:** 22 automated tests passed, including geometry, missing-data handling, label matching, participant separation, prediction, and basic app interactions. A full browser visual review was unavailable. Time-series models have **not** been implemented.

## How the system works

```text
Existing coordinate CSVs + clinician ratings
                  ↓
Match each recording to its participant and arm score
                  ↓
Clean unreliable coordinates and check tracking quality
                  ↓
Calculate 12 movement and posture measurements
                  ↓
Train and evaluate models on separate participant groups
                  ↓
Save models → display predictions and movement in the app
```

Training runs separately from the app. The app loads saved models, so it does not need to retrain whenever someone selects a recording.

### What we calculate from the coordinates

The 12 input measurements describe:

- **Elbow posture:** typical angle and how much that angle varies.
- **Wrist movement:** horizontal and vertical variation, and distance from its usual position.
- **Wrist speed:** typical speed, higher speeds, and variation in speed.

These are image-based **2D measurements**. Camera viewpoint affects them. We do not feed participant IDs, recording IDs, clinician scores, or tracking-quality fields into the prediction model.

### How we clean the data

- Keep landmarks only when tracking likelihood is **greater than 0.8**.
- Fill only short internal gaps of **up to five frames**; longer gaps remain missing.
- Smooth valid segments to reduce tracking jitter.
- Measure wrist movement relative to the shoulder, then divide distances by shoulder width to reduce image-scale differences.
- Accept an arm only when it has enough reliable observations: **60% original coverage**, at least two seconds' worth of valid frames, and enough adjacent frame pairs.

These rules reduce unreliable input, but can also remove difficult cases. They are practical settings to evaluate further, not clinically validated thresholds.

## Why we chose this architecture

| Decision | Why we chose it | Tradeoff |
|---|---|---|
| Start with existing coordinates | Makes the project feasible without pose-estimation work | We inherit the researchers' tracking errors |
| Use 12 summary measurements | Fast, understandable, and manageable with 34 participants | Loses much of the order and timing of movement |
| Keep processing in separate Python modules | Easier to inspect, test, and reuse during prediction | Requires maintaining consistent settings across stages |
| Use a local Streamlit app | Quick way for the team to explore the model | It is a demonstration rather than a production clinical service |

**Why these models?** Ridge is a simple linear model that limits overly large fitted effects. Random Forest combines decision trees and can learn more complex relationships. Comparing both lets us test whether extra model flexibility helps. In this run, the simpler Ridge model had lower overall error.

**Alternatives:** gradient boosting or support-vector regression could provide more model comparisons. Ordinal regression could better reflect the ordered clinical rating levels. Sequence models could preserve movement timing. None of those alternatives has been trained in this implementation.

## What data actually entered training

The sitting archive contains **94 coordinate recordings**. Of these, **66** have a rating row from the selected clinician, rater 1.

Those 66 recordings provide **132 possible arm samples**. One arm label is missing, leaving 131 labeled samples. Tracking-quality rules exclude another 11, leaving **120 samples: 59 left arms and 61 right arms**. They cover 65 recordings and all 34 participants.

Two matching details are essential:

- Coordinate suffix **`1` means right arm**; **`2` means left arm**.
- Clinical value **`999` means “not scored”**. It is excluded, never treated as zero.

We use one rater for a consistent target. This gives fewer examples and makes the model dependent on that person's ratings. Using multiple raters would require a separately defined approach.

## How we made the evaluation fair

**We split by participant, not by recording or arm.** A person's two arms and all their visits always stay together. Otherwise, the model might see that person during training and produce misleadingly good test results.

The evaluation uses five participant groups:

1. Hold one group out for evaluation.
2. Use the remaining participants for training.
3. Choose model settings using additional participant-separated splits inside that training data.
4. Predict scores for the held-out participants.
5. Repeat until every participant has been evaluated once.

All three models use the same outer groups. Any learned filling of missing features or feature scaling is fitted using training data only.

The app's study examples use models that excluded the displayed participant. The separate final model is fitted on all eligible study data for future inference; its predictions on training participants must not be used to claim test performance.

## What the results tell us

**Both learned models outperform the implemented mean-score baseline.** Random Forest reduces MAE by about **23.8%**, and Ridge by about **29.8%**. These are reductions in error, **not accuracy percentages**. A median-score baseline, which is more directly aligned with MAE, has not yet been included.

**Ridge has the lowest main-comparison error, but the demo still uses Random Forest.** Random Forest was the configured final model family before reviewing the comparisons. We preserved that setup. Choosing a new winner after inspecting these results should be followed by a separately planned confirmation.

**Average error hides a significant weakness.** Among the 13 samples with a clinician score of **0**, the average prediction is about **0.43 for Random Forest** and **0.45 for Ridge**. Both models also underestimate the highest scores on average. They tend to pull predictions toward the middle of the scale.

**The scores are unevenly represented.** There are only **5 samples at 0.25**, compared with **51 at 0.50**. This makes low-score behavior uncertain and means the overall average is heavily influenced by the middle group.

**No external validation or confidence intervals have been completed.** These comparisons are useful evidence for the project, but do not establish a statistically confirmed winner or clinical reliability.

## Other experiments we ran

These Random Forest comparisons use the same 120 eligible samples and participant splits.

| Configuration | MAE | Takeaway |
|---|---:|---|
| Posture measurements only | 0.1662 | Lower error than adding the current speed summaries |
| Posture plus speed measurements | 0.1764 | Main Random Forest configuration |
| Distances in pixels, without shoulder-width division | **0.1518** | Lowest error among these variants; may depend on recording scale |
| Tracking threshold reduced to 0.7 | 0.1744 | Small change; not a confirmed improvement |

**Interpretation:** more features did not automatically help. Shoulder-width normalization also did not help this dataset's Random Forest comparison. That does not prove pixel measurements will work better with a different camera setup. These are exploratory findings, and none changed the current demo model.

The explanation analysis found that **typical projected elbow angle** influenced Random Forest predictions most. We measured this by shuffling each feature and checking how much prediction error increased. This shows what the model relies on; it does not prove a clinical cause.

## Where time-series models fit

**They are a proposed next step, using the same existing CSVs.** The current model summarizes a whole recording. A time-series model would retain more information about when movements happen and how posture changes.

Suggested order:

1. **Consecutive-window measurements + Ridge:** a simple way to preserve changes through a recording.
2. **MiniRocket + Ridge:** transforms movement sequences into temporal features without training a large neural network.
3. **A small temporal CNN or GRU/LSTM:** a later comparison if simpler methods justify the complexity.

Keep all windows from a participant in the same split. The clinician score applies to the recording, so it must not be treated as a verified label for every frame. Hundreds of frames still come from only 34 participants.

## What the team should do next

- **Review difficult predictions:** inspect low-score recordings and excluded arms to understand whether tracking, feature choices, or label differences contribute.
- **Strengthen the baseline and evaluation:** add a median-score baseline and participant-level uncertainty estimates before making stronger claims.
- **Plan one temporal comparison:** start with window-based Ridge, using the same participant-separated evaluation.
- **Seek independent confirmation:** test the chosen approach on new participants before treating it as a reliable assessment tool.

These are proposed tasks, not completed work.

## Run the demo and find the evidence

From PowerShell in the project folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open **http://127.0.0.1:8501**. Select a study recording to explore its movement, clinician score, and held-out prediction.

| Need | Location |
|---|---|
| Setup and reproduction instructions | `README.md` |
| Data counts and exclusions | `data/processed/audit.json` |
| Overall results | `results/metrics.csv` |
| Individual held-out predictions | `results/oof_predictions.csv` |
| Additional experiments | `results/experiments.csv` |
| Processing and model code | `src/` |
| Demo interface | `app.py` |

For exact feature definitions, parameter grids, subgroup tables, and technical limitations, see the [detailed implementation report](implementation_report_detailed.md).

**Project references:** [Public dataset](https://zenodo.org/records/5638470) · [Reference paper](https://doi.org/10.3389/frobt.2023.1108114) · [Researchers' code](https://github.com/RehabAUmc/modys-video)
