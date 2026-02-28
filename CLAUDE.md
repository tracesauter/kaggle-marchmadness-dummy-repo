# March Madness 2026 Kaggle Competition

## Project Overview
Kaggle competition predicting NCAA March Madness outcomes (men's and women's).
Evaluated on Brier score (equivalent to MSE for probability predictions).
Submission format: predict P(lower_TeamID beats higher_TeamID) for every possible matchup.

## Data
- 35 CSV files in `data/`, ~200MB total
- Men's files prefixed with M, women's with W
- Men's TeamIDs: 1000-1999, Women's: 3000-3999
- Historical data back to 1985 (men) and 1998 (women)
- Detailed box scores available from 2003 (men) and 2010 (women)
- Current season data complete through Feb 4, 2026

## Key Data Conventions
- Season = year tournament is played (not the year it starts)
- DayNum 0-132 = regular season; 132 = Selection Sunday
- DayNum 134+ = NCAA tournament games
- WTeamID/LTeamID = winning/losing team (not women's/men's)
- WLoc: H=home, A=away, N=neutral
- All men's tournament games are neutral site

## Modeling Pipeline

### Stage 1: In-Season Models (trained on regular season games)
1. **Collaborative filtering** (`src/models/collaborative_filtering.py`): 
   PyTorch model where rows/cols are teams. Predicts P(row team beats col team).
   Train on regular season games only. Output probabilities become features for subsequent
   model that ingests ex-ante observable features from the season before the start of march
   madness along with preliminary model outputs based on models trained on regular season games
   and produces march madness predictions. Data splitting (both over seasons and within a season)
   will be important. Each phase 1 model should be trained on data from an individual season to produce
   insights relevant to that season, and then we train it again for each subsequent season. So we are 
   vetting a pipeline for producing insights from data - not training these models on data aggregated
   across many seasons.
   
2. **Tree ensembles** (`src/models/tree_ensembles.py`):
   Predict point differential and point total between teams.
   Features from season-level aggregated stats. Data splitting both across seasons and within
   a season will be important.

3. **ELO indicator** (`src/models/elo.py`):
   Calculate a scalar value per team such that the difference between the scores has probabilistic
   interpretation in terms of the probability that one team beats the other. Inspired by the ELO
   rating commonly used in chess. Could be as simple as using the ELO algorithm to start each team
   with a baseline rating and update based on games over the course of the season. Alternatively,
   could be an approach that utilizes convex optimization to optimize scalars that have
   probabilistic interpretations, but this would require more careful thought.
   
### Stage 2: Tournament Prediction Model
3. **Deep learning meta-model** (`src/models/deep_learning.py`):
   Transformer/attention-based model that takes Stage 1 predictions + 
   pre-march-madness observable features → P(team A beats team B).
   Trained on historical tournament games.

### Data Splitting Strategy
- CRITICAL: Never leak future season data into training
- Set aside several recent seasons as hold out
- Within the non-held-out seasons, use a temporal train-validation-test split on the
   regular season games to select features and hyperparameters and do early stopping for
   the Stage 1 models. After initial work including feature selection and hyperparameter tuning
   and assessing early stopping epochs, retrain the best selected Stage 1 models on the full set
   of regular-season data (inclusive of the train, validation, and test set). Each phase 1
   model should be trained on data from an individual season, so we are vetting a pipeline for 
   producing insights from data - not training these models on data aggregated across many seasons.
- For Stage 2 model: split the non-holdout data into train, validation, and test data.
   train on the train data and assess early stopping using the validation data. Select
   the best Stage 2 model based on performance on validation data. Then retrain the champion
   Stage 2 model on the train + validation data and assess its performance on the test set to
   ensure its performance doesn't degrade significantly
- After this process, retrain the stage 2 model on the aggregated data across all of the non-holdout
   seasons. Train the selected champion stage 1 model for each season in the holdout dataset and
   use its features along with the other regressors as inputs to the stage 2 champion model to evaluate
   performance on the held out data to ensure that quality does not decline. If so, then finally retrain
   the stage 2 champion model on all of the data including the holdout to make inference on the competition
   data.

## File Structure
- `src/models/` — model definitions and training loops
- `src/model_training.py` — cross-validation, model selection, performance analysis
- `src/main.py` — generate final 2026 predictions using champion approach
- `latex_documentation/main.tex` — math derivations (including derivations of math for loss functions in model training, gradients for custom tree based gradient boosted ensembles, etc.), modeling notes. these will translate directly into some of the modeling development and training efforts
- `data/` — raw Kaggle CSVs (do not modify)

## Important Constraints
- Submission must cover ALL possible matchups that could occur in the tournament and be made prior to the start of the tournament
- Both men's and women's predictions in one submission

## Tech Stack
- PyTorch for deep learning and collaborative filtering
- scikit-learn or XGBoost/LightGBM/catboost for tree ensembles
- pandas/numpy for data processing
- cvxpy for convex optimization, if utilized
- LaTeX for documentation