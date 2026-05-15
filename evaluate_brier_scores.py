import pandas as pd
import numpy as np

# Load files
actuals = pd.read_csv('predictions_with_rounds.csv')
preds = pd.read_csv('kaggle_mlp_trio_2026_submission.csv')

# Filter to games with actual outcomes
actuals = actuals[actuals['actual'].notna()].copy()
print(f'Games with results: {len(actuals)}')

# actual is point diff (A - B), positive means A won
actuals['outcome'] = (actuals['actual'] > 0).astype(float)

# Merge on game_id = ID
merged = actuals.merge(preds, left_on='game_id', right_on='ID', how='inner')
print(f'Matched games: {len(merged)}')

# Brier score
brier = np.mean((merged['Pred'] - merged['outcome']) ** 2)
log_loss_val = -np.mean(
    merged['outcome'] * np.log(np.clip(merged['Pred'], 1e-15, 1-1e-15))
    + (1 - merged['outcome']) * np.log(np.clip(1 - merged['Pred'], 1e-15, 1-1e-15))
)
accuracy = np.mean((merged['Pred'] > 0.5) == (merged['outcome'] == 1))

print(f'\n=== MLP Trio Ensemble (all {len(merged)} games) ===')
print(f'Brier score:  {brier:.6f}')
print(f'Log loss:     {log_loss_val:.6f}')
print(f'Accuracy:     {accuracy:.4f} ({int(accuracy*len(merged))}/{len(merged)})')

# Also compare to the other two prediction columns in the file
for col, name in [('pred_dc', 'DC ReSim'), ('pred_ts', 'Tree/Side Challenge')]:
    # These appear to be point-differential predictions, not probabilities
    # Check range
    vals = merged[col]
    print(f'\n--- {name} (col={col}) ---')
    print(f'  Range: [{vals.min():.2f}, {vals.max():.2f}]')
    # These look like point diffs, not probabilities - skip Brier for these

# Breakdown by round
print(f'\n=== Brier Score by Round ===')
for rnd in sorted(merged['round_name'].unique(), key=lambda x: merged.loc[merged['round_name']==x, 'round_num'].iloc[0]):
    subset = merged[merged['round_name'] == rnd]
    b = np.mean((subset['Pred'] - subset['outcome']) ** 2)
    acc = np.mean((subset['Pred'] > 0.5) == (subset['outcome'] == 1))
    print(f'  {rnd:20s} ({len(subset):3d} games): Brier={b:.6f}  Acc={acc:.4f}')

# Men vs Women breakdown
merged['gender'] = merged['game_id'].apply(lambda x: 'W' if int(x.split('_')[1]) >= 3000 else 'M')
print(f'\n=== Brier Score by Gender ===')
for g in ['M', 'W']:
    subset = merged[merged['gender'] == g]
    b = np.mean((subset['Pred'] - subset['outcome']) ** 2)
    acc = np.mean((subset['Pred'] > 0.5) == (subset['outcome'] == 1))
    print(f'  {g}: Brier={b:.6f}  Acc={acc:.4f}  ({len(subset)} games)')


excluding_first_four = merged[merged['round_name'] != 'First Four'].copy()
print(np.mean((excluding_first_four['Pred'] - excluding_first_four['outcome']) ** 2))
print('-------------------------------------------------')
print((merged['pred_dc'] - merged['actual']).abs().mean())
print((merged['pred_ts'] - merged['actual']).abs().mean())
print('-------------------------------------------------')
print((excluding_first_four['pred_dc'] - excluding_first_four['actual']).abs().mean())
print((excluding_first_four['pred_ts'] - excluding_first_four['actual']).abs().mean())
