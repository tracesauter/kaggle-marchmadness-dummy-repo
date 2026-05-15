"""Convert Kaggle submission CSV to human-readable format with team names."""

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

def main() -> None:
    # Load submission
    sub = pd.read_csv(PROJECT_ROOT / "kaggle_march_madness_2026_submissions.csv")

    # Parse ID column: "2026_TeamA_TeamB"
    parts = sub["ID"].str.split("_", expand=True)
    sub["team_a_id"] = parts[1].astype(int)
    sub["team_b_id"] = parts[2].astype(int)

    # Load team name lookups
    m_teams = pd.read_csv(DATA_DIR / "MTeams.csv")[["TeamID", "TeamName"]]
    w_teams = pd.read_csv(DATA_DIR / "WTeams.csv")[["TeamID", "TeamName"]]
    all_teams = pd.concat([m_teams, w_teams], ignore_index=True)
    id_to_name = dict(zip(all_teams["TeamID"], all_teams["TeamName"]))

    # Build readable DataFrame
    sub["gender"] = sub["team_a_id"].apply(lambda x: "M" if x < 3000 else "W")
    sub["school_A"] = sub["team_a_id"].map(id_to_name)
    sub["school_B"] = sub["team_b_id"].map(id_to_name)
    sub["prob_A_wins"] = sub["Pred"]

    output = sub[["gender", "school_A", "school_B", "prob_A_wins"]]
    out_path = PROJECT_ROOT / "readable_predictions.csv"
    output.to_csv(out_path, index=False)
    print(f"Wrote {len(output)} rows to {out_path}")


if __name__ == "__main__":
    main()
