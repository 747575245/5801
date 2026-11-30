"""Rebuild the professional stroke matrix from the local 2D export and ATP reference CSV."""

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd

from .experiment import BASELINE_CONTEXT, MEASURES, professional_data


def name_key(value):
    folded = unicodedata.normalize("NFKD", value).casefold()
    return re.sub(r"[^a-z]", "", folded)


def load_hands(archive, path):
    roster = pd.read_csv(path, keep_default_na=False)
    names = (roster.name_first + roster.name_last).map(name_key)
    with zipfile.ZipFile(archive) as z:
        idx = pd.read_csv(z.open("index.csv"), keep_default_na=False)
    selected = idx.loc[(idx.selection == "forehand_folder") & (idx.status == "ok_single_track") &
                       (idx.context_token == BASELINE_CONTEXT), "player_token"].unique()
    hands = []
    for player in selected:
        # The roster records Albert Ramos-Viñolas under the shorter surname Ramos.
        key = "albertramos" if player == "AlbertRAMOS-VINOLAS" else name_key(player)
        found = roster.loc[names == key]
        if len(found) != 1 or found.iloc[0].hand not in ("R", "L"):
            raise ValueError(f"Unresolved playing hand for {player}. Check the source roster.")
        hands.append((player, found.iloc[0].hand))
    return pd.DataFrame(hands, columns=["player_token", "hand"])


def group_codes(values, prefix):
    mapping = {name: f"{prefix}{i:04d}" for i, name in enumerate(sorted(values.unique()), start=1)}
    return values.map(mapping)


def rebuild(archive, roster, destination):
    hand_table = load_hands(archive, roster)
    selected, counts = professional_data(archive, hand_table)
    columns = ["clip_id", "player_token", "match_token", "year", "outcome", *MEASURES]
    data = selected[columns].sort_values("clip_id", kind="stable").copy()
    data["clip_id"] = range(1, len(data) + 1)
    data["player_token"] = group_codes(data.player_token, "P")
    data["match_token"] = group_codes(data.match_token, "M")
    destination.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination / "pro_strokes.csv", index=False, float_format="%.17g", lineterminator="\n")
    provenance = {"counts": counts, "roster_sha256": hashlib.sha256(roster.read_bytes()).hexdigest(),
                  "features_zip_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    (destination / "cohort.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(data)} professional strokes in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="forehand_features.zip")
    parser.add_argument("roster", type=Path, help="atp_players.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs/rebuilt"))
    args = parser.parse_args()
    rebuild(args.archive, args.roster, args.out)
