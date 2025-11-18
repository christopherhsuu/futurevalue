# -*- coding: utf-8 -*-
"""
Merge `player_birthdays.csv` into `15-25playerseasons.csv`, compute `age` = year - birth_year,
and write output as `15-25playerseasons2.csv` with `age` inserted as the 4th column.
"""
import os
import pandas as pd
from pathlib import Path

proj_root = '/Users/christopherhsu/projects/futurevalue'
os.chdir(proj_root)

seasons_fp = Path('15-25playerseasons.csv')
birthdays_fp = Path('player_birthdays.csv')
out_fp = Path('15-25playerseasons2.csv')

if not seasons_fp.exists():
    raise FileNotFoundError(f"Seasons file not found: {seasons_fp}")
if not birthdays_fp.exists():
    print(f"Warning: birthdays file not found: {birthdays_fp}. Output will have NaN ages.")

print('Reading seasons...')
df = pd.read_csv(seasons_fp)
print('Seasons shape:', df.shape)

bd = None
if birthdays_fp.exists():
    print('Reading birthdays...')
    bd = pd.read_csv(birthdays_fp)
    print('Birthdays shape:', bd.shape)

# Normalize and parse
if 'player_id' in df.columns:
    df['player_id'] = pd.to_numeric(df['player_id'], errors='coerce').astype('Int64')
if bd is not None and 'player_id' in bd.columns:
    bd['player_id'] = pd.to_numeric(bd['player_id'], errors='coerce').astype('Int64')

if 'player_name' in df.columns:
    df['player_name'] = df['player_name'].astype(str).str.strip()
if bd is not None and 'player_name' in bd.columns:
    bd['player_name'] = bd['player_name'].astype(str).str.strip()

if bd is not None:
    # Parse date_of_birth or birth_date
    bd = bd.copy()
    dob_col = 'date_of_birth' if 'date_of_birth' in bd.columns else ('birth_date' if 'birth_date' in bd.columns else None)
    if dob_col is not None:
        bd['birth_date'] = pd.to_datetime(bd[dob_col], errors='coerce')
    else:
        bd['birth_date'] = pd.NaT
    bd['birth_year'] = bd['birth_date'].dt.year

# Choose merge key
use_player_id = ('player_id' in df.columns) and (bd is not None) and ('player_id' in bd.columns)
if use_player_id:
    left_on = right_on = 'player_id'
else:
    left_on = right_on = 'player_name'

# Prepare bd subset
if bd is not None:
    if right_on == 'player_id':
        bd_subset = bd[[right_on, 'birth_year']].drop_duplicates(right_on)
    else:
        bd_subset = bd[[right_on, 'birth_year']].drop_duplicates(right_on)
else:
    bd_subset = pd.DataFrame(columns=[right_on, 'birth_year'])

# Merge
merged = df.merge(bd_subset, left_on=left_on, right_on=right_on, how='left', indicator=True)
# Ensure year is numeric
if 'year' in merged.columns:
    merged['year'] = pd.to_numeric(merged['year'], errors='coerce')
else:
    print('Warning: seasons file has no `year` column; age cannot be computed.')

merged['age'] = merged['year'] - merged['birth_year']

# Remove auxiliary columns from merge if duplicated
if left_on != right_on:
    # unlikely, but handle
    merged = merged.drop(columns=[right_on])

# Insert age as the 4th column (position index 3)
# If age already exists earlier, remove original then insert
if 'age' in df.columns:
    df = df.drop(columns=['age'])

cols = list(merged.columns)
# Move 'age' to position 3 (0-based). If fewer columns, append at end.
if 'age' in cols:
    cols.remove('age')
    insert_pos = 3 if len(cols) >= 3 else len(cols)
    cols.insert(insert_pos, 'age')
    merged = merged[cols]

# Save
merged.to_csv(out_fp, index=False)

total = len(merged)
matched = (merged['_merge'] == 'both').sum() if '_merge' in merged.columns else 0
print(f"Wrote {out_fp} -> rows: {total}; matched birthdays: {matched}")
print('Saved file path:', out_fp.resolve())
