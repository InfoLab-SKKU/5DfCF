"""Build the ADNI scan manifest with chronological labels and preconversion inputs."""

import argparse
from pathlib import Path

import pandas as pd

CLINICAL_COLUMNS = ["RID", "PTID", "EXAMDATE", "AGE", "DX"]
IMAGING_COLUMNS = ["Image Data ID", "Subject", "Group", "Age", "Acq Date"]
MANIFEST_COLUMNS = [
    "PTID",
    "DX",
    "Group",
    "label",
    "Image Data ID",
    "Age",
    "current_age",
    "Acq Date",
    "cutoff",
    "position",
]


def read_clinical_metadata(path):
    """Retain MCI histories and label participants from their recorded diagnoses."""
    clinical = pd.read_csv(path, usecols=CLINICAL_COLUMNS, dtype={"PTID": str})
    clinical = clinical.loc[clinical["DX"].isin(["MCI", "Dementia"])]
    clinical = clinical.dropna(subset=["PTID"]).copy()

    clinical["EXAMDATE"] = pd.to_datetime(clinical["EXAMDATE"], format="mixed")
    if clinical["EXAMDATE"].isna().any():
        raise ValueError("Missing clinical dates prevent reliable ordering")
    clinical = clinical.sort_values(["PTID", "EXAMDATE"])
    first_mci = clinical.loc[clinical.DX == "MCI"].groupby("PTID").EXAMDATE.min()
    first_dx = clinical.loc[clinical.DX == "Dementia"].groupby("PTID").EXAMDATE.min()
    clinical["cutoff"] = clinical.PTID.map(first_dx)
    start = clinical.PTID.map(first_mci)
    # Never relabel a dementia-first history as stable MCI.
    clinical = clinical[
        start.notna() & (clinical.cutoff.isna() | (start < clinical.cutoff))
    ].copy()
    # Keep the source cohort age requirement, but compute cutoffs before exclusions.
    clinical = clinical.dropna(subset=["AGE", "RID"])
    clinical["label"] = clinical.cutoff.notna().astype(int)
    groups = clinical.groupby("PTID")
    days = (clinical.EXAMDATE - groups.EXAMDATE.transform("first")).dt.days
    clinical["current_age"] = (groups.AGE.transform("first") + days / 365.25).round(1)
    clinical["EXAM_YEAR_MONTH"] = clinical.EXAMDATE.dt.to_period("M")
    return clinical


def read_imaging_metadata(path):
    """Normalize the scan export columns used for clinical–imaging matching."""
    scans = pd.read_csv(path, usecols=IMAGING_COLUMNS, dtype={"Subject": str})
    scans = scans.loc[scans["Group"].ne("CN")].sort_values("Subject").copy()
    scans.loc[scans["Group"].str.contains("MCI", regex=False, na=False), "Group"] = (
        "MCI"
    )
    scans["Acq Date"] = pd.to_datetime(
        scans["Acq Date"], format="mixed", errors="coerce"
    )
    scans = scans.sort_values(["Subject", "Acq Date"]).rename(
        columns={"Subject": "PTID"}
    )
    scans["ACQ_YEAR_MONTH"] = scans["Acq Date"].dt.to_period("M")
    return scans


def read_cohort(path):
    """Accept a participant roster or a visit table, using only its PTID column."""
    ids = pd.read_csv(path, usecols=["PTID"], dtype={"PTID": str}).PTID
    if ids.empty or ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError("The cohort must contain nonempty participant IDs")
    return set(ids.str.strip())


def select_visits(matched_visits):
    """Keep approximately annual visits within four years of the latest match."""
    ordered = matched_visits.sort_values(
        "EXAM_YEAR_MONTH", ascending=False, kind="stable"
    )
    latest_month = ordered["EXAM_YEAR_MONTH"].iloc[0]
    earliest_month = latest_month - pd.DateOffset(years=4)
    previous_month = None
    selected_rows = []
    for index, month in ordered["EXAM_YEAR_MONTH"].items():
        if month < earliest_month:
            break
        if previous_month is None or (previous_month - month).days >= 365:
            selected_rows.append(index)
            previous_month = month
    return ordered.loc[selected_rows]


def fill_missing_years(visits, positions=5):
    """Map each annual slot to the closest eligible scan at or after that year."""
    if positions < 1 or visits.empty:
        raise ValueError("Expected a positive position count and eligible visits")
    visits = visits.sort_values("Acq Date")
    years = visits["Acq Date"].dt.year
    latest = int(years.max())
    indices = [
        years.ge(year).to_numpy().argmax()
        for year in range(latest - positions + 1, latest + 1)
    ]
    result = visits.iloc[indices].copy()
    result["position"] = range(positions)
    return result


def build_manifest(adnimerge_path, imaging_path, positions=5, *, cohort_path=None):
    """Build fixed-length inputs. A supplied cohort must be covered in full."""
    cohort = read_cohort(cohort_path) if cohort_path is not None else None
    clinical = read_clinical_metadata(adnimerge_path)
    if cohort is not None:
        clinical = clinical[clinical.PTID.isin(cohort)]
    scans = read_imaging_metadata(imaging_path).dropna(
        subset=["Acq Date", "Image Data ID"]
    )
    matches = clinical.merge(
        scans, left_on=["PTID", "EXAM_YEAR_MONTH"], right_on=["PTID", "ACQ_YEAR_MONTH"]
    )
    matches["EXAM_YEAR_MONTH"] = matches["EXAM_YEAR_MONTH"].dt.to_timestamp()
    matches = matches.sort_values(["PTID", "Acq Date", "Image Data ID"])
    participants = []
    for _, history in matches.groupby("PTID"):
        # Keep cohort selection independent of the requested number of slots.
        selected = select_visits(history)
        if len(selected) < 2:
            continue
        if selected["label"].iloc[0] == 1 and set(selected.DX) != {"MCI", "Dementia"}:
            continue
        eligible = selected[
            (selected.DX == "MCI")
            & (selected.cutoff.isna() | (selected["Acq Date"] < selected.cutoff))
        ]
        if not eligible.empty:
            participants.append(
                fill_missing_years(eligible, positions)[MANIFEST_COLUMNS]
            )

    manifest = (
        pd.concat(participants, ignore_index=True)
        if participants
        else pd.DataFrame(columns=MANIFEST_COLUMNS)
    )
    if cohort is not None:
        missing = cohort.difference(manifest.PTID)
        if missing:
            labels = clinical.groupby("PTID").label.first().reindex(list(missing))
            raise ValueError(
                f"Fixed cohort incomplete: {len(cohort) - len(missing)}/{len(cohort)} "
                f"eligible. Missing {int((labels == 0).sum())} sMCI, "
                f"{int((labels == 1).sum())} pMCI, {int(labels.isna().sum())} "
                "unclassified. Check matched visits and preconversion scans."
            )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adnimerge", type=Path, required=True, help="ADNIMERGE clinical CSV"
    )
    parser.add_argument(
        "--imaging-csv", type=Path, required=True, help="ADNI fMRI metadata CSV"
    )
    parser.add_argument(
        "--cohort-csv",
        type=Path,
        help="Private CSV with the fixed cohort's PTID column. Require full coverage.",
    )
    parser.add_argument(
        "--expected-counts",
        type=int,
        nargs=2,
        metavar=("SMCI", "PMCI"),
        help="Check unique participants per class before writing the manifest.",
    )
    parser.add_argument("--output", type=Path, required=True, help="destination CSV")
    parser.add_argument("--positions", type=int, default=5)
    args = parser.parse_args()
    if args.positions < 1:
        parser.error("--positions must be positive")
    sources = (args.adnimerge, args.imaging_csv, args.cohort_csv)
    if any(path and args.output.resolve() == path.resolve() for path in sources):
        parser.error("--output must be separate from the input files")

    try:
        manifest = build_manifest(
            args.adnimerge,
            args.imaging_csv,
            args.positions,
            cohort_path=args.cohort_csv,
        )
    except ValueError as error:
        parser.error(str(error))
    if manifest.empty:
        parser.error("No eligible participants after matching and cutoff")
    counts = manifest.groupby("label").PTID.nunique().reindex([0, 1], fill_value=0)
    if args.expected_counts is not None and counts.tolist() != args.expected_counts:
        parser.error(
            f"Unexpected cohort composition ({counts[0]} sMCI, {counts[1]} pMCI). "
            "Check the roster, annual visit selection and preconversion scans."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Wrote {len(manifest)} rows to {args.output}")
    print(f"Participants: {counts.sum()} total ({counts[0]} sMCI, {counts[1]} pMCI)")


if __name__ == "__main__":
    main()
