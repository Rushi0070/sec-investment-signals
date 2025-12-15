"""Fetch 10-K filing metadata from SEC EDGAR."""

import argparse
import time
from typing import List, Dict, Any

import pandas as pd
import requests
from dateutil import parser as dtp
from common import read_user_agent, EDGAR_DIR

EDGAR_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik_str_10}.json"


def load_company_map() -> pd.DataFrame:
    """Load company ticker to CIK mappings."""
    path = EDGAR_DIR / "company_map.csv"
    if not path.exists():
        raise SystemExit("Missing company_map.csv. Run build_cik_map.py first.")
    
    df = pd.read_csv(path, dtype={"cik_str_10": str, "ticker": str, "company_name": str})
    if "cik_path" not in df.columns:
        df["cik_path"] = df["cik"].astype(int).astype(str)
    return df[["ticker", "company_name", "cik", "cik_str_10", "cik_path"]]


def fetch_10k_filings(cik_str_10: str, user_agent: str, meta_row: Dict) -> List[Dict]:
    """Fetch 10-K filings for a single company."""
    resp = requests.get(
        SUBMISSIONS_URL.format(cik_str_10=cik_str_10),
        headers={"User-Agent": user_agent},
        timeout=30
    )
    resp.raise_for_status()
    
    recent = resp.json().get("filings", {}).get("recent", {})
    acc_key = next((k for k in ["acceptanceDateTime", "acceptanceDatetime"] if k in recent), None)
    
    rows = []
    for i, form in enumerate(recent.get("form", [])):
        if form != "10-K":
            continue
        
        accession = recent.get("accessionNumber", [""])[i]
        primary = recent.get("primaryDocument", [""])[i]
        acc_path = accession.replace("-", "")
        
        rows.append({
            "ticker": meta_row["ticker"],
            "company_name": meta_row["company_name"],
            "cik": int(meta_row["cik"]),
            "cik_str_10": meta_row["cik_str_10"],
            "cik_path": str(int(meta_row["cik"])),
            "form": form,
            "accessionNumber": accession,
            "primaryDocument": primary,
            "filingDate": recent.get("filingDate", [""])[i],
            "reportDate": recent.get("reportDate", [""])[i] if "reportDate" in recent else "",
            "acceptanceDateTime": recent.get(acc_key, [""])[i] if acc_key else "",
            "url_primary_doc": f"https://www.sec.gov/Archives/edgar/data/{meta_row['cik_path']}/{acc_path}/{primary}"
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Fetch 10-K metadata from SEC")
    parser.add_argument("--per-cik", type=int, default=7, help="Max filings per company")
    parser.add_argument("--sleep", type=float, default=0.4, help="Sleep between requests")
    args = parser.parse_args()
    
    user_agent = read_user_agent()
    df_map = load_company_map()
    print(f"[INFO] Fetching 10-K metadata for {len(df_map)} companies")
    
    all_rows = []
    for _, row in df_map.iterrows():
        print(f"[INFO] {row['ticker']} (CIK: {row['cik_str_10']})")
        rows = fetch_10k_filings(row["cik_str_10"], user_agent, row.to_dict())
        all_rows.extend(rows)
        time.sleep(args.sleep)
    
    if not all_rows:
        raise SystemExit("No 10-K filings found.")
    
    df = pd.DataFrame(all_rows)
    df["filingDate_parsed"] = df["filingDate"].apply(lambda x: dtp.parse(x).date() if x else pd.NaT)
    df = df.sort_values(["cik", "filingDate_parsed"], ascending=[True, False])
    df = df.groupby("cik", group_keys=False).head(args.per_cik)
    
    out_path = EDGAR_DIR / "filings_metadata.csv"
    cols = ["ticker", "company_name", "cik", "cik_str_10", "cik_path", "form",
            "accessionNumber", "primaryDocument", "filingDate", "reportDate",
            "acceptanceDateTime", "url_primary_doc"]
    df[cols].to_csv(out_path, index=False)
    print(f"[INFO] Saved {len(df)} filings to {out_path}")


if __name__ == "__main__":
    main()
