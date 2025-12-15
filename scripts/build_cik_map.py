"""Build CIK (SEC identifier) mappings for stock tickers."""

import pandas as pd
import requests
from common import read_user_agent, read_tickers, EDGAR_DIR

EDGAR_DIR.mkdir(parents=True, exist_ok=True)


def fetch_company_tickers(user_agent: str) -> pd.DataFrame:
    """Fetch company ticker to CIK mappings from SEC."""
    url = "https://www.sec.gov/files/company_tickers.json"
    resp = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
    resp.raise_for_status()
    
    df = pd.DataFrame([v for v in resp.json().values()])
    df = df.rename(columns={"cik_str": "cik", "title": "company_name"})
    df["ticker"] = df["ticker"].str.upper()
    df["cik_str_10"] = df["cik"].astype(int).astype(str).str.zfill(10)
    df["cik_path"] = df["cik"].astype(int).astype(str)
    return df


def main():
    user_agent = read_user_agent()
    wanted = set(read_tickers())
    
    df_all = fetch_company_tickers(user_agent)
    df_sel = df_all[df_all["ticker"].isin(wanted)].copy()
    
    missing = sorted(wanted - set(df_sel["ticker"]))
    if missing:
        print(f"WARNING: Not found in SEC master list: {missing}")
    
    out_path = EDGAR_DIR / "company_map.csv"
    df_sel.to_csv(out_path, index=False)
    print(f"Saved {len(df_sel)} mappings to {out_path}")
    print(df_sel[["ticker", "cik", "cik_str_10", "company_name"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
