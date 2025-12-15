"""Extract and parse text from SEC 10-K HTML filings."""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from common import read_user_agent, EDGAR_DIR

OUTPUT_DIR = EDGAR_DIR / "extracted_texts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SECTION_PATTERNS = [
    ("mda", [r"item\s*7\s*[.:—-]?\s*management", r"management['\u2019]?s\s+discussion"], 
     [r"item\s*8\s*[.:—-]?\s*financial"]),
    ("risk_factors", [r"item\s*1a\s*[.:—-]?\s*risk"], [r"item\s*1b\s*[.:—-]", r"item\s*2\s*[.:—-]"]),
    ("business", [r"item\s*1\s*[.:—-]?\s*business"], [r"item\s*1a\s*[.:—-]", r"item\s*2\s*[.:—-]"]),
]


def clean_text(text: str) -> str:
    """Clean extracted text by normalizing whitespace."""
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    return text.strip()


def extract_text_from_html(html: str) -> str:
    """Extract plain text from SEC HTML filing."""
    soup = BeautifulSoup(html, 'lxml')
    for elem in soup(['script', 'style', 'meta', 'link']):
        elem.decompose()
    return clean_text(soup.get_text(separator='\n', strip=True))


def extract_sections(text: str) -> Dict[str, str]:
    """Extract MD&A, Risk Factors, and Business sections from 10-K text."""
    text_lower = text.lower()
    sections = {}
    
    for name, start_patterns, end_patterns in SECTION_PATTERNS:
        start_pos = None
        for pattern in start_patterns:
            matches = list(re.finditer(pattern, text_lower, re.IGNORECASE))
            if matches:
                start_pos = matches[0].start()
                break
        
        if start_pos is None:
            continue
        
        end_pos = len(text)
        for pattern in end_patterns:
            matches = list(re.finditer(pattern, text_lower[start_pos + 100:], re.IGNORECASE))
            if matches:
                end_pos = start_pos + 100 + matches[0].start()
                break
        
        section_text = clean_text(text[start_pos:end_pos])
        if len(section_text) > 500:
            sections[name] = section_text
    
    return sections


def process_filing(row: pd.Series, user_agent: str, sleep_time: float) -> Optional[Dict]:
    """Download, extract, and segment a single 10-K filing."""
    ticker, filing_date, url = row['ticker'], row['filingDate'], row['url_primary_doc']
    output_file = OUTPUT_DIR / f"{ticker}_{filing_date}.json"
    
    if output_file.exists():
        return None
    
    try:
        resp = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
        resp.raise_for_status()
        html = resp.text
    except requests.RequestException as e:
        print(f"[ERROR] Failed to download {url}: {e}")
        return None
    
    time.sleep(sleep_time)
    
    full_text = extract_text_from_html(html)
    sections = extract_sections(full_text)
    
    result = {
        "ticker": ticker,
        "company_name": row['company_name'],
        "cik": int(row['cik']),
        "filing_date": filing_date,
        "report_date": row['reportDate'],
        "accession_number": row['accessionNumber'],
        "url": url,
        "full_text_length": len(full_text),
        "sections": sections,
        "section_stats": {name: len(text) for name, text in sections.items()}
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"[SAVED] {output_file.name} | {len(full_text):,} chars | {len(sections)} sections")
    return result


def main():
    parser = argparse.ArgumentParser(description="Extract text from SEC 10-K filings")
    parser.add_argument("--limit", type=int, help="Limit number of filings")
    parser.add_argument("--sleep", type=float, default=0.3, help="Sleep between downloads")
    parser.add_argument("--force", action="store_true", help="Re-process existing files")
    args = parser.parse_args()
    
    user_agent = read_user_agent()
    metadata_path = EDGAR_DIR / "filings_metadata.csv"
    if not metadata_path.exists():
        raise SystemExit("Missing filings_metadata.csv. Run fetch_filings_metadata.py first.")
    
    df = pd.read_csv(metadata_path)
    if args.limit:
        df = df.head(args.limit)
    
    if args.force:
        for f in OUTPUT_DIR.glob("*.json"):
            f.unlink()
    
    print(f"[INFO] Processing {len(df)} filings")
    results = [process_filing(row, user_agent, args.sleep) for _, row in tqdm(df.iterrows(), total=len(df))]
    results = [r for r in results if r]
    
    print(f"\n[COMPLETE] Processed {len(results)} filings")


if __name__ == "__main__":
    main()
