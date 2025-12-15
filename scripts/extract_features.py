"""Extract NLP features from 10-K filing texts using FinBERT and linguistic analysis."""

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import nltk
from tqdm import tqdm
from common import EDGAR_DIR, FEATURES_DIR

warnings.filterwarnings('ignore')
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_DIR = EDGAR_DIR / "extracted_texts"

# Download NLTK data
for pkg in ['punkt', 'punkt_tab']:
    try:
        nltk.data.find(f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

# Financial keyword dictionaries
UNCERTAINTY_WORDS = {'approximate', 'approximately', 'believe', 'believes', 'could', 'depend', 'may', 
    'might', 'perhaps', 'possible', 'possibly', 'risk', 'risks', 'uncertain', 'uncertainties', 
    'uncertainty', 'unclear', 'unpredictable', 'variable', 'vary', 'varies'}
RISK_WORDS = {'risk', 'risks', 'risky', 'threat', 'threats', 'adverse', 'adversely', 'volatile', 
    'volatility', 'uncertainty', 'uncertain', 'disrupt', 'disruption', 'failure', 'loss', 
    'losses', 'litigation', 'downturn', 'decline'}
FORWARD_WORDS = {'anticipate', 'anticipates', 'believe', 'believes', 'estimate', 'estimates', 
    'expect', 'expects', 'forecast', 'forecasts', 'intend', 'intends', 'may', 'outlook', 'plan', 
    'plans', 'predict', 'project', 'projects', 'should', 'will', 'would', 'could', 'target', 
    'targets', 'goal', 'goals', 'objective'}


def load_finbert():
    """Load FinBERT sentiment model."""
    try:
        from transformers import pipeline, AutoTokenizer
        print("[INFO] Loading FinBERT...")
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        return pipeline("sentiment-analysis", model="ProsusAI/finbert", tokenizer=tokenizer, device=-1), tokenizer
    except Exception as e:
        print(f"[WARN] FinBERT unavailable: {e}")
        return None, None


def extract_sentiment(text: str, pipeline, max_samples: int = 20) -> Dict[str, float]:
    """Extract sentiment features using FinBERT."""
    if not pipeline or not text or len(text) < 100:
        return {'sentiment_mean': 0, 'sentiment_std': 0, 'sentiment_positive_ratio': 0, 
                'sentiment_negative_ratio': 0, 'sentiment_neutral_ratio': 0}
    
    try:
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current, current_len = [], 0
        
        for sent in sentences:
            sent_len = len(sent) // 4
            if current_len + sent_len > 400 and current:
                chunks.append(' '.join(current))
                current = current[-2:] if len(current) > 2 else []
                current_len = sum(len(s) // 4 for s in current)
            current.append(sent)
            current_len += sent_len
        if current:
            chunks.append(' '.join(current))
        
        if len(chunks) > max_samples:
            indices = np.linspace(0, len(chunks) - 1, max_samples, dtype=int)
            chunks = [chunks[i] for i in indices]
        
        sentiments, labels = [], []
        for chunk in chunks:
            if not chunk.strip():
                continue
            result = pipeline(chunk[:512], truncation=True)[0]
            label = result['label'].lower()
            score = result['score']
            sentiments.append(score if label == 'positive' else (-score if label == 'negative' else 0))
            labels.append(label)
        
        if not sentiments:
            return {'sentiment_mean': 0, 'sentiment_std': 0, 'sentiment_positive_ratio': 0,
                    'sentiment_negative_ratio': 0, 'sentiment_neutral_ratio': 0}
        
        return {
            'sentiment_mean': float(np.mean(sentiments)),
            'sentiment_std': float(np.std(sentiments)),
            'sentiment_positive_ratio': labels.count('positive') / len(labels),
            'sentiment_negative_ratio': labels.count('negative') / len(labels),
            'sentiment_neutral_ratio': labels.count('neutral') / len(labels),
        }
    except Exception:
        return {'sentiment_mean': 0, 'sentiment_std': 0, 'sentiment_positive_ratio': 0,
                'sentiment_negative_ratio': 0, 'sentiment_neutral_ratio': 0}


def extract_linguistic(text: str) -> Dict[str, float]:
    """Extract linguistic and keyword features."""
    if not text or len(text) < 100:
        return {'text_length': 0, 'sentence_count': 0, 'word_count': 0, 'avg_words_per_sentence': 0,
                'avg_word_length': 0, 'uncertainty_density': 0, 'risk_density': 0, 'forward_looking_density': 0}
    
    try:
        sentences = nltk.sent_tokenize(text)
        words = [w for w in nltk.word_tokenize(text.lower()) if w.isalnum()]
        
        if not words:
            return {'text_length': len(text), 'sentence_count': len(sentences), 'word_count': 0,
                    'avg_words_per_sentence': 0, 'avg_word_length': 0, 'uncertainty_density': 0,
                    'risk_density': 0, 'forward_looking_density': 0}
        
        wc = len(words)
        return {
            'text_length': len(text),
            'sentence_count': len(sentences),
            'word_count': wc,
            'avg_words_per_sentence': wc / max(len(sentences), 1),
            'avg_word_length': sum(len(w) for w in words) / wc,
            'uncertainty_density': sum(1 for w in words if w in UNCERTAINTY_WORDS) / wc * 1000,
            'risk_density': sum(1 for w in words if w in RISK_WORDS) / wc * 1000,
            'forward_looking_density': sum(1 for w in words if w in FORWARD_WORDS) / wc * 1000,
        }
    except Exception:
        return {'text_length': len(text), 'sentence_count': 0, 'word_count': 0, 'avg_words_per_sentence': 0,
                'avg_word_length': 0, 'uncertainty_density': 0, 'risk_density': 0, 'forward_looking_density': 0}


def extract_readability(text: str) -> Dict[str, float]:
    """Calculate readability scores."""
    if not text or len(text) < 100:
        return {'flesch_reading_ease': 0, 'flesch_kincaid_grade': 0, 'fog_index': 0}
    
    try:
        sentences = nltk.sent_tokenize(text)
        words = [w for w in nltk.word_tokenize(text.lower()) if w.isalnum()]
        
        if not sentences or not words:
            return {'flesch_reading_ease': 0, 'flesch_kincaid_grade': 0, 'fog_index': 0}
        
        def syllables(word):
            count = sum(1 for i, c in enumerate(word) if c in 'aeiou' and (i == 0 or word[i-1] not in 'aeiou'))
            return max(1, count - 1 if word.endswith('e') else count)
        
        total_syl = sum(syllables(w) for w in words)
        wps = len(words) / len(sentences)
        spw = total_syl / len(words)
        complex_w = sum(1 for w in words if syllables(w) >= 3) / len(words)
        
        return {
            'flesch_reading_ease': 206.835 - 1.015 * wps - 84.6 * spw,
            'flesch_kincaid_grade': 0.39 * wps + 11.8 * spw - 15.59,
            'fog_index': 0.4 * (wps + 100 * complex_w),
        }
    except Exception:
        return {'flesch_reading_ease': 0, 'flesch_kincaid_grade': 0, 'fog_index': 0}


def process_filing(path: Path, sentiment_pipeline) -> Optional[Dict]:
    """Process a single filing to extract all features."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        sections = data.get('sections', {})
        features = {
            'ticker': data['ticker'],
            'filing_date': data['filing_date'],
            'report_date': data['report_date'],
            'cik': data['cik'],
            'company_name': data['company_name'],
        }
        
        for section in ['mda', 'risk']:
            text = sections.get(section if section != 'risk' else 'risk_factors', '')
            prefix = section + '_'
            
            for key, val in extract_sentiment(text, sentiment_pipeline).items():
                features[prefix + key] = val
            for key, val in extract_linguistic(text).items():
                features[prefix + key] = val
            for key, val in extract_readability(text).items():
                features[prefix + key] = val
        
        return features
    except Exception as e:
        print(f"[ERROR] {path}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Extract NLP features from 10-K filings")
    parser.add_argument("--skip-sentiment", action="store_true", help="Skip sentiment analysis")
    args = parser.parse_args()
    
    sentiment_pipeline = None if args.skip_sentiment else load_finbert()[0]
    
    filings = sorted(EXTRACTED_DIR.glob("*.json"))
    if not filings:
        raise SystemExit(f"No filings found in {EXTRACTED_DIR}")
    
    print(f"[INFO] Processing {len(filings)} filings")
    features = [process_filing(f, sentiment_pipeline) for f in tqdm(filings)]
    features = [f for f in features if f]
    
    df = pd.DataFrame(features).sort_values(['ticker', 'filing_date'])
    df.to_csv(FEATURES_DIR / "nlp_features.csv", index=False)
    
    print(f"\n[COMPLETE] Extracted {len(df.columns) - 5} features from {len(df)} filings")


if __name__ == "__main__":
    main()
