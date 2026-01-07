"""
Alternative streaming implementation for very large dumps.

This module provides a generator-based approach that uses less memory
by processing articles one at a time and streaming directly to output.
Useful when the full dataset doesn't fit in memory.
"""

import os
import json
from typing import Iterator, Dict, Any, Optional
from multiprocessing import Pool, Queue, Process
from queue import Empty
import threading

from tqdm import tqdm

from config import DatasetConfig, DEFAULT_CONFIG
from xml_parser import WikiDumpParser, WikiArticle, build_wiki_url
from text_cleaner import TextCleaner, extract_news_date, format_news_date_readable


def article_generator(
    dump_path: str,
    config: DatasetConfig,
    is_news: bool = False
) -> Iterator[Dict[str, Any]]:
    """Generate processed articles from dump.
    
    Memory-efficient single-threaded generator.
    
    Args:
        dump_path: Path to XML dump
        config: Dataset configuration
        is_news: Whether processing wikinews
        
    Yields:
        Processed article dictionaries
    """
    parser = WikiDumpParser(config)
    cleaner = TextCleaner()
    base_url = config.wikinews_base_url if is_news else config.wiki_base_url
    
    for article in parser.parse_dump(dump_path):
        # Clean text
        cleaned_text = cleaner.clean(article.text)
        
        # Check length
        text_bytes = len(cleaned_text.encode('utf-8'))
        if text_bytes < config.min_text_length:
            continue
        if config.max_text_length and text_bytes > config.max_text_length:
            continue
        
        # Skip very short
        if not cleaned_text or len(cleaned_text.strip()) < 50:
            continue
        
        # Build URL
        url = build_wiki_url(article.title, base_url)
        
        # Handle news date
        news_date = None
        if is_news:
            news_date = extract_news_date(article.text, article.title)
        
        # Build final text
        if is_news and news_date:
            readable_date = format_news_date_readable(news_date)
            full_text = f"{readable_date}\n\n{article.title}\n\n{cleaned_text}"
        else:
            full_text = f"{article.title}\n\n{cleaned_text}"
        
        # Build result dict
        result = {
            'id': article.id,
            'title': article.title,
            'url': url,
            'text': full_text,
        }
        
        # Add news_date only for news articles
        if is_news:
            result['news_date'] = news_date
        
        yield result


def combined_generator(config: DatasetConfig) -> Iterator[Dict[str, Any]]:
    """Generate articles from both Wikipedia and Wikinews."""
    
    # Wikipedia
    if os.path.exists(config.ruwiki_dump):
        print(f"Processing Wikipedia: {config.ruwiki_dump}")
        for article in article_generator(config.ruwiki_dump, config, is_news=False):
            article['source'] = 'wikipedia'
            # Ensure consistent schema for combined datasets
            if 'news_date' not in article:
                article['news_date'] = None
            yield article
    
    # Wikinews
    if os.path.exists(config.ruwikinews_dump):
        print(f"Processing Wikinews: {config.ruwikinews_dump}")
        for article in article_generator(config.ruwikinews_dump, config, is_news=True):
            article['source'] = 'wikinews'
            yield article


def stream_to_jsonl(
    generator: Iterator[Dict[str, Any]],
    output_path: str,
    show_progress: bool = True
) -> int:
    """Stream articles directly to JSONL file.
    
    Args:
        generator: Article generator
        output_path: Output file path
        show_progress: Whether to show progress bar
        
    Returns:
        Number of articles written
    """
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    
    count = 0
    pbar = tqdm(desc="Writing articles", unit=" articles") if show_progress else None
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for article in generator:
            f.write(json.dumps(article, ensure_ascii=False) + '\n')
            count += 1
            if pbar:
                pbar.update(1)
    
    if pbar:
        pbar.close()
    
    return count


def stream_to_parquet_batched(
    generator: Iterator[Dict[str, Any]],
    output_path: str,
    batch_size: int = 10000,
    show_progress: bool = True
) -> int:
    """Stream articles to Parquet in batches.
    
    Writes batches to temporary files, then combines them.
    More memory-efficient than loading all at once.
    
    Args:
        generator: Article generator
        output_path: Output file path
        batch_size: Number of articles per batch
        show_progress: Whether to show progress bar
        
    Returns:
        Number of articles written
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow not installed. Falling back to JSONL.")
        return stream_to_jsonl(generator, output_path.replace('.parquet', '.jsonl'), show_progress)
    
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    
    count = 0
    batch = []
    temp_files = []
    pbar = tqdm(desc="Processing articles", unit=" articles") if show_progress else None
    
    def write_batch(articles, batch_num):
        """Write a batch to a temporary parquet file."""
        columns = {
            'id': [a['id'] for a in articles],
            'title': [a['title'] for a in articles],
            'url': [a['url'] for a in articles],
            'text': [a['text'] for a in articles],
        }
        # Add optional columns only if they exist
        if articles and 'news_date' in articles[0]:
            columns['news_date'] = [a.get('news_date') for a in articles]
        if articles and 'source' in articles[0]:
            columns['source'] = [a.get('source', '') for a in articles]
        
        table = pa.table(columns)
        temp_path = f"{output_path}.part{batch_num:05d}"
        pq.write_table(table, temp_path, compression='snappy')
        return temp_path
    
    batch_num = 0
    for article in generator:
        batch.append(article)
        count += 1
        
        if pbar:
            pbar.update(1)
        
        if len(batch) >= batch_size:
            temp_path = write_batch(batch, batch_num)
            temp_files.append(temp_path)
            batch = []
            batch_num += 1
    
    # Write remaining batch
    if batch:
        temp_path = write_batch(batch, batch_num)
        temp_files.append(temp_path)
    
    if pbar:
        pbar.close()
    
    # Combine all temp files
    if temp_files:
        print(f"Combining {len(temp_files)} batches...")
        tables = [pq.read_table(f) for f in temp_files]
        combined = pa.concat_tables(tables)
        pq.write_table(combined, output_path, compression='snappy')
        
        # Clean up temp files
        for f in temp_files:
            os.remove(f)
    
    return count


def create_hf_dataset_streaming(config: DatasetConfig):
    """Create HuggingFace dataset using streaming/generator approach.
    
    This uses Dataset.from_generator which is memory-efficient.
    """
    try:
        from datasets import Dataset, Features, Value, IterableDataset
    except ImportError:
        print("datasets library not installed")
        return None
    
    # Define features
    features = Features({
        'id': Value('string'),
        'title': Value('string'),
        'url': Value('string'),
        'text': Value('string'),
        'news_date': Value('string'),
        'source': Value('string'),
    })
    
    def gen():
        yield from combined_generator(config)
    
    # Create dataset from generator
    ds = Dataset.from_generator(gen, features=features)
    
    return ds


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Streaming dataset builder")
    parser.add_argument('--output', default='output/dataset_streaming.parquet')
    parser.add_argument('--format', choices=['jsonl', 'parquet'], default='parquet')
    parser.add_argument('--min-length', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=10000)
    
    args = parser.parse_args()
    
    config = DatasetConfig(min_text_length=args.min_length)
    generator = combined_generator(config)
    
    if args.format == 'jsonl':
        count = stream_to_jsonl(generator, args.output)
    else:
        count = stream_to_parquet_batched(generator, args.output, args.batch_size)
    
    print(f"\nWrote {count} articles to {args.output}")
