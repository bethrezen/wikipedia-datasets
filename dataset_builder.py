"""Dataset builder with multiprocessing support."""

import os
import sys
import json
from typing import Dict, Any, List, Optional, Iterator, Tuple
from multiprocessing import Pool, cpu_count
from functools import partial
from dataclasses import asdict
import pickle

from tqdm import tqdm

from config import DatasetConfig, DEFAULT_CONFIG
from xml_parser import WikiArticle, WikiDumpParser, build_wiki_url, chunk_iterator
from text_cleaner import TextCleaner, extract_news_date, format_news_date_readable, clean_wikitext


# Global cleaner for multiprocessing (initialized per worker)
_worker_cleaner: Optional[TextCleaner] = None


def _init_worker():
    """Initialize worker process with cleaner."""
    global _worker_cleaner
    _worker_cleaner = TextCleaner()


def process_article(
    article: WikiArticle,
    is_news: bool,
    base_url: str,
    min_length: int,
    max_length: Optional[int],
    include_date_in_text: bool = True
) -> Optional[Dict[str, Any]]:
    """Process a single article into dataset format.
    
    Args:
        article: WikiArticle to process
        is_news: Whether this is a wikinews article
        base_url: Base URL for building article URLs
        min_length: Minimum cleaned text length
        max_length: Maximum cleaned text length (optional)
        include_date_in_text: Whether to prepend date to news text
    
    Returns:
        Dictionary with dataset columns or None if filtered out
    """
    global _worker_cleaner
    
    # Use global cleaner or create one
    cleaner = _worker_cleaner or TextCleaner()
    
    # Clean the text
    cleaned_text = cleaner.clean(article.text)
    
    # Check length after cleaning
    text_bytes = len(cleaned_text.encode('utf-8'))
    if text_bytes < min_length:
        return None
    if max_length and text_bytes > max_length:
        return None
    
    # Skip empty or very short articles
    if not cleaned_text or len(cleaned_text.strip()) < 50:
        return None
    
    # Build URL
    url = build_wiki_url(article.title, base_url)
    
    # Handle news date
    news_date = None
    if is_news:
        news_date = extract_news_date(article.text, article.title)
    
    # Build final text
    if is_news and news_date and include_date_in_text:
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
        'length': len(cleaned_text),
    }
    
    # Add news-specific fields only for news articles
    if is_news:
        result['news_date'] = news_date
        # Extract year from news_date
        if news_date:
            try:
                result['year'] = int(news_date.split('-')[0])
            except (ValueError, IndexError):
                result['year'] = None
        else:
            result['year'] = None
    
    return result


def process_articles_chunk(
    articles_data: List[Tuple[str, str, str, int, Optional[str]]],
    is_news: bool,
    base_url: str,
    min_length: int,
    max_length: Optional[int]
) -> List[Dict[str, Any]]:
    """Process a chunk of articles (for multiprocessing).
    
    Args:
        articles_data: List of tuples (id, title, text, namespace, redirect)
        is_news: Whether these are news articles
        base_url: Base URL
        min_length: Minimum length
        max_length: Maximum length
    
    Returns:
        List of processed article dictionaries
    """
    global _worker_cleaner
    if _worker_cleaner is None:
        _worker_cleaner = TextCleaner()
    
    results = []
    for article_id, title, text, namespace, redirect in articles_data:
        article = WikiArticle(
            id=article_id,
            title=title,
            text=text,
            namespace=namespace,
            redirect=redirect
        )
        result = process_article(
            article, is_news, base_url, min_length, max_length
        )
        if result:
            results.append(result)
    
    return results


class DatasetBuilder:
    """Build HuggingFace datasets from Wikipedia/Wikinews dumps."""
    
    def __init__(self, config: Optional[DatasetConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.parser = WikiDumpParser(self.config)
        self.cleaner = TextCleaner()
    
    def _collect_articles_generator(
        self,
        dump_path: str,
        is_news: bool = False,
        desc: str = "Parsing"
    ) -> Iterator[Dict[str, Any]]:
        """Generator that yields processed articles one by one (single-threaded)."""
        base_url = self.config.wikinews_base_url if is_news else self.config.wiki_base_url
        
        count = 0
        processed = 0
        
        with tqdm(desc=desc, unit=" articles") as pbar:
            for article in self.parser.parse_dump(dump_path):
                count += 1
                
                result = process_article(
                    article,
                    is_news=is_news,
                    base_url=base_url,
                    min_length=self.config.min_text_length,
                    max_length=self.config.max_text_length
                )
                
                if result:
                    processed += 1
                    yield result
                
                pbar.update(1)
                if count % 10000 == 0:
                    pbar.set_postfix({
                        'parsed': count,
                        'kept': processed,
                        'rate': f"{processed/count*100:.1f}%"
                    })
        
        print(f"Processed {count} articles, kept {processed} ({processed/count*100:.1f}%)")
    
    def _collect_articles_multiprocess(
        self,
        dump_path: str,
        is_news: bool = False,
        desc: str = "Parsing"
    ) -> List[Dict[str, Any]]:
        """Collect and process articles using multiprocessing with streaming batches.
        
        Memory-efficient: reads and processes in chunks instead of loading all into RAM.
        """
        base_url = self.config.wikinews_base_url if is_news else self.config.wiki_base_url
        chunk_size = self.config.chunk_size
        
        # Prepare partial function with fixed arguments
        process_func = partial(
            process_articles_chunk,
            is_news=is_news,
            base_url=base_url,
            min_length=self.config.min_text_length,
            max_length=self.config.max_text_length
        )
        
        print(f"Processing with {self.config.num_workers} workers (batch size: {chunk_size})...")
        
        results = []
        total_read = 0
        chunks_processed = 0
        current_chunk = []
        pending_futures = []
        
        with Pool(processes=self.config.num_workers, initializer=_init_worker) as pool:
            with tqdm(desc=desc, unit=" articles") as pbar:
                for article in self.parser.parse_dump(dump_path):
                    # Add to current chunk
                    current_chunk.append((
                        article.id,
                        article.title,
                        article.text,
                        article.namespace,
                        article.redirect
                    ))
                    total_read += 1
                    pbar.update(1)
                    
                    # When chunk is full, submit for processing
                    if len(current_chunk) >= chunk_size:
                        # Submit chunk to pool
                        future = pool.apply_async(process_func, (current_chunk,))
                        pending_futures.append(future)
                        current_chunk = []
                        
                        # Collect completed results to free memory
                        still_pending = []
                        for f in pending_futures:
                            if f.ready():
                                results.extend(f.get())
                                chunks_processed += 1
                            else:
                                still_pending.append(f)
                        pending_futures = still_pending
                        
                        # Update progress
                        pbar.set_postfix({
                            'read': total_read,
                            'kept': len(results),
                            'chunks': chunks_processed
                        })
                
                # Process remaining articles in last chunk
                if current_chunk:
                    future = pool.apply_async(process_func, (current_chunk,))
                    pending_futures.append(future)
                
                # Wait for all remaining futures
                for f in pending_futures:
                    results.extend(f.get())
                    chunks_processed += 1
        
        kept_pct = len(results) / total_read * 100 if total_read > 0 else 0
        print(f"Processed {total_read} articles in {chunks_processed} chunks, kept {len(results)} ({kept_pct:.1f}%)")
        return results
    
    def build_wiki_dataset(self, use_multiprocessing: bool = True) -> List[Dict[str, Any]]:
        """Build dataset from ruwiki dump."""
        dump_path = self.config.ruwiki_dump
        
        if not os.path.exists(dump_path):
            raise FileNotFoundError(f"Wikipedia dump not found: {dump_path}")
        
        print(f"\n{'='*60}")
        print(f"Processing Russian Wikipedia: {dump_path}")
        print(f"{'='*60}\n")
        
        if use_multiprocessing and self.config.num_workers > 1:
            return self._collect_articles_multiprocess(
                dump_path, is_news=False, desc="Wikipedia"
            )
        else:
            return list(self._collect_articles_generator(
                dump_path, is_news=False, desc="Wikipedia"
            ))
    
    def build_wikinews_dataset(self, use_multiprocessing: bool = True) -> List[Dict[str, Any]]:
        """Build dataset from ruwikinews dump."""
        dump_path = self.config.ruwikinews_dump
        
        if not os.path.exists(dump_path):
            raise FileNotFoundError(f"Wikinews dump not found: {dump_path}")
        
        print(f"\n{'='*60}")
        print(f"Processing Russian Wikinews: {dump_path}")
        print(f"{'='*60}\n")
        
        if use_multiprocessing and self.config.num_workers > 1:
            return self._collect_articles_multiprocess(
                dump_path, is_news=True, desc="Wikinews"
            )
        else:
            return list(self._collect_articles_generator(
                dump_path, is_news=True, desc="Wikinews"
            ))
    
    def build_combined_dataset(self, use_multiprocessing: bool = True) -> List[Dict[str, Any]]:
        """Build combined dataset from both dumps."""
        all_articles = []
        
        # Process Wikipedia
        if os.path.exists(self.config.ruwiki_dump):
            wiki_articles = self.build_wiki_dataset(use_multiprocessing)
            # Add source column
            for article in wiki_articles:
                article['source'] = 'wikipedia'
            all_articles.extend(wiki_articles)
        
        # Process Wikinews
        if os.path.exists(self.config.ruwikinews_dump):
            news_articles = self.build_wikinews_dataset(use_multiprocessing)
            # Add source column
            for article in news_articles:
                article['source'] = 'wikinews'
            all_articles.extend(news_articles)
        
        print(f"\n{'='*60}")
        print(f"Total articles: {len(all_articles)}")
        print(f"{'='*60}\n")
        
        return all_articles
    
    def save_to_jsonl(self, articles: List[Dict[str, Any]], output_path: str):
        """Save articles to JSONL format."""
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for article in tqdm(articles, desc="Writing JSONL"):
                f.write(json.dumps(article, ensure_ascii=False) + '\n')
        
        print(f"Saved {len(articles)} articles to {output_path}")
    
    def save_to_parquet(self, articles: List[Dict[str, Any]], output_path: str):
        """Save articles to Parquet format (requires pyarrow)."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            print("pyarrow not installed. Install with: pip install pyarrow")
            print("Falling back to JSONL format...")
            self.save_to_jsonl(articles, output_path.replace('.parquet', '.jsonl'))
            return
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # Convert to columnar format
        columns = {
            'id': [],
            'title': [],
            'url': [],
            'text': [],
            'length': [],
        }
        
        # Check if optional columns exist
        has_source = articles and 'source' in articles[0]
        has_news_date = articles and 'news_date' in articles[0]
        has_year = articles and 'year' in articles[0]
        
        if has_source:
            columns['source'] = []
        if has_news_date:
            columns['news_date'] = []
        if has_year:
            columns['year'] = []
        
        for article in articles:
            columns['id'].append(article['id'])
            columns['title'].append(article['title'])
            columns['url'].append(article['url'])
            columns['text'].append(article['text'])
            columns['length'].append(article.get('length', len(article['text'])))
            if has_source:
                columns['source'].append(article.get('source', 'unknown'))
            if has_news_date:
                columns['news_date'].append(article.get('news_date'))
            if has_year:
                columns['year'].append(article.get('year'))
        
        table = pa.table(columns)
        pq.write_table(table, output_path, compression='snappy')
        
        print(f"Saved {len(articles)} articles to {output_path}")
    
    def create_hf_dataset(self, articles: List[Dict[str, Any]]):
        """Create HuggingFace Dataset from articles."""
        try:
            from datasets import Dataset, Features, Value
        except ImportError:
            print("datasets library not installed. Install with: pip install datasets")
            return None
        
        # Define features based on what columns exist
        feature_dict = {
            'id': Value('string'),
            'title': Value('string'),
            'url': Value('string'),
            'text': Value('string'),
            'length': Value('int32'),
        }
        
        # Add optional columns if they exist
        has_news_date = articles and 'news_date' in articles[0]
        has_year = articles and 'year' in articles[0]
        has_source = articles and 'source' in articles[0]
        
        if has_news_date:
            feature_dict['news_date'] = Value('string')
        if has_year:
            feature_dict['year'] = Value('int32')
        if has_source:
            feature_dict['source'] = Value('string')
        
        features = Features(feature_dict)
        
        # Check for source column
        if articles and 'source' in articles[0]:
            features['source'] = Value('string')
        
        # Create dataset
        ds = Dataset.from_list(articles, features=features)
        
        return ds


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Build HuggingFace dataset from Russian Wikipedia and Wikinews dumps"
    )
    parser.add_argument(
        '--wiki-dump', 
        default='dumps/ruwiki-latest-pages-articles.xml.bz2',
        help='Path to ruwiki dump file'
    )
    parser.add_argument(
        '--news-dump',
        default='dumps/ruwikinews-latest-pages-articles.xml.bz2',
        help='Path to ruwikinews dump file'
    )
    parser.add_argument(
        '--output-dir',
        default='output',
        help='Output directory'
    )
    parser.add_argument(
        '--output-format',
        choices=['jsonl', 'parquet', 'hf'],
        default='parquet',
        help='Output format'
    )
    parser.add_argument(
        '--min-length',
        type=int,
        default=256,
        help='Minimum text length in bytes'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of worker processes (default: CPU count - 1)'
    )
    parser.add_argument(
        '--no-multiprocessing',
        action='store_true',
        help='Disable multiprocessing'
    )
    parser.add_argument(
        '--wiki-only',
        action='store_true',
        help='Process only Wikipedia'
    )
    parser.add_argument(
        '--news-only',
        action='store_true',
        help='Process only Wikinews'
    )
    parser.add_argument(
        '--push-to-hub',
        type=str,
        default=None,
        help='Push to HuggingFace Hub (format: username/dataset-name)'
    )
    
    args = parser.parse_args()
    
    # Build config
    config = DatasetConfig(
        ruwiki_dump=args.wiki_dump,
        ruwikinews_dump=args.news_dump,
        output_dir=args.output_dir,
        min_text_length=args.min_length,
        num_workers=args.workers or max(1, (cpu_count() or 4) - 1)
    )
    
    # Create builder
    builder = DatasetBuilder(config)
    
    # Determine what to process
    use_mp = not args.no_multiprocessing
    
    if args.wiki_only:
        articles = builder.build_wiki_dataset(use_multiprocessing=use_mp)
    elif args.news_only:
        articles = builder.build_wikinews_dataset(use_multiprocessing=use_mp)
    else:
        articles = builder.build_combined_dataset(use_multiprocessing=use_mp)
    
    if not articles:
        print("No articles processed!")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save based on format
    if args.output_format == 'jsonl':
        output_path = os.path.join(args.output_dir, 'dataset.jsonl')
        builder.save_to_jsonl(articles, output_path)
    elif args.output_format == 'parquet':
        output_path = os.path.join(args.output_dir, 'dataset.parquet')
        builder.save_to_parquet(articles, output_path)
    elif args.output_format == 'hf':
        ds = builder.create_hf_dataset(articles)
        if ds:
            output_path = os.path.join(args.output_dir, 'dataset')
            ds.save_to_disk(output_path)
            print(f"Saved HuggingFace dataset to {output_path}")
            
            # Push to hub if requested
            if args.push_to_hub:
                print(f"Pushing to HuggingFace Hub: {args.push_to_hub}")
                ds.push_to_hub(args.push_to_hub)
    
    # Print stats
    print("\n" + "="*60)
    print("Dataset Statistics:")
    print("="*60)
    print(f"Total articles: {len(articles)}")
    
    # Count by source if available
    if articles and 'source' in articles[0]:
        sources = {}
        for a in articles:
            src = a.get('source', 'unknown')
            sources[src] = sources.get(src, 0) + 1
        for src, count in sorted(sources.items()):
            print(f"  {src}: {count}")
    
    # Calculate text stats
    text_lengths = [len(a['text'].encode('utf-8')) for a in articles]
    total_bytes = sum(text_lengths)
    avg_length = total_bytes / len(articles) if articles else 0
    
    print(f"\nText statistics:")
    print(f"  Total size: {total_bytes / 1024 / 1024:.1f} MB")
    print(f"  Average length: {avg_length:.0f} bytes")
    print(f"  Min length: {min(text_lengths):.0f} bytes")
    print(f"  Max length: {max(text_lengths):.0f} bytes")
    
    # Count news with dates
    news_with_dates = sum(1 for a in articles if a.get('news_date'))
    if news_with_dates:
        print(f"\nNews articles with dates: {news_with_dates}")


if __name__ == '__main__':
    main()
