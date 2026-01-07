"""Configuration for Wikipedia/Wikinews dataset builder."""

from dataclasses import dataclass, field
from typing import Optional, Set
import os


@dataclass
class DatasetConfig:
    """Configuration for dataset building."""
    
    # Input paths
    ruwiki_dump: str = "dumps/ruwiki-latest-pages-articles.xml.bz2"
    ruwikinews_dump: str = "dumps/ruwikinews-latest-pages-articles.xml.bz2"
    
    # Output paths
    output_dir: str = "output"
    output_name: str = "ruwiki_ruwikinews"
    
    # Processing settings
    num_workers: int = field(default_factory=lambda: max(1, (os.cpu_count() or 4) - 1))
    batch_size: int = 2000
    chunk_size: int = 200  # Articles per chunk for multiprocessing
    
    # Filtering settings
    min_text_length: int = 256  # Minimum bytes of cleaned text
    max_text_length: Optional[int] = None  # Optional maximum length
    
    # Namespaces to include (0 = main articles)
    # Wikipedia namespaces: 0=Main, 1=Talk, 2=User, etc.
    allowed_namespaces: Set[int] = field(default_factory=lambda: {0})
    
    # Title patterns to exclude (regex patterns)
    # Russian patterns
    exclude_title_patterns: list = field(default_factory=lambda: [
        r'^Шаблон:',           # Templates (ru)
        r'^Категория:',        # Categories (ru)
        r'^Файл:',             # Files (ru)
        r'^Изображение:',      # Images (ru, old)
        r'^Портал:',           # Portals (ru)
        r'^Проект:',           # Projects (ru)
        r'^Модуль:',           # Modules (ru)
        r'^Участник:',         # Users (ru)
        r'^Обсуждение',        # Talk pages (ru)
        r'^Справка:',          # Help pages (ru)
        r'^Википедия:',        # Wikipedia meta pages (ru)
        r'^Инкубатор:',        # Incubator (ru)
        r'^Арбитраж:',         # Arbitration (ru)
        r'^\d{1,2}\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)$',  # Date pages (ru)
        r'^Список ',           # List pages (ru)
        # English patterns
        r'^Template:',         # Templates (en)
        r'^Category:',         # Categories (en)
        r'^File:',             # Files (en)
        r'^Image:',            # Images (en, old)
        r'^Portal:',           # Portals (en)
        r'^Project:',          # Projects (en)
        r'^Module:',           # Modules (en)
        r'^User:',             # Users (en)
        r'^Talk:',             # Talk pages (en)
        r'^Help:',             # Help pages (en)
        r'^Wikipedia:',        # Wikipedia meta pages (en)
        r'^Wikinews:',         # Wikinews meta pages (en)
        r'^MediaWiki:',        # MediaWiki pages
        r'^Draft:',            # Draft pages (en)
        r'^TimedText:',        # Timed text (en)
        r'^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}$',  # Date pages (en)
        r'^List of ',          # List pages (en)
    ])
    
    # Content patterns to exclude (articles containing these are likely not useful)
    exclude_content_patterns: list = field(default_factory=lambda: [
        r'#REDIRECT',          # Redirects (en)
        r'#ПЕРЕНАПРАВЛЕНИЕ',   # Redirects (ru)
        r'{{db-',              # Deletion templates
        r'{{к удалению',       # Marked for deletion (ru)
        r'{{удалить',          # Delete template (ru)
        r'{{disambig',         # Disambiguation (en)
        r'{{disambiguation',   # Disambiguation (en, alt)
        r'{{неоднозначность',  # Disambiguation (ru)
        r'{{значения',         # Meanings/disambiguation (ru)
        r'{{stub',             # Stub articles (en)
        r'{{geo-stub',         # Geo stub (en)
        r'{{bio-stub',         # Bio stub (en)
    ])
    
    # Wikinews-specific settings
    wikinews_date_templates: list = field(default_factory=lambda: [
        r'{{дата\|([^}]+)}}',           # Russian date template
        r'{{date\|([^}]+)}}',           # Generic date template
        r'{{publish\|([^}]+)}}',        # English publish date
        r'{{Date\|([^}]+)}}',           # English date (capitalized)
    ])
    
    # Base URLs
    wiki_base_url: str = "https://ru.wikipedia.org/wiki/"
    wikinews_base_url: str = "https://ru.wikinews.org/wiki/"
    
    # Progress reporting
    report_every: int = 10000  # Report progress every N articles
    
    def __post_init__(self):
        """Validate configuration."""
        if self.min_text_length < 0:
            raise ValueError("min_text_length must be non-negative")
        if self.num_workers < 1:
            self.num_workers = 1
        if self.chunk_size < 1:
            self.chunk_size = 1


# Default configuration
DEFAULT_CONFIG = DatasetConfig()
