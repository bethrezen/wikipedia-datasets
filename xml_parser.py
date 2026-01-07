"""XML parser for Wikipedia/Wikinews dumps with streaming support."""

import bz2
import re
from typing import Iterator, Optional, Dict, Any, List, Callable
from xml.etree import ElementTree as ET
from dataclasses import dataclass
from urllib.parse import quote

from config import DatasetConfig


@dataclass
class WikiArticle:
    """Represents a parsed Wikipedia/Wikinews article."""
    id: str
    title: str
    text: str
    namespace: int
    redirect: Optional[str] = None
    timestamp: Optional[str] = None


class WikiDumpParser:
    """Streaming parser for MediaWiki XML dumps."""
    
    # MediaWiki XML namespace
    MW_NS = {"mw": "http://www.mediawiki.org/xml/export-0.10/"}
    MW_NS_LEGACY = {"mw": "http://www.mediawiki.org/xml/export-0.11/"}
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self._exclude_title_patterns = [
            re.compile(p, re.IGNORECASE) for p in config.exclude_title_patterns
        ]
        self._exclude_content_patterns = [
            re.compile(p, re.IGNORECASE) for p in config.exclude_content_patterns
        ]
    
    def parse_dump(self, dump_path: str, progress_callback: Optional[Callable[[int], None]] = None) -> Iterator[WikiArticle]:
        """Parse a Wikipedia/Wikinews XML dump file.
        
        Args:
            dump_path: Path to the .xml.bz2 dump file
            progress_callback: Optional callback for progress reporting
            
        Yields:
            WikiArticle objects for valid articles
        """
        count = 0
        
        # Open the compressed file
        if dump_path.endswith('.bz2'):
            file_handle = bz2.open(dump_path, 'rt', encoding='utf-8')
        else:
            file_handle = open(dump_path, 'r', encoding='utf-8')
        
        try:
            # Use iterparse for memory efficiency
            context = ET.iterparse(file_handle, events=('start', 'end'))
            
            # Keep track of the root to clear memory
            root = None
            
            for event, elem in context:
                # Get the root element on first 'start' event
                if event == 'start' and root is None:
                    root = elem
                    continue
                
                if event != 'end':
                    continue
                
                # Process page elements
                tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
                
                if tag == 'page':
                    article = self._parse_page_element(elem)
                    
                    if article and self._should_include(article):
                        count += 1
                        if progress_callback and count % self.config.report_every == 0:
                            progress_callback(count)
                        yield article
                    
                    # Clear element from memory
                    elem.clear()
                    
                    # Also clear the root to prevent memory buildup
                    if root is not None:
                        root.clear()
                        
        except ET.ParseError as e:
            print(f"XML parse error in {dump_path}: {e}")
            raise
        finally:
            file_handle.close()
    
    def _parse_page_element(self, page_elem: ET.Element) -> Optional[WikiArticle]:
        """Parse a single <page> element."""
        try:
            # Extract elements - try both namespace formats
            title_elem = self._find_elem(page_elem, 'title')
            id_elem = self._find_elem(page_elem, 'id')
            ns_elem = self._find_elem(page_elem, 'ns')
            redirect_elem = self._find_elem(page_elem, 'redirect')
            revision_elem = self._find_elem(page_elem, 'revision')
            
            if title_elem is None or id_elem is None:
                return None
            
            title = title_elem.text or ""
            article_id = id_elem.text or ""
            namespace = int(ns_elem.text) if ns_elem is not None and ns_elem.text else 0
            
            # Check for redirect
            redirect = None
            if redirect_elem is not None:
                redirect = redirect_elem.get('title', '')
            
            # Get text content
            text = ""
            timestamp = None
            if revision_elem is not None:
                text_elem = self._find_elem(revision_elem, 'text')
                timestamp_elem = self._find_elem(revision_elem, 'timestamp')
                if text_elem is not None:
                    text = text_elem.text or ""
                if timestamp_elem is not None:
                    timestamp = timestamp_elem.text
            
            return WikiArticle(
                id=article_id,
                title=title,
                text=text,
                namespace=namespace,
                redirect=redirect,
                timestamp=timestamp
            )
            
        except Exception as e:
            # Log but don't fail on individual articles
            return None
    
    def _find_elem(self, parent: ET.Element, tag: str) -> Optional[ET.Element]:
        """Find child element with or without namespace."""
        # Try without namespace first (faster)
        elem = parent.find(tag)
        if elem is not None:
            return elem
        
        # Try with MediaWiki namespace
        for ns in [self.MW_NS, self.MW_NS_LEGACY]:
            elem = parent.find(f"mw:{tag}", ns)
            if elem is not None:
                return elem
        
        # Try finding with any namespace
        for child in parent:
            child_tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
            if child_tag == tag:
                return child
        
        return None
    
    def _should_include(self, article: WikiArticle) -> bool:
        """Check if article should be included based on config filters."""
        # Check namespace
        if article.namespace not in self.config.allowed_namespaces:
            return False
        
        # Skip redirects
        if article.redirect:
            return False
        
        # Check title patterns
        for pattern in self._exclude_title_patterns:
            if pattern.search(article.title):
                return False
        
        # Check content patterns
        for pattern in self._exclude_content_patterns:
            if pattern.search(article.text):
                return False
        
        # Check minimum text length (raw text, will be rechecked after cleaning)
        if len(article.text) < self.config.min_text_length:
            return False
        
        return True


def build_wiki_url(title: str, base_url: str) -> str:
    """Build Wikipedia/Wikinews URL from title."""
    # Replace spaces with underscores, URL-encode special characters
    encoded_title = quote(title.replace(' ', '_'), safe='/:@')
    return base_url + encoded_title


def iter_articles_from_dump(
    dump_path: str,
    config: DatasetConfig,
    progress_callback: Optional[Callable[[int], None]] = None
) -> Iterator[WikiArticle]:
    """Convenience function to iterate over articles in a dump."""
    parser = WikiDumpParser(config)
    yield from parser.parse_dump(dump_path, progress_callback)


def chunk_iterator(
    iterator: Iterator[Any],
    chunk_size: int
) -> Iterator[List[Any]]:
    """Split an iterator into chunks of specified size."""
    chunk = []
    for item in iterator:
        chunk.append(item)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:  # Don't forget the last partial chunk
        yield chunk
