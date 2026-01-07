"""Text cleaning utilities for Wikipedia/Wikinews content."""

import re
from typing import Optional, Tuple, List
import html

# Try to import mwparserfromhell, fall back to regex-based cleaning
try:
    import mwparserfromhell as mwp
    HAS_MWP = True
except ImportError:
    HAS_MWP = False
    print("Warning: mwparserfromhell not installed. Using regex-based cleaning (less accurate).")


class TextCleaner:
    """Clean Wikipedia/Wikinews wikitext for LLM pretraining."""
    
    def __init__(self):
        # Precompile regex patterns for performance
        self._patterns = {
            # Remove categories
            'categories': re.compile(r'\[\[Категория:[^\]]*\]\]', re.IGNORECASE),
            'categories_en': re.compile(r'\[\[Category:[^\]]*\]\]', re.IGNORECASE),
            
            # Remove file/image links
            'files': re.compile(r'\[\[(Файл|File|Изображение|Image):[^\]]*\]\]', re.IGNORECASE),
            
            # Remove interwiki links
            'interwiki': re.compile(r'\[\[[a-z]{2,3}:[^\]]*\]\]'),
            
            # Remove references
            'references': re.compile(r'<ref[^>]*>.*?</ref>', re.DOTALL | re.IGNORECASE),
            'ref_self_closing': re.compile(r'<ref[^/]*/>', re.IGNORECASE),
            'ref_brackets': re.compile(r'\[\d+\]'),
            
            # Remove HTML comments
            'comments': re.compile(r'<!--.*?-->', re.DOTALL),
            
            # Remove HTML tags but keep content
            'html_tags': re.compile(r'<(?!br)[^>]+>', re.IGNORECASE),
            
            # Remove tables
            'tables': re.compile(r'\{\|.*?\|\}', re.DOTALL),
            
            # Remove templates (basic pattern for fallback)
            'templates_simple': re.compile(r'\{\{[^{}]*\}\}'),
            
            # Remove gallery
            'gallery': re.compile(r'<gallery[^>]*>.*?</gallery>', re.DOTALL | re.IGNORECASE),
            
            # Remove nowiki
            'nowiki': re.compile(r'<nowiki>.*?</nowiki>', re.DOTALL | re.IGNORECASE),
            
            # Remove math
            'math': re.compile(r'<math[^>]*>.*?</math>', re.DOTALL | re.IGNORECASE),
            
            # Remove source/syntaxhighlight code blocks
            'source': re.compile(r'<(source|syntaxhighlight)[^>]*>.*?</(source|syntaxhighlight)>', re.DOTALL | re.IGNORECASE),
            
            # Remove timeline charts (EasyTimeline markup)
            'timeline': re.compile(r'<timeline[^>]*>.*?</timeline>', re.DOTALL | re.IGNORECASE),
            
            # Clean wikilinks - keep display text
            'wikilinks': re.compile(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]'),
            
            # Clean external links
            'external_links_labeled': re.compile(r'\[https?://[^\s\]]+\s+([^\]]+)\]'),
            'external_links_bare': re.compile(r'\[https?://[^\s\]]+\]'),
            'external_urls': re.compile(r'https?://\S+'),
            
            # Remove bold/italic markers
            'bold_italic': re.compile(r"'{2,5}"),
            
            # Remove section markers
            'section_markers': re.compile(r'^={2,6}\s*(.+?)\s*={2,6}\s*$', re.MULTILINE),
            
            # Multiple newlines
            'multiple_newlines': re.compile(r'\n{3,}'),
            
            # Multiple spaces
            'multiple_spaces': re.compile(r'[ \t]{2,}'),
            
            # Leading/trailing whitespace per line
            'line_whitespace': re.compile(r'^[ \t]+|[ \t]+$', re.MULTILINE),
            
            # Empty bullet points
            'empty_bullets': re.compile(r'^\s*[\*#:;]+\s*$', re.MULTILINE),
            
            # Pipe characters (table remnants)
            'pipes': re.compile(r'\|+'),
            
            # Curly braces (template remnants)
            'braces': re.compile(r'[{}]+'),
            
            # Magic words
            'magic_words': re.compile(r'__[A-Z]+__'),
            
            # Unicode control characters
            'control_chars': re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]'),
            
            # Table row/cell markers and attributes  
            'table_markers': re.compile(r'^\s*[\!\|\-]+\s*(?:align|bgcolor|colspan|rowspan|style|class|width|height|scope|valign)\s*=\s*"?[^"\n]*"?\s*(?:\d+)?\s*$', re.MULTILINE),
            # Wiki table row separators like |- or |----- but NOT markdown separators like |---|---|
            'table_row_start': re.compile(r'^\s*\|-+\s*(?:bgcolor\s*=\s*"[^"]*")?\s*$', re.MULTILINE),
            # Lines starting with ! followed by attributes or just headers
            'table_header_lines': re.compile(r'^\s*!+\s*(?:(?:align|bgcolor|style|class|scope)\s*=\s*"?[^"|\n]*"?\s*)*[|\s]*(?:\d+)?\s*$', re.MULTILINE),
            # Table cell markers like !№ !Имя etc
            'table_cell_markers': re.compile(r'^\s*!+', re.MULTILINE),
            
            # HTML br tags
            'br_tags': re.compile(r'<br\s*/?>', re.IGNORECASE),
            
            # Reference/Sources sections (Russian and English)
            # Matches section header and everything until next section or end
            'sources_section': re.compile(
                r'={2,6}\s*(?:Источники|Источник|Примечания|Ссылки|См\.?\s*также|'
                r'References|Sources|Notes|See\s+also|External\s+links|'
                r'Further\s+reading|Bibliography)\s*={2,6}'
                r'.*?(?=\n={2,6}[^=]|\Z)',
                re.DOTALL | re.IGNORECASE
            ),
            
            # Standalone source headers without == markers (at end of article)
            'sources_standalone': re.compile(
                r'^\s*(?:Источники?|Ссылки|См\.?\s*также|References|Sources|See\s+also)\s*$'
                r'.*?(?=\n\n[А-ЯA-Z]|\Z)',
                re.DOTALL | re.MULTILINE | re.IGNORECASE
            ),
            
            # Empty parentheses (with optional whitespace inside)
            'empty_parens': re.compile(r'\(\s*\)'),
            
            # Wiki table pattern for extraction - match from {| to |} on its own line
            'wiki_table': re.compile(r'\{\|.*?\|\}', re.DOTALL),
        }
    
    def _convert_wiki_table_to_markdown(self, table_match: re.Match) -> str:
        """Convert a wiki table to markdown format."""
        table_content = table_match.group(0)
        
        # Check if this is a layout/image table (not a data table)
        all_lines = [l.strip() for l in table_content.split('\n')]
        # Filter out table structure lines
        content_lines = [l for l in all_lines if l and not l.startswith('{|') and not l.startswith('|}') and not l.startswith('|-')]
        
        # Count actual cell starts - lines starting with | or ! that have content
        cell_starts = []
        for l in content_lines:
            if l.startswith('|') or l.startswith('!'):
                # Get the actual cell content (after the marker)
                content = l[1:].strip()
                if content:  # Has actual content
                    cell_starts.append(l)
        
        # Check if this is a single-cell table (image or content wrapper)
        if len(cell_starts) == 1:
            # Find where the cell content starts and extract everything
            cell_content_parts = []
            in_cell = False
            for line in all_lines:
                if line.startswith('{|') or line.startswith('|}') or line.startswith('|-'):
                    continue
                if (line.startswith('|') or line.startswith('!')) and not in_cell:
                    in_cell = True
                    # For single-cell tables, just take everything after the initial |
                    # Don't try to strip attributes as that messes up [[Файл:...|...]]
                    cell_content_parts.append(line[1:].strip())
                elif in_cell:
                    # Continuation lines
                    cell_content_parts.append(line)
            
            full_cell_content = '\n'.join(cell_content_parts)
            
            # Check if it's only images - use a pattern that matches full image links
            temp_content = full_cell_content
            temp_content = re.sub(r'\[\[(Файл|File|Image|Изображение):[^\]]*\]\]', '', temp_content, flags=re.IGNORECASE)
            temp_content = temp_content.strip()
            
            if not temp_content:
                # Image-only table, remove it
                return ''
            else:
                # Content wrapper table, return the content with minimal cleaning
                result = full_cell_content
                # Remove images
                result = re.sub(r'\[\[(Файл|File|Image|Изображение):[^\]]*\]\]', '', result, flags=re.IGNORECASE)
                # Handle {{w|text}} templates
                result = re.sub(r'\{\{w\|([^}|]+)\}\}', r'\1', result, flags=re.IGNORECASE)
                result = re.sub(r'\{\{w\|[^|}]*\|([^}]+)\}\}', r'\1', result, flags=re.IGNORECASE)
                # Convert wiki links
                result = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', result)
                # Remove other templates
                result = re.sub(r'\{\{[^}]*\}\}', '', result)
                # Remove bold/italic
                result = re.sub(r"'{2,5}", '', result)
                return result.strip()
                result = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', result)
                # Remove other templates
                result = re.sub(r'\{\{[^}]*\}\}', '', result)
                # Remove bold/italic
                result = re.sub(r"'{2,5}", '', result)
                return result.strip()
        
        # Extract rows for real data tables
        rows = []
        current_row = []
        current_row_is_header = False
        
        for line in table_content.split('\n'):
            line = line.strip()
            
            # Skip table start/end and attributes
            if line.startswith('{|') or line.startswith('|}') or not line:
                continue
            
            # Row separator - save current row first, then reset
            if line.startswith('|-'):
                if current_row:
                    rows.append((current_row, current_row_is_header))
                    current_row = []
                    current_row_is_header = False
                continue
            
            # Header cell (!) - but distinguish between actual headers and data rows that start with !
            # In wiki tables, the first row with ! after table start is usually the header
            # Data rows that start with ! for the first column have attributes like "align="
            if line.startswith('!'):
                # Check if this looks like a data cell with attributes (e.g. "! align="right" |1")
                has_attributes = re.match(r'!\s*(?:align|bgcolor|colspan|rowspan|style|class|width|scope)\s*=', line)
                
                if has_attributes:
                    # This is a data cell that uses ! for styling, treat as data
                    cells = re.split(r'\s*!!\s*', line[1:])
                    for cell in cells:
                        cell = re.sub(r'^[^|]*\|', '', cell).strip()
                        cell = self._clean_table_cell(cell)
                        current_row.append(cell)
                else:
                    # This is a real header row
                    current_row_is_header = True
                    cells = re.split(r'\s*!!\s*', line[1:])
                    for cell in cells:
                        cell = re.sub(r'^[^|]*\|', '', cell).strip()
                        cell = self._clean_table_cell(cell)
                        if cell:
                            current_row.append(cell)
            
            # Data cell
            elif line.startswith('|'):
                cells = re.split(r'\s*\|\|\s*', line[1:])
                for cell in cells:
                    cell = re.sub(r'^[^|]*\|', '', cell).strip()
                    cell = self._clean_table_cell(cell)
                    current_row.append(cell)
            
            # Continuation of previous cell
            elif current_row:
                current_row[-1] += ' ' + self._clean_table_cell(line)
        
        # Add last row
        if current_row:
            rows.append((current_row, current_row_is_header))
        
        if not rows:
            return ''
        
        # Build markdown table
        md_lines = []
        header_done = False
        max_cols = max(len(row[0]) for row in rows) if rows else 0
        
        for row_cells, is_header_row in rows:
            # Pad row to max columns
            while len(row_cells) < max_cols:
                row_cells.append('')
            
            # Clean cells and escape pipes
            clean_cells = [cell.replace('|', '\\|').strip() for cell in row_cells]
            md_lines.append('| ' + ' | '.join(clean_cells) + ' |')
            
            # Add separator after header
            if is_header_row and not header_done:
                md_lines.append('|' + '|'.join(['---'] * len(clean_cells)) + '|')
                header_done = True
        
        # If no header was found, add separator after first row
        if not header_done and md_lines:
            md_lines.insert(1, '|' + '|'.join(['---'] * max_cols) + '|')
        
        return '\n'.join(md_lines)
    
    def _clean_table_cell(self, cell: str) -> str:
        """Clean wiki markup from a table cell."""
        # Remove file/image links completely (including the whole [[Image:...]] or [[File:...]])
        cell = re.sub(r'\[\[(Файл|File|Image|Изображение):[^\]]*\]\]', '', cell, flags=re.IGNORECASE)
        # Also handle Image links with parameters like [[Image: Flag.svg|30px]]
        cell = re.sub(r'\[\[Image:[^\]]*\]\]', '', cell, flags=re.IGNORECASE)
        # Remove leftover image size specs like "30px]]"
        cell = re.sub(r'\d+px\]\]?', '', cell)
        # Handle {{w|text}} template (simple case) - this is most common in tables
        cell = re.sub(r'\{\{w\|([^}|]+)\}\}', r'\1', cell, flags=re.IGNORECASE)
        # Handle {{w|link|text}} template  
        cell = re.sub(r'\{\{w\|[^|}]*\|([^}]+)\}\}', r'\1', cell, flags=re.IGNORECASE)
        # Convert wiki links to text: [[target|display]] -> display, [[target]] -> target
        cell = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', cell)
        # Remove other templates
        cell = re.sub(r'\{\{[^}]*\}\}', '', cell)
        # Remove bold/italic
        cell = re.sub(r"'{2,5}", '', cell)
        # Remove stray brackets
        cell = re.sub(r'[\[\]]', '', cell)
        # Remove <br> tags, convert to space
        cell = re.sub(r'<br\s*/?>', ' ', cell, flags=re.IGNORECASE)
        # Clean whitespace
        cell = ' '.join(cell.split())
        return cell
    
    def _convert_tables_to_markdown(self, text: str) -> str:
        """Convert all wiki tables in text to markdown format."""
        return self._patterns['wiki_table'].sub(self._convert_wiki_table_to_markdown, text)

    def clean_with_mwp(self, wikitext: str) -> str:
        """Clean wikitext using mwparserfromhell (more accurate)."""
        if not wikitext:
            return ""
        
        # Remove sources/references sections first (before parsing)
        wikitext = self._patterns['sources_section'].sub('', wikitext)
        wikitext = self._patterns['sources_standalone'].sub('', wikitext)
        
        # Remove timeline charts
        wikitext = self._patterns['timeline'].sub('', wikitext)
        
        # Convert wiki tables to markdown BEFORE other processing
        wikitext = self._convert_tables_to_markdown(wikitext)
        
        try:
            parsed = mwp.parse(wikitext)
            
            # Handle templates that should preserve display text
            # {{w|Text}}, {{W|Text}}, {{lang-xx|Text}}, etc.
            for template in parsed.filter_templates(recursive=True):
                try:
                    name = str(template.name).strip().lower()
                    # Wikipedia link templates - keep the display text
                    if name in ('w', 'вики', 'wiki', 'wikipedia', 'вп'):
                        if template.params:
                            # Get the last param (display text)
                            display = str(template.params[-1].value).strip()
                            parsed.replace(template, display)
                            continue
                    # Language templates like {{lang-en|Text}} - keep the text
                    elif name.startswith('lang'):
                        if template.params:
                            display = str(template.params[-1].value).strip()
                            parsed.replace(template, display)
                            continue
                except (ValueError, IndexError):
                    pass
            
            # Remove remaining templates
            for template in parsed.filter_templates(recursive=True):
                try:
                    parsed.remove(template)
                except ValueError:
                    pass  # Already removed
            
            # Remove tags (but preserve list markers)
            for tag in parsed.filter_tags(recursive=True):
                try:
                    tag_str = str(tag)
                    tag_name = tag.tag.lower() if hasattr(tag, 'tag') else ''
                    # Preserve wiki list markers (* # : ;)
                    if tag_str in ('*', '#', ':', ';'):
                        continue
                    # Completely remove reference tags and their content
                    if tag_name == 'ref':
                        parsed.remove(tag)
                        continue
                    # Keep text content of some tags
                    if hasattr(tag, 'contents') and tag.contents:
                        parsed.replace(tag, str(tag.contents))
                    else:
                        parsed.remove(tag)
                except ValueError:
                    pass
            
            # Remove comments
            for comment in parsed.filter_comments(recursive=True):
                try:
                    parsed.remove(comment)
                except ValueError:
                    pass
            
            # Process wikilinks - keep display text
            for link in parsed.filter_wikilinks(recursive=True):
                try:
                    display_text = str(link.text) if link.text else str(link.title)
                    # Skip file/category links
                    title = str(link.title).lower()
                    if title.startswith(('файл:', 'file:', 'изображение:', 'image:', 
                                        'категория:', 'category:')):
                        parsed.remove(link)
                    else:
                        parsed.replace(link, display_text)
                except ValueError:
                    pass
            
            # Process external links
            for link in parsed.filter_external_links(recursive=True):
                try:
                    if link.title:
                        parsed.replace(link, str(link.title))
                    else:
                        parsed.remove(link)
                except ValueError:
                    pass
            
            # Process headings - keep text without markup
            for heading in parsed.filter_headings(recursive=True):
                try:
                    parsed.replace(heading, f"\n\n{str(heading.title).strip()}\n\n")
                except ValueError:
                    pass
            
            text = str(parsed)
            
        except Exception:
            # Fallback to regex if mwp fails
            text = wikitext
        
        return self._regex_cleanup(text)
    
    def clean_with_regex(self, wikitext: str) -> str:
        """Clean wikitext using regex patterns (fallback)."""
        if not wikitext:
            return ""
        
        text = wikitext
        
        # Remove sources/references sections first
        text = self._patterns['sources_section'].sub('', text)
        text = self._patterns['sources_standalone'].sub('', text)
        
        # Remove timeline charts
        text = self._patterns['timeline'].sub('', text)
        
        # Convert wiki tables to markdown BEFORE other processing
        text = self._convert_tables_to_markdown(text)
        
        # Handle templates that should preserve display text BEFORE removing all templates
        # {{w|Text}}, {{W|Text}}, {{вики|Text}}, {{lang-xx|Text}}
        text = re.sub(r'\{\{[wWвВ]ики?(?:педия)?[пП]?\|([^}|]+)\}\}', r'\1', text)
        text = re.sub(r'\{\{lang(?:-[a-z]{2,3})?\|([^}|]+)\}\}', r'\1', text, flags=re.IGNORECASE)
        
        # Remove comments
        text = self._patterns['comments'].sub('', text)
        
        # Remove nowiki, gallery, math, source
        text = self._patterns['nowiki'].sub('', text)
        text = self._patterns['gallery'].sub('', text)
        text = self._patterns['math'].sub('', text)
        text = self._patterns['source'].sub('', text)
        
        # Remove references
        text = self._patterns['references'].sub('', text)
        text = self._patterns['ref_self_closing'].sub('', text)
        
        # Remove tables
        text = self._patterns['tables'].sub('', text)
        
        # Remove templates (multiple passes for nested)
        for _ in range(5):
            new_text = self._patterns['templates_simple'].sub('', text)
            if new_text == text:
                break
            text = new_text
        
        # Remove files/images
        text = self._patterns['files'].sub('', text)
        
        # Remove categories
        text = self._patterns['categories'].sub('', text)
        text = self._patterns['categories_en'].sub('', text)
        
        # Remove interwiki
        text = self._patterns['interwiki'].sub('', text)
        
        # Process wikilinks
        text = self._patterns['wikilinks'].sub(r'\1', text)
        
        # Process external links
        text = self._patterns['external_links_labeled'].sub(r'\1', text)
        text = self._patterns['external_links_bare'].sub('', text)
        text = self._patterns['external_urls'].sub('', text)
        
        # Process section headers
        text = self._patterns['section_markers'].sub(r'\n\n\1\n\n', text)
        
        # Remove bold/italic
        text = self._patterns['bold_italic'].sub('', text)
        
        return self._regex_cleanup(text)
    
    def _regex_cleanup(self, text: str) -> str:
        """Final regex cleanup common to both methods."""
        # Remove HTML tags (except br which we handle separately)
        text = self._patterns['html_tags'].sub('', text)
        
        # Replace br tags with newlines
        text = self._patterns['br_tags'].sub('\n', text)
        
        # Remove reference numbers
        text = self._patterns['ref_brackets'].sub('', text)
        
        # Remove magic words
        text = self._patterns['magic_words'].sub('', text)
        
        # Remove wiki table remnants (but preserve markdown tables)
        # Only remove lines that look like wiki table markup, not markdown
        text = self._patterns['table_markers'].sub('', text)
        text = self._patterns['table_row_start'].sub('', text)
        text = self._patterns['table_header_lines'].sub('', text)
        text = self._patterns['table_cell_markers'].sub('', text)
        
        # Remove stray pipes NOT in markdown table lines (lines with | at start and end)
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            # Preserve markdown table rows (start and end with |)
            if stripped.startswith('|') and stripped.endswith('|'):
                cleaned_lines.append(line)
            else:
                # Remove stray pipes from non-table lines
                cleaned_lines.append(self._patterns['pipes'].sub(' ', line))
        text = '\n'.join(cleaned_lines)
        
        # Remove curly braces
        text = self._patterns['braces'].sub('', text)
        text = self._patterns['empty_bullets'].sub('', text)
        
        # Remove empty parentheses
        text = self._patterns['empty_parens'].sub('', text)
        
        # Remove bold/italic markers (''' for bold, '' for italic, ''''' for both)
        text = self._patterns['bold_italic'].sub('', text)
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Remove control characters
        text = self._patterns['control_chars'].sub('', text)
        
        # Normalize whitespace (but preserve wiki list markers at line start)
        text = self._patterns['multiple_spaces'].sub(' ', text)
        text = self._patterns['multiple_newlines'].sub('\n\n', text)
        # Remove trailing whitespace from lines
        text = re.sub(r'[ \t]+$', '', text, flags=re.MULTILINE)
        
        # Convert wiki list markers to markdown (after whitespace normalization)
        # Handle nested lists: :* or ** becomes second-level (two spaces + dash)
        # Handle deeper nesting: ::* or *** becomes third-level (four spaces + dash)
        text = re.sub(r'^:{2,}\*\s*', r'    - ', text, flags=re.MULTILINE)  # ::* -> 4 spaces
        text = re.sub(r'^:\*\s*', r'  - ', text, flags=re.MULTILINE)  # :* -> 2 spaces
        text = re.sub(r'^\*{3,}\s*', r'    - ', text, flags=re.MULTILINE)  # *** -> 4 spaces
        text = re.sub(r'^\*{2}\s*', r'  - ', text, flags=re.MULTILINE)  # ** -> 2 spaces
        text = re.sub(r'^\*\s*', r'- ', text, flags=re.MULTILINE)  # * -> dash
        # Handle definition lists / indentation with colons (without list marker)
        text = re.sub(r'^:{2,}\s*', r'    ', text, flags=re.MULTILINE)  # :: -> 4 spaces
        text = re.sub(r'^:\s*', r'  ', text, flags=re.MULTILINE)  # : -> 2 spaces
        text = self._patterns['multiple_newlines'].sub('\n\n', text)
        
        return text.strip()
    
    def clean(self, wikitext: str) -> str:
        """Clean wikitext using the best available method."""
        if HAS_MWP:
            return self.clean_with_mwp(wikitext)
        else:
            return self.clean_with_regex(wikitext)


# Russian month names for date parsing
RUSSIAN_MONTHS = {
    'января': 1, 'февраля': 2, 'марта': 3, 'апреля': 4,
    'мая': 5, 'июня': 6, 'июля': 7, 'августа': 8,
    'сентября': 9, 'октября': 10, 'ноября': 11, 'декабря': 12,
    'январь': 1, 'февраль': 2, 'март': 3, 'апрель': 4,
    'май': 5, 'июнь': 6, 'июль': 7, 'август': 8,
    'сентябрь': 9, 'октябрь': 10, 'ноябрь': 11, 'декабрь': 12,
}

# English month names for date parsing
ENGLISH_MONTHS = {
    'january': 1, 'february': 2, 'march': 3, 'april': 4,
    'may': 5, 'june': 6, 'july': 7, 'august': 8,
    'september': 9, 'october': 10, 'november': 11, 'december': 12,
    'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4,
    'jun': 6, 'jul': 7, 'aug': 8,
    'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
}


def extract_news_date(wikitext: str, title: str = "") -> Optional[str]:
    """Extract publication date from wikinews article.
    
    Looks for:
    1. {{дата|день|месяц|год}} template (Russian)
    2. {{date|...}} template
    3. {{publish|...}} template (English wikinews)
    4. Date in title
    
    Returns date in YYYY-MM-DD format or None.
    """
    # First try extracting from wikitext if available
    if wikitext:
        # Russian date patterns (supports optional colon prefix like {{:Дата|...}})
        # Also handles whitespace around pipe separators and trailing spaces
        ru_date_patterns = [
            # {{дата|день|месяц|год}} or {{:Дата|день|месяц|год}}
            r'\{\{:?\s*[Дд]ата\s*\|\s*(\d{1,2})\s*\|\s*([а-яА-Я]+)\s*\|\s*(\d{4})\s*\}\}',
            # {{дата|день месяц год}} or {{:Дата| день месяц год}}
            r'\{\{:?\s*[Дд]ата\s*\|\s*(\d{1,2})\s+([а-яА-Я]+)\s+(\d{4})\s*\}?\}?',
            # {{date|день|месяц|год}}
            r'\{\{:?\s*[Dd]ate\s*\|\s*(\d{1,2})\s*\|\s*([а-яА-Я]+)\s*\|\s*(\d{4})\s*\}\}',
            # {{date|день месяц год}}
            r'\{\{:?\s*[Dd]ate\s*\|\s*(\d{1,2})\s+([а-яА-Я]+)\s+(\d{4})\s*\}?\}?',
        ]
        
        for pattern in ru_date_patterns:
            match = re.search(pattern, wikitext, re.IGNORECASE)
            if match:
                try:
                    day = int(match.group(1))
                    month_name = match.group(2).lower()
                    year = int(match.group(3))
                    month = RUSSIAN_MONTHS.get(month_name)
                    if month and 1 <= day <= 31 and 1900 <= year <= 2100:
                        return f"{year:04d}-{month:02d}-{day:02d}"
                except (ValueError, IndexError):
                    continue
        
        # English date patterns
        en_date_patterns = [
            # {{date|Month Day, Year}}
            r'\{\{(?:date|Date|publish|Publish)\|([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})',
            # {{date|Day Month Year}}
            r'\{\{(?:date|Date|publish|Publish)\|(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})',
            # {{date|Year|Month|Day}}
            r'\{\{(?:date|Date)\|(\d{4})\|([A-Za-z]+)\|(\d{1,2})',
            # {{date|Year|Month|Day}} numeric
            r'\{\{(?:date|Date)\|(\d{4})\|(\d{1,2})\|(\d{1,2})',
        ]
        
        for pattern in en_date_patterns:
            match = re.search(pattern, wikitext, re.IGNORECASE)
            if match:
                groups = match.groups()
                try:
                    # Determine format
                    if groups[0].isalpha():  # Month Day, Year
                        month_name = groups[0].lower()
                        day = int(groups[1])
                        year = int(groups[2])
                        month = ENGLISH_MONTHS.get(month_name)
                    elif len(groups[0]) == 4:  # Year first
                        year = int(groups[0])
                        if groups[1].isalpha():
                            month = ENGLISH_MONTHS.get(groups[1].lower())
                        else:
                            month = int(groups[1])
                        day = int(groups[2])
                    else:  # Day Month Year
                        day = int(groups[0])
                        month_name = groups[1].lower()
                        year = int(groups[2])
                        month = ENGLISH_MONTHS.get(month_name)
                    
                    if month and 1 <= day <= 31 and 1900 <= year <= 2100:
                        return f"{year:04d}-{month:02d}-{day:02d}"
                except (ValueError, IndexError):
                    continue
    # Try to extract from title (Russian)
    ru_title_pattern = r'(\d{1,2})\s+([а-яА-Я]+)\s+(\d{4})'
    match = re.search(ru_title_pattern, title)
    if match:
        try:
            day = int(match.group(1))
            month_name = match.group(2).lower()
            year = int(match.group(3))
            month = RUSSIAN_MONTHS.get(month_name)
            if month and 1 <= day <= 31 and 1900 <= year <= 2100:
                return f"{year:04d}-{month:02d}-{day:02d}"
        except (ValueError, IndexError):
            pass
    
    # Try to extract from title (English)
    en_title_patterns = [
        r'([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})',  # Month Day, Year
        r'(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})',    # Day Month Year
    ]
    for pattern in en_title_patterns:
        match = re.search(pattern, title)
        if match:
            groups = match.groups()
            try:
                if groups[0].isalpha():
                    month_name = groups[0].lower()
                    day = int(groups[1])
                    year = int(groups[2])
                else:
                    day = int(groups[0])
                    month_name = groups[1].lower()
                    year = int(groups[2])
                month = ENGLISH_MONTHS.get(month_name)
                if month and 1 <= day <= 31 and 1900 <= year <= 2100:
                    return f"{year:04d}-{month:02d}-{day:02d}"
            except (ValueError, IndexError):
                continue
    
    # Last resort: try to extract date in bold from beginning of wikitext (Russian)
    # Pattern like: '''19 марта 2007 года'''
    if wikitext:
        bold_date_pattern = r"'{2,3}(\d{1,2})\s+([а-яА-Я]+)\s+(\d{4})\s*(?:года?)?'{2,3}"
        match = re.search(bold_date_pattern, wikitext[:500])
        if match:
            try:
                day = int(match.group(1))
                month_name = match.group(2).lower()
                year = int(match.group(3))
                month = RUSSIAN_MONTHS.get(month_name)
                if month and 1 <= day <= 31 and 1900 <= year <= 2100:
                    return f"{year:04d}-{month:02d}-{day:02d}"
            except (ValueError, IndexError):
                pass
    
    return None


def format_news_date_readable(date_str: str, lang: str = "ru") -> str:
    """Convert YYYY-MM-DD to readable format.
    
    Args:
        date_str: Date in YYYY-MM-DD format
        lang: Language code ('ru' for Russian, 'en' for English)
    """
    if not date_str:
        return ""
    
    try:
        year, month, day = date_str.split('-')
        if lang == "en":
            month_names = [
                '', 'January', 'February', 'March', 'April', 'May', 'June',
                'July', 'August', 'September', 'October', 'November', 'December'
            ]
            return f"{month_names[int(month)]} {int(day)}, {year}"
        else:  # Russian
            month_names = [
                '', 'января', 'февраля', 'марта', 'апреля', 'мая', 'июня',
                'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря'
            ]
            return f"{int(day)} {month_names[int(month)]} {year} года"
    except (ValueError, IndexError):
        return date_str


# Global cleaner instance
_cleaner = TextCleaner()


def clean_wikitext(text: str) -> str:
    """Clean wikitext (module-level convenience function)."""
    return _cleaner.clean(text)
