"""
Text preprocessing for TTS: strips markdown syntax and handles URLs.

This module provides functions to clean markdown-formatted text before
sending it to the TTS engine. Markdown syntax is removed and replaced
with appropriate pauses, while URLs are replaced with their link text.
"""

import re
from typing import Iterator


# Pause marker that can be interpreted by TTS engines
PAUSE = "..."


def strip_url(text: str) -> str:
    """
    Replace markdown links [title](url) with just the title.
    
    Examples:
        "[Google](https://google.com)" -> "Google"
        "Visit [our site](https://example.com) today" -> "Visit our site today"
    """
    # Match markdown links: [text](url)
    url_pattern = r'\[([^\]]+)\]\([^)]+\)'
    return re.sub(url_pattern, r'\1', text)


def strip_markdown_headers(text: str) -> str:
    """
    Remove markdown header markers (# symbols) but keep the text.
    Adds a pause after header text to indicate section breaks.
    
    Examples:
        "# Introduction" -> "Introduction..."
        "## Section 1" -> "Section 1..."
        "### Subsection" -> "Subsection..."
    """
    # Match headers: # to ###### followed by text
    header_pattern = r'^(#{1,6})\s+(.+)$'
    
    def replace_header(match):
        text = match.group(2).strip()
        return f"{text}{PAUSE}"
    
    lines = text.split('\n')
    processed_lines = []
    for line in lines:
        if re.match(header_pattern, line):
            processed_lines.append(re.sub(header_pattern, replace_header, line))
        else:
            processed_lines.append(line)
    
    return '\n'.join(processed_lines)


def strip_markdown_lists(text: str) -> str:
    """
    Remove markdown list markers (-, *, +, 1., etc.) but keep the text.
    Adds a pause after each list item.
    
    Examples:
        "- Item 1" -> "Item 1..."
        "* Item 2" -> "Item 2..."
        "1. First" -> "First..."
    """
    # Match unordered list items: -, *, or + followed by space
    unordered_pattern = r'^[\-\*\+]\s+(.+)$'
    # Match ordered list items: 1., 2., etc. followed by space
    ordered_pattern = r'^\d+\.\s+(.+)$'
    
    def replace_list_item(match):
        text = match.group(1).strip()
        return f"{text}{PAUSE}"
    
    lines = text.split('\n')
    processed_lines = []
    for line in lines:
        if re.match(unordered_pattern, line):
            processed_lines.append(re.sub(unordered_pattern, replace_list_item, line))
        elif re.match(ordered_pattern, line):
            processed_lines.append(re.sub(ordered_pattern, replace_list_item, line))
        else:
            processed_lines.append(line)
    
    return '\n'.join(processed_lines)


def strip_markdown_formatting(text: str) -> str:
    """
    Remove inline markdown formatting (**bold**, *italic*, `code`).
    
    Examples:
        "**bold**" -> "bold"
        "*italic*" -> "italic"
        "`code`" -> "code"
    """
    # Remove bold: **text** or __text__
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    
    # Remove italic: *text* or _text_
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'_(.+?)_', r'\1', text)
    
    # Remove inline code: `code`
    text = re.sub(r'`(.+?)`', r'\1', text)
    
    # Remove strikethrough: ~~text~~
    text = re.sub(r'~~(.+?)~~', r'\1', text)
    
    return text


def strip_markdown_blocks(text: str) -> str:
    """
    Remove markdown block elements (code blocks, blockquotes).
    
    Examples:
        "```python\ncode\n```" -> "code"
        "> quote" -> "quote..."
    """
    # Remove fenced code blocks: ```language\ncode\n```
    text = re.sub(r'```[a-zA-Z]*\n?(.*?)```', r'\1', text, flags=re.DOTALL)
    
    # Remove indented code blocks (4 spaces or 1 tab)
    text = re.sub(r'^(    |\t)(.+)$', r'\2', text, flags=re.MULTILINE)
    
    # Remove blockquotes: > text
    blockquote_pattern = r'^>\s+(.+)$'
    def replace_blockquote(match):
        text = match.group(1).strip()
        return f"{text}{PAUSE}"
    
    lines = text.split('\n')
    processed_lines = []
    for line in lines:
        if re.match(blockquote_pattern, line):
            processed_lines.append(re.sub(blockquote_pattern, replace_blockquote, line))
        else:
            processed_lines.append(line)
    
    return '\n'.join(processed_lines)


def strip_markdown_horizontal_rules(text: str) -> str:
    """
    Remove markdown horizontal rules (---, ***, ___).
    Replaces with a longer pause.
    """
    # Match horizontal rules: ---, ***, or ___ (3 or more)
    text = re.sub(r'^[\-\*_]{3,}\s*$', f'\n{PAUSE}\n', text, flags=re.MULTILINE)
    return text


def strip_markdown_images(text: str) -> str:
    """
    Remove markdown images ![alt](url) but keep alt text.
    
    Examples:
        "![Logo](logo.png)" -> "Logo"
    """
    # Match images: ![alt](url)
    image_pattern = r'!\[([^\]]*)\]\([^)]+\)'
    return re.sub(image_pattern, r'\1', text)


def strip_markdown_tables(text: str) -> str:
    """
    Remove markdown table formatting but keep cell content.
    
    Examples:
        "| Cell 1 | Cell 2 |" -> "Cell 1, Cell 2..."
        "|---|---|" -> "" (removed)
    """
    lines = text.split('\n')
    processed_lines = []
    
    for line in lines:
        # Check if line is a table row (starts with |, so prose with a pipe is kept)
        if line.lstrip().startswith("|"):
            # Skip separator lines like |---|---|
            if re.match(r'^[\s|:-]+$', line):
                continue
            # Extract cell contents
            cells = [cell.strip() for cell in line.split('|')]
            cells = [cell for cell in cells if cell]  # Remove empty cells
            if cells:
                processed_lines.append(', '.join(cells) + PAUSE)
        else:
            processed_lines.append(line)
    
    return '\n'.join(processed_lines)


def preprocess_text_for_tts(text: str) -> str:
    """
    Main preprocessing function that applies all markdown stripping operations.
    
    This function should be called before sending text to the TTS engine.
    
    Order of operations:
    1. Strip images (replace with alt text) - MUST be before URLs!
    2. Strip URLs (replace with link text)
    3. Strip headers (add pauses)
    4. Strip lists (add pauses)
    5. Strip blockquotes (add pauses)
    6. Strip tables (add pauses)
    7. Strip horizontal rules (add pauses)
    8. Strip inline formatting (bold, italic, code)
    9. Strip code blocks
    
    Args:
        text: Raw text that may contain markdown formatting
        
    Returns:
        Clean text suitable for TTS, with markdown removed and pauses added
    """
    if not text:
        return text
    
    # Apply transformations in order
    text = strip_markdown_images(text)  # Must be before strip_url!
    text = strip_url(text)
    text = strip_markdown_headers(text)
    text = strip_markdown_lists(text)
    text = strip_markdown_blocks(text)
    text = strip_markdown_tables(text)
    text = strip_markdown_horizontal_rules(text)
    text = strip_markdown_formatting(text)
    
    # Clean up multiple spaces and normalize whitespace
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n\s*\n', '\n', text)
    text = re.sub(r'\n', '\n\n', text)
    text = text.strip()
    
    return text


def preprocess_sentences(sentences: Iterator[str]) -> Iterator[str]:
    """
    Preprocess an iterator of sentences for TTS.
    
    Args:
        sentences: Iterator of text strings that may contain markdown
        
    Yields:
        Preprocessed text strings with markdown removed
    """
    for sentence in sentences:
        processed = preprocess_text_for_tts(sentence)
        if processed.strip():
            yield processed
