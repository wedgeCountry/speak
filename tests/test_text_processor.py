"""
Tests for the TTS text processor module.

These tests verify that markdown is properly stripped and URLs are
replaced with their link text before being sent to the TTS engine.
"""

import pytest
from app.tts.text_processor import (
    preprocess_text_for_tts,
    preprocess_sentences,
    strip_markdown_formatting,
    strip_markdown_headers,
    strip_markdown_lists,
    strip_markdown_blocks,
    strip_markdown_tables,
    strip_markdown_horizontal_rules,
    strip_markdown_images,
    strip_url,
    PAUSE,
)


class TestStripUrl:
    def test_simple_url(self):
        assert strip_url("[Google](https://google.com)") == "Google"
    
    def test_url_in_sentence(self):
        assert strip_url("Visit [our site](https://example.com) today") == "Visit our site today"
    
    def test_multiple_urls(self):
        text = "Check [Google](https://google.com) and [Bing](https://bing.com)"
        assert strip_url(text) == "Check Google and Bing"
    
    def test_no_url(self):
        assert strip_url("No links here") == "No links here"
    
    def test_bare_url_not_affected(self):
        # Bare URLs without markdown syntax should remain as-is
        assert strip_url("https://example.com") == "https://example.com"


class TestStripMarkdownHeaders:
    def test_h1_header(self):
        assert strip_markdown_headers("# Introduction") == f"Introduction{PAUSE}"
    
    def test_h2_header(self):
        assert strip_markdown_headers("## Section 1") == f"Section 1{PAUSE}"
    
    def test_h3_header(self):
        assert strip_markdown_headers("### Subsection") == f"Subsection{PAUSE}"
    
    def test_header_with_extra_spaces(self):
        assert strip_markdown_headers("#   Title  ") == f"Title{PAUSE}"
    
    def test_mixed_headers_and_text(self):
        text = "# Header\nSome text\n## Another"
        result = strip_markdown_headers(text)
        assert f"Header{PAUSE}" in result
        assert "Some text" in result
        assert f"Another{PAUSE}" in result
    
    def test_no_headers(self):
        assert strip_markdown_headers("Plain text") == "Plain text"


class TestStripMarkdownLists:
    def test_unordered_list_dash(self):
        assert strip_markdown_lists("- Item 1") == f"Item 1{PAUSE}"
    
    def test_unordered_list_asterisk(self):
        assert strip_markdown_lists("* Item 2") == f"Item 2{PAUSE}"
    
    def test_unordered_list_plus(self):
        assert strip_markdown_lists("+ Item 3") == f"Item 3{PAUSE}"
    
    def test_ordered_list(self):
        assert strip_markdown_lists("1. First item") == f"First item{PAUSE}"
    
    def test_ordered_list_double_digit(self):
        assert strip_markdown_lists("10. Tenth item") == f"Tenth item{PAUSE}"
    
    def test_mixed_list(self):
        text = "- First\n* Second\n+ Third\n1. Fourth"
        result = strip_markdown_lists(text)
        assert f"First{PAUSE}" in result
        assert f"Second{PAUSE}" in result
        assert f"Third{PAUSE}" in result
        assert f"Fourth{PAUSE}" in result
    
    def test_no_lists(self):
        assert strip_markdown_lists("Plain text") == "Plain text"


class TestStripMarkdownFormatting:
    def test_bold_double_asterisk(self):
        assert strip_markdown_formatting("**bold**") == "bold"
    
    def test_bold_double_underscore(self):
        assert strip_markdown_formatting("__bold__") == "bold"
    
    def test_italic_single_asterisk(self):
        assert strip_markdown_formatting("*italic*") == "italic"
    
    def test_italic_single_underscore(self):
        assert strip_markdown_formatting("_italic_") == "italic"
    
    def test_inline_code(self):
        assert strip_markdown_formatting("`code`") == "code"
    
    def test_strikethrough(self):
        assert strip_markdown_formatting("~~deleted~~") == "deleted"
    
    def test_mixed_formatting(self):
        text = "This is **bold** and *italic* and `code`"
        assert strip_markdown_formatting(text) == "This is bold and italic and code"
    
    def test_nested_formatting(self):
        # Bold containing italic
        text = "**bold and *italic* inside**"
        result = strip_markdown_formatting(text)
        assert "bold" in result
        assert "italic" in result


class TestStripMarkdownBlocks:
    def test_code_block(self):
        text = "```python\ncode here\n```"
        assert strip_markdown_blocks(text).strip() == "code here"
    
    def test_code_block_no_language(self):
        text = "```\ncode here\n```"
        assert strip_markdown_blocks(text).strip() == "code here"
    
    def test_blockquote(self):
        assert strip_markdown_blocks("> This is a quote") == f"This is a quote{PAUSE}"
    
    def test_blockquote_with_spaces(self):
        assert strip_markdown_blocks(">  Text  ") == f"Text{PAUSE}"
    
    def test_indented_code(self):
        text = "    indented code"
        assert strip_markdown_blocks(text) == "indented code"


class TestStripMarkdownTables:
    def test_simple_table_row(self):
        assert strip_markdown_tables("| Cell 1 | Cell 2 |") == f"Cell 1, Cell 2{PAUSE}"
    
    def test_table_with_separator(self):
        text = "| Header 1 | Header 2 |\n|---|---|\n| Data 1 | Data 2 |"
        result = strip_markdown_tables(text)
        assert f"Header 1, Header 2{PAUSE}" in result
        assert f"Data 1, Data 2{PAUSE}" in result
        assert "|---|" not in result
    
    def test_no_tables(self):
        assert strip_markdown_tables("Plain text") == "Plain text"


class TestStripMarkdownHorizontalRules:
    def test_dashes(self):
        result = strip_markdown_horizontal_rules("---")
        assert PAUSE in result
    
    def test_asterisks(self):
        result = strip_markdown_horizontal_rules("***")
        assert PAUSE in result
    
    def test_underscores(self):
        result = strip_markdown_horizontal_rules("___")
        assert PAUSE in result
    
    def test_long_rule(self):
        result = strip_markdown_horizontal_rules("-----")
        assert PAUSE in result


class TestStripMarkdownImages:
    def test_image_with_alt(self):
        assert strip_markdown_images("![Logo](logo.png)") == "Logo"
    
    def test_image_empty_alt(self):
        assert strip_markdown_images("![](image.png)") == ""
    
    def test_image_in_text(self):
        text = "Here is ![an image](img.png) for you"
        assert strip_markdown_images(text) == "Here is an image for you"


class TestPreprocessTextForTts:
    def test_url_replacement(self):
        text = "Visit [Google](https://google.com) for search"
        result = preprocess_text_for_tts(text)
        assert "Google" in result
        assert "https://google.com" not in result
    
    def test_header_stripping(self):
        text = "# Introduction"
        result = preprocess_text_for_tts(text)
        assert "Introduction" in result
        assert "#" not in result
        assert PAUSE in result
    
    def test_list_stripping(self):
        text = "- First item\n- Second item"
        result = preprocess_text_for_tts(text)
        assert "First item" in result
        assert "Second item" in result
        assert "-" not in result
        assert PAUSE in result
    
    def test_bold_stripping(self):
        text = "This is **important**"
        result = preprocess_text_for_tts(text)
        assert "important" in result
        assert "**" not in result
    
    def test_complex_markdown(self):
        text = """# Header

This is **bold** and *italic*.

- List item 1
- List item 2

[Link](https://example.com)

> Quote
"""
        result = preprocess_text_for_tts(text)
        assert "Header" in result
        assert "bold" in result
        assert "italic" in result
        assert "List item 1" in result
        assert "List item 2" in result
        assert "Link" in result
        assert "Quote" in result
        # Markdown syntax should be removed
        assert "#" not in result
        assert "**" not in result
        assert "*" not in result
        assert "-" not in result
        assert "[" not in result
        assert "]" not in result
        assert "(" not in result or "https" not in result
        assert ">" not in result
        # Should have pauses
        assert PAUSE in result
    
    def test_empty_text(self):
        assert preprocess_text_for_tts("") == ""
    
    def test_plain_text(self):
        assert preprocess_text_for_tts("Plain text without markdown") == "Plain text without markdown"
    
    def test_code_block(self):
        text = "```python\nprint('hello')\n```"
        result = preprocess_text_for_tts(text)
        assert "print" in result
        assert "```" not in result
    
    def test_image_alt_text(self):
        text = "![Diagram](diagram.png)"
        result = preprocess_text_for_tts(text)
        assert "Diagram" in result
        assert "!" not in result
        assert ".png" not in result
    
    def test_table(self):
        text = "| Name | Age |\n|---|---|\n| John | 30 |"
        result = preprocess_text_for_tts(text)
        assert "Name" in result
        assert "Age" in result
        assert "John" in result
        assert "30" in result
        assert "|" not in result


class TestPreprocessSentences:
    def test_iterator_processing(self):
        sentences = iter(["# Header", "- List", "**Bold**"])
        result = list(preprocess_sentences(sentences))
        assert len(result) == 3
        assert PAUSE in result[0]  # Header
        assert PAUSE in result[1]  # List
        assert "Bold" in result[2] and "**" not in result[2]
    
    def test_empty_sentences_filtered(self):
        sentences = iter(["", "   ", "Text"])
        result = list(preprocess_sentences(sentences))
        assert result == ["Text"]
    
    def test_single_sentence(self):
        sentences = iter(["Visit [Site](https://site.com)"])
        result = list(preprocess_sentences(sentences))
        assert result == ["Visit Site"]
