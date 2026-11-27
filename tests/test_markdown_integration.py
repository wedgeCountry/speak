"""
Integration tests for markdown preprocessing in TTS pipeline.

These tests verify that markdown content is properly processed before
being sent to the TTS engine, ensuring that:
1. Markdown syntax is stripped
2. URLs are replaced with link text
3. Pauses are added at appropriate locations
"""

import pytest
from app.tts import preprocess_text_for_tts, preprocess_sentences
from app.tts.text_processor import PAUSE


class TestMarkdownIntegration:
    """Test markdown preprocessing in realistic scenarios."""
    
    def test_article_with_headings(self):
        """Test processing an article with multiple heading levels."""
        text = """# Introduction

This is the introduction.

## Background

Some background information.

### Details

More details here.
"""
        result = preprocess_text_for_tts(text)
        assert "Introduction" in result
        assert "Background" in result
        assert "Details" in result
        assert "#" not in result
        # Should have pauses after headings
        assert result.count(PAUSE) >= 3
    
    def test_documentation_with_lists(self):
        """Test processing documentation with bullet points."""
        text = """Features:

- Fast processing
- High accuracy
- Multiple languages

Steps:

1. Install the package
2. Configure settings
3. Run the application
"""
        result = preprocess_text_for_tts(text)
        assert "Fast processing" in result
        assert "High accuracy" in result
        assert "Multiple languages" in result
        assert "Install the package" in result
        assert "Configure settings" in result
        assert "Run the application" in result
        assert "-" not in result
        # Should have pauses after list items
        assert result.count(PAUSE) >= 6
    
    def test_blog_post_with_links(self):
        """Test processing a blog post with hyperlinks."""
        text = """Check out [our website](https://example.com) for more info.

You can also visit [documentation](https://docs.example.com) or 
contact us at [support page](https://support.example.com).
"""
        result = preprocess_text_for_tts(text)
        assert "our website" in result
        assert "documentation" in result
        assert "support page" in result
        assert "https://" not in result
        assert "example.com" not in result
    
    def test_technical_documentation(self):
        """Test processing technical docs with code and formatting."""
        text = """## Usage

Call the `process()` function with **required** parameters:

```python
result = process(data)
```

> Note: This is important!

The function returns a *list* of results.
"""
        result = preprocess_text_for_tts(text)
        assert "Usage" in result
        assert "process()" in result
        assert "required" in result
        assert "result = process(data)" in result
        assert "Note: This is important!" in result
        assert "list" in result
        # Markdown syntax should be removed
        assert "```" not in result
        assert "**" not in result
        assert "*" not in result or "*list*" not in result
        assert ">" not in result
    
    def test_email_with_formatting(self):
        """Test processing an email with mixed formatting."""
        text = """Hi Team,

Please review the **Q4 Report** attached.

Key points:
- Revenue increased by 15%
- Customer satisfaction up
- New partnerships established

See [full report](https://reports.company.com/q4) for details.

Thanks,
John
"""
        result = preprocess_text_for_tts(text)
        assert "Hi Team" in result
        assert "Q4 Report" in result
        assert "Revenue increased by 15%" in result
        assert "Customer satisfaction up" in result
        assert "New partnerships established" in result
        assert "full report" in result
        assert "Thanks" in result
        assert "John" in result
        assert "https://" not in result
    
    def test_wikipedia_style_article(self):
        """Test processing a Wikipedia-style article."""
        text = """# Python (programming language)

Python is a **high-level** programming language.

## Features

- Easy to learn
- *Versatile*
- Large community

## History

Created by [Guido van Rossum](https://guido.com) in 1991.

> "Python is an experiment in how much freedom programmers can be given."

![Guido](guido.png)
"""
        result = preprocess_text_for_tts(text)
        assert "Python (programming language)" in result
        assert "high-level" in result
        assert "Easy to learn" in result
        assert "Versatile" in result
        assert "Large community" in result
        assert "History" in result
        assert "Guido van Rossum" in result
        assert "1991" in result
        assert "Python is an experiment" in result
        assert "Guido" in result
        # Markdown syntax removed
        assert "#" not in result
        assert "**" not in result
        assert "*" not in result or "*Versatile*" not in result
        assert "[" not in result or "https" not in result
        assert "!" not in result or ".png" not in result
    
    def test_markdown_table(self):
        """Test processing a markdown table."""
        text = """| Feature | Status | Priority |
|---|---|---|
| Authentication | Done | High |
| Database | In Progress | High |
| UI | Planned | Medium |
"""
        result = preprocess_text_for_tts(text)
        assert "Feature" in result
        assert "Status" in result
        assert "Priority" in result
        assert "Authentication" in result
        assert "Done" in result
        assert "Database" in result
        assert "In Progress" in result
        assert "UI" in result
        assert "Planned" in result
        assert "Medium" in result
        # Table formatting removed
        assert "|" not in result
        assert "|---|" not in result
    
    def test_complex_mixed_content(self):
        """Test processing complex content with multiple markdown elements."""
        text = """# Project Overview

This project provides **amazing** features!

## Key Benefits

1. **Speed**: Fastest in class
2. *Reliability*: 99.9% uptime
3. `Easy` integration

## Links

- [Documentation](https://docs.example.com)
- [Support](https://support.example.com)
- ![Logo](logo.png)

> "Best product ever!" - Customer

```
Installation: pip install package
```

---

Contact us for more info.
"""
        result = preprocess_text_for_tts(text)
        # Content should be present
        assert "Project Overview" in result
        assert "amazing" in result
        assert "Key Benefits" in result
        assert "Speed" in result
        assert "Fastest in class" in result
        assert "Reliability" in result
        assert "99.9% uptime" in result
        assert "Easy" in result
        assert "integration" in result
        assert "Documentation" in result
        assert "Support" in result
        assert "Logo" in result
        assert "Best product ever!" in result
        assert "Customer" in result
        assert "Installation: pip install package" in result
        assert "Contact us for more info" in result
        
        # Markdown syntax should be removed
        assert "#" not in result
        assert "**" not in result
        assert "````" not in result
        assert "[" not in result or "https" not in result
        assert "!" not in result or ".png" not in result
        assert ">" not in result
        assert "|" not in result
        
        # Should have pauses for structure
        assert PAUSE in result


class TestStreamingPreprocessing:
    """Test streaming preprocessing for real-time TTS."""
    
    def test_streaming_sentences(self):
        """Test preprocessing sentences in a stream."""
        sentences = [
            "# Heading",
            "This is **bold** text.",
            "- List item",
            "[Link](https://example.com)",
        ]
        result = list(preprocess_sentences(iter(sentences)))
        assert len(result) == 4
        assert PAUSE in result[0]  # Heading
        assert "bold" in result[1] and "**" not in result[1]
        assert PAUSE in result[2]  # List item
        assert "Link" in result[3] and "https" not in result[3]
    
    def test_streaming_with_empty_sentences(self):
        """Test that empty sentences are filtered in streaming."""
        sentences = ["", "   ", "Valid text", "  ", "More text"]
        result = list(preprocess_sentences(iter(sentences)))
        assert result == ["Valid text", "More text"]
    
    def test_streaming_incremental(self):
        """Test incremental streaming preprocessing."""
        # Note: URLs split across chunks won't be processed correctly
        # This is expected - preprocessing works on complete markdown syntax
        chunks = [
            "Check our website for",
            "**more** info.",
        ]
        result = list(preprocess_sentences(iter(chunks)))
        assert len(result) == 2
        assert "our" in result[0]
        assert "website" in result[0]
        assert "more" in result[1] and "**" not in result[1]


class TestEdgeCases:
    """Test edge cases and special scenarios."""
    
    def test_nested_markdown(self):
        """Test nested markdown formatting."""
        text = "***bold and italic***"
        result = preprocess_text_for_tts(text)
        assert "bold" in result
        assert "italic" in result
        assert "***" not in result
    
    def test_malformed_markdown(self):
        """Test malformed markdown is handled gracefully."""
        text = "This has **unclosed bold and *unclosed italic"
        result = preprocess_text_for_tts(text)
        # Should not crash, may keep some formatting
        assert len(result) > 0
    
    def test_multiple_urls_same_line(self):
        """Test multiple URLs on the same line."""
        text = "Visit [Google](https://google.com), [Bing](https://bing.com), and [DuckDuckGo](https://duckduckgo.com)"
        result = preprocess_text_for_tts(text)
        assert "Google" in result
        assert "Bing" in result
        assert "DuckDuckGo" in result
        assert "https://" not in result
    
    def test_url_with_special_characters(self):
        """Test URLs with query parameters and fragments."""
        text = "See [docs](https://example.com/docs?lang=en#section)"
        result = preprocess_text_for_tts(text)
        assert "docs" in result
        assert "https://" not in result
    
    def test_image_without_alt(self):
        """Test images without alt text."""
        text = "![](image.png)"
        result = preprocess_text_for_tts(text)
        assert result.strip() == ""
    
    def test_code_with_backticks_in_text(self):
        """Test inline code containing backticks."""
        text = "Use `` `code` `` for inline code"
        result = preprocess_text_for_tts(text)
        assert "`code`" in result or "code" in result
    
    def test_very_long_header(self):
        """Test very long header text."""
        text = "# " + "A" * 1000
        result = preprocess_text_for_tts(text)
        assert "A" * 100 in result  # At least some of it
        assert "#" not in result
    
    def test_mixed_languages(self):
        """Test markdown with mixed languages."""
        text = """# English Header

This is English.

# Deutsche Überschrift

Das ist Deutsch.
"""
        result = preprocess_text_for_tts(text)
        assert "English Header" in result
        assert "This is English" in result
        assert "Deutsche Überschrift" in result
        assert "Das ist Deutsch" in result
        assert "#" not in result
