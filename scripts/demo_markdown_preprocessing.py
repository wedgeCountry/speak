#!/usr/bin/env python
"""
Demonstration of markdown preprocessing for TTS.

This script shows how markdown content is transformed before being sent
to the TTS engine, with markdown syntax removed and pauses added.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.tts.text_processor import preprocess_text_for_tts, PAUSE


def demo():
    print("=" * 80)
    print("MARKDOWN PREPROCESSING FOR TTS - DEMONSTRATION")
    print("=" * 80)
    print()
    
    examples = [
        (
            "Simple Heading",
            "# Introduction to Python",
        ),
        (
            "Multiple Headings",
            """# Main Title
## Section 1
### Subsection""",
        ),
        (
            "Bullet List",
            """- First item
- Second item
- Third item""",
        ),
        (
            "Numbered List",
            """1. Step one
2. Step two
3. Step three""",
        ),
        (
            "Links",
            """Visit [Google](https://google.com) for search.
Check [Documentation](https://docs.python.org) for more info.""",
        ),
        (
            "Bold and Italic",
            """This is **bold** text.
This is *italic* text.
This is ***both***.""",
        ),
        (
            "Code",
            """Use the `print()` function.

```python
def hello():
    print("Hello")
```""",
        ),
        (
            "Blockquote",
            """> This is an important quote.
> Remember this!""",
        ),
        (
            "Table",
            """| Name | Age | City |
|---|---|---|
| John | 30 | NYC |
| Jane | 25 | LA |""",
        ),
        (
            "Image",
            """Here is a diagram:

![Architecture Diagram](diagram.png)""",
        ),
        (
            "Complex Document",
            """# Project Overview

This project provides **amazing** features!

## Key Benefits

1. **Speed**: Fastest in class
2. *Reliability*: 99.9% uptime
3. `Easy` integration

## Links

- [Documentation](https://docs.example.com)
- [Support](https://support.example.com)

> "Best product ever!" - Customer

---

Contact us for more info.""",
        ),
    ]
    
    for title, markdown_text in examples:
        print(f"\n{'=' * 80}")
        print(f"EXAMPLE: {title}")
        print(f"{'=' * 80}")
        print("\nORIGINAL MARKDOWN:")
        print("-" * 80)
        print(markdown_text)
        print("-" * 80)
        
        processed = preprocess_text_for_tts(markdown_text)
        
        print("\nPROCESSED FOR TTS:")
        print("-" * 80)
        print(processed)
        print("-" * 80)
        
        # Show what changed
        print("\nCHANGES:")
        if PAUSE in processed:
            pause_count = processed.count(PAUSE)
            print(f"  • Added {pause_count} pause(s) for natural speech rhythm")
        if "#" not in processed and "#" in markdown_text:
            print("  • Removed heading markers (#)")
        if "-" not in processed and "-" in markdown_text:
            print("  • Removed list markers (-)")
        if "[" not in processed and "[" in markdown_text:
            print("  • Replaced URLs with link text")
        if "**" not in processed and "**" in markdown_text:
            print("  • Removed bold formatting (**)")
        if "*" not in processed and "*" in markdown_text and "**" not in markdown_text:
            print("  • Removed italic formatting (*)")
        if "```" not in processed and "```" in markdown_text:
            print("  • Removed code block markers")
        if "|" not in processed and "|" in markdown_text:
            print("  • Removed table formatting")
        if "!" not in processed and "!" in markdown_text:
            print("  • Removed image markers")
        
        print()
    
    print("=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print()
    print("Summary:")
    print("  • Markdown syntax is stripped from the text")
    print("  • URLs are replaced with their link text (not read aloud)")
    print("  • Pauses (...) are added after headings, list items, and other structural elements")
    print("  • The result is clean, natural-sounding text ready for TTS")
    print()


if __name__ == "__main__":
    demo()
