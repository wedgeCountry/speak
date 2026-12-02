# TTS Text Preprocessing

This module provides text preprocessing functionality for the Text-to-Speech (TTS) engine. It handles markdown-formatted text by stripping markdown syntax and replacing it with appropriate speech cues (pauses).

## Overview

When text from LLM responses or other sources contains markdown formatting, it needs to be cleaned before being sent to the TTS engine. This module:

1. **Strips markdown syntax** - Removes formatting markers like `#`, `*`, `-`, etc.
2. **Replaces URLs with link text** - Converts `[Google](https://google.com)` to just `Google`
3. **Adds pauses** - Inserts natural pauses (`...`) at structural boundaries (headings, list items, etc.)

## Usage

### Basic Usage

```python
from app.tts import preprocess_text_for_tts

# Simple example
text = "# Introduction\n\nThis is **bold** text."
clean_text = preprocess_text_for_tts(text)
# Result: "Introduction...\n\nThis is bold text."
```

### Streaming Usage

```python
from app.tts import preprocess_sentences

# For streaming TTS
sentences = ["# Header", "- List item", "[Link](https://example.com)"]
for sentence in preprocess_sentences(iter(sentences)):
    # Send to TTS engine
    yield sentence
```

## Supported Markdown Elements

### Headings

```markdown
# Heading 1      → "Heading 1..."
## Heading 2     → "Heading 2..."
### Heading 3    → "Heading 3..."
```

### Lists

```markdown
- Item 1         → "Item 1..."
* Item 2         → "Item 2..."
+ Item 3         → "Item 3..."
1. First         → "First..."
2. Second        → "Second..."
```

### Links

```markdown
[Google](https://google.com)  → "Google"
Visit [our site](https://example.com)  → "Visit our site"
```

### Formatting

```markdown
**bold**        → "bold"
*italic*        → "italic"
`code`          → "code"
~~strikethrough~~ → "strikethrough"
```

### Code Blocks

````markdown
```python
code here
```
              → "code here"
````

### Blockquotes

```markdown
> Quote        → "Quote..."
```

### Tables

```markdown
| Name | Age |  → "Name, Age..."
|---|---|      → (removed)
| John | 30 |  → "John, 30..."
```

### Images

```markdown
![Alt text](image.png)  → "Alt text"
```

### Horizontal Rules

```markdown
---            → "..."
***            → "..."
___            → "..."
```

## Processing Order

The preprocessing applies transformations in this specific order:

1. **Images** - Must be first to avoid URL pattern matching
2. **URLs** - Replace markdown links with link text
3. **Headers** - Remove `#` markers, add pauses
4. **Lists** - Remove list markers, add pauses
5. **Blockquotes** - Remove `>` markers, add pauses
6. **Tables** - Remove table formatting, add pauses
7. **Horizontal Rules** - Replace with pauses
8. **Inline Formatting** - Remove bold, italic, code formatting
9. **Code Blocks** - Remove code block markers

## Pause Marker

The pause marker is defined as `PAUSE = "..."` and is inserted:
- After headings (all levels)
- After list items
- After blockquotes
- After table rows
- At horizontal rules

TTS engines can interpret these pauses naturally, or you can replace them with engine-specific pause markers if needed.

## Integration

The preprocessing is automatically applied in the TTS pipeline:

- `DispatchTTS.synthesize()` - Preprocesses text before synthesis
- `DispatchTTS.synthesize_stream()` - Preprocesses sentences in streaming mode

No manual intervention is needed - markdown is automatically cleaned before reaching the TTS engine.

## Testing

Comprehensive tests are available in:
- `tests/test_text_processor.py` - Unit tests for each function
- `tests/test_markdown_integration.py` - Integration tests for realistic scenarios

Run tests with:
```bash
pytest tests/test_text_processor.py tests/test_markdown_integration.py -v
```

## Demo

A demonstration script is available:
```bash
python scripts/demo_markdown_preprocessing.py
```

## Edge Cases

The processor handles:
- Nested markdown formatting
- Malformed markdown (graceful degradation)
- Multiple URLs on the same line
- URLs with query parameters and fragments
- Images without alt text
- Mixed languages in the same document
- Very long headers and content

## Limitations

- **Streaming**: URLs split across chunks won't be processed correctly (markdown syntax must be complete within a chunk)
- **Complex nesting**: Deeply nested formatting may not be fully processed
- **Custom markdown**: Non-standard markdown extensions may not be recognized
