# Quick Reference: Markdown to TTS

## What Happens Automatically

When you send text to the TTS engine, markdown is automatically processed:

### ✅ Supported Transformations

| Markdown | Becomes | Example |
|----------|---------|---------|
| `# Heading` | `Heading...` | `# Intro` → `Intro...` |
| `- Item` | `Item...` | `- Apples` → `Apples...` |
| `1. First` | `First...` | `1. Start` → `Start...` |
| `[text](url)` | `text` | `[Google](https://...)` → `Google` |
| `**bold**` | `bold` | `**important**` → `important` |
| `*italic*` | `italic` | `*note*` → `note` |
| `` `code` `` | `code` | `` `print()` `` → `print()` |
| `> quote` | `quote...` | `> Hello` → `Hello...` |
| `![alt](img)` | `alt` | `![Logo](logo.png)` → `Logo` |
| `\| table \|` | `cell, cell...` | `\| Name \| Age \|` → `Name, Age...` |
| `---` | `...` | `---` → `...` |

## Usage

### No Code Changes Needed!

The preprocessing happens automatically. Just send markdown text:

```python
# Before (what you send)
text = "# Hello\n\nThis is **bold** and [linked](https://example.com)."

# After (what TTS receives)
# "Hello...\n\nThis is bold and linked."
```

### Manual Preprocessing (Optional)

If you need to preprocess manually:

```python
from app.tts import preprocess_text_for_tts

clean = preprocess_text_for_tts("# Heading\n- Item")
# Returns: "Heading...\nItem..."
```

## Pause Behavior

Pauses (`...`) are added for natural speech rhythm:

- **After headings**: Gives time to process section changes
- **After list items**: Separates items clearly  
- **After quotes**: Indicates end of quoted material
- **At dividers**: Marks major transitions

## Examples

### Example 1: LLM Response
```markdown
## Summary

The results show **significant improvement**:

- Accuracy: 95%
- Speed: 2x faster

See [report](https://example.com/report) for details.
```

**Spoken as:**
> "Summary... The results show significant improvement: Accuracy: 95%... Speed: 2x faster... See report for details."

### Example 2: Documentation
```markdown
# Installation

1. Download the package
2. Run `pip install`
3. Configure settings

> Note: Requires Python 3.8+
```

**Spoken as:**
> "Installation... Download the package... Run pip install... Configure settings... Note: Requires Python 3.8+..."

### Example 3: Email
```markdown
Hi Team,

Please review the **Q4 Report**:

- Revenue ↑ 15%
- Costs ↓ 5%

[Full report](https://reports.co/q4)

Thanks,
John
```

**Spoken as:**
> "Hi Team, Please review the Q4 Report: Revenue up 15%... Costs down 5%... Full report... Thanks, John"

## Tips

### ✅ Do
- Use markdown naturally in LLM responses
- Include links with descriptive text
- Use headings for structure
- Use lists for items

### ❌ Don't
- Worry about markdown in TTS text (it's handled automatically)
- Try to manually strip markdown (it's done for you)
- Worry about URLs being read aloud (they're replaced)

## Troubleshooting

### Issue: URL is being read character-by-character
**Solution:** Make sure it's in markdown link format: `[text](url)` not just `url`

### Issue: No pauses in speech
**Solution:** Add markdown structure (headings, lists) to create natural breaks

### Issue: Code is being read weirdly
**Solution:** Use inline code (`` `code` ``) or code blocks (``` ``` ``)

## Testing

Test your markdown:
```bash
# Run the demo
python scripts/demo_markdown_preprocessing.py

# Run tests
pytest tests/test_text_processor.py -v
pytest tests/test_markdown_integration.py -v
```

## Advanced

### Streaming
Markdown must be complete within each chunk:
```python
# ✅ Good - complete link in one chunk
chunks = ["Visit [Google](https://google.com)", " for search"]

# ❌ Bad - link split across chunks  
chunks = ["Visit [Google", "](https://google.com) for search"]
```

### Custom Pause Marker
To change the pause marker (advanced):
```python
from app.tts.text_processor import PAUSE
# Modify PAUSE constant in text_processor.py
```

## More Info

- Full documentation: `app/tts/TEXT_PROCESSING.md`
- Implementation details: `MARKDOWN_TTS_IMPLEMENTATION.md` (same `docs/` folder)
- Code: `app/tts/text_processor.py`
- Tests: `tests/test_text_processor.py`, `tests/test_markdown_integration.py`
