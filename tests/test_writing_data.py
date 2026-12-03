from __future__ import annotations

from chained_transformer.writing_data import code_share, to_markdown


def test_html_answers_become_markdown_with_fences_lists_and_quotes() -> None:
    source = (
        "<p>Use <code>ls -la</code> and <strong>never</strong> this:</p>"
        "<pre><code>rm -rf /\n</code></pre><ul><li>one</li><li>two <em>x</em></li></ul>"
        "<blockquote>\n<p>quoted text</p>\n</blockquote><ol><li>a</li><li>b</li></ol>"
        "<p>Tom &amp; Jerry</p><img src='x.png'>"
    )
    text, images = to_markdown(source)
    assert images == 1
    assert text == (
        "Use `ls -la` and **never** this:\n\n```\nrm -rf /\n```\n\n- one\n- two *x*\n\n"
        "> quoted text\n\n1. a\n2. b\n\nTom & Jerry"
    )
    assert 0.0 < code_share(text) < 0.5
