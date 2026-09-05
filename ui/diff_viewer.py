import difflib
import json
from typing import List, Optional
import streamlit as st
import streamlit.components.v1 as components

def generate_unified_diff(
    old_code: str,
    new_code: str,
    old_label: str = "Draft 1 (Failed)",
    new_label: str = "Draft 2 (Healed)"
) -> str:
    """Generates a standard unified diff string between two code snippets."""
    old_lines = old_code.strip().splitlines()
    new_lines = new_code.strip().splitlines()
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=old_label,
        tofile=new_label,
        lineterm=""
    )
    return "\n".join(diff)

def render_diff2html(
    diff_text: str,
    output_format: str = "side-by-side",
    height: int = 360
):
    """Renders a git-style visual diff using diff2html inside a secure Streamlit component."""
    diff_json = json.dumps(diff_text)
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <link rel="stylesheet" type="text/css" href="https://cdn.jsdelivr.net/npm/diff2html/bundles/css/diff2html.min.css" />
      <script type="text/javascript" src="https://cdn.jsdelivr.net/npm/diff2html/bundles/js/diff2html-ui.min.js"></script>
      <style>
        body {{
          margin: 0;
          padding: 4px;
          background-color: transparent;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }}
        .d2h-wrapper {{
          border-radius: 8px;
          overflow: hidden;
          font-size: 12.5px;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        }}
        .d2h-file-header {{
          background-color: #1e293b;
          color: #f8fafc;
          padding: 8px 14px;
          font-weight: 600;
        }}
        .d2h-file-name {{
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
      </style>
    </head>
    <body>
      <div id="diff-target"></div>
      <script>
        document.addEventListener('DOMContentLoaded', () => {{
          const diffString = {diff_json};
          const target = document.getElementById('diff-target');
          if (target && diffString) {{
            const diff2htmlUi = new Diff2HtmlUI(target, diffString, {{
              drawFileList: false,
              matching: 'lines',
              outputFormat: '{output_format}',
              synchronisedScroll: true
            }});
            diff2htmlUi.draw();
          }}
        }});
      </script>
    </body>
    </html>
    """
    components.html(html_content, height=height, scrolling=True)

def render_sql_self_healing_diff(drafts: Optional[List[str]], key_prefix: str = "diff"):
    """
    Renders the SQL Self-Healing Diff Viewer when multiple drafts are present in the trace.
    Shows the progression from failed attempt(s) to the healed final query.
    """
    if not drafts or len(drafts) < 2:
        return

    st.markdown("#### 🔄 SQL Self-Healing Diff Viewer")
    st.caption("The agent automatically detected execution or semantic issues and iteratively healed the query:")

    draft_count = len(drafts)
    
    # Selection of which versions to compare
    if draft_count == 2:
        old_sql = drafts[0]
        new_sql = drafts[1]
        old_label = "Draft 1 (Failed)"
        new_label = "Draft 2 (Healed)"
    else:
        comp_options = [f"Draft 1 (Initial) vs Draft {draft_count} (Final Healed)"]
        for i in range(1, draft_count):
            comp_options.append(f"Draft {i} vs Draft {i+1}")
            
        selected_comp = st.selectbox(
            "Select iteration comparison:",
            options=comp_options,
            key=f"{key_prefix}_comp_select"
        )
        if "Initial" in selected_comp:
            old_sql = drafts[0]
            new_sql = drafts[-1]
            old_label = "Draft 1 (Initial)"
            new_label = f"Draft {draft_count} (Final Healed)"
        else:
            parts = selected_comp.split(" vs ")
            idx1 = int(parts[0].replace("Draft ", "")) - 1
            idx2 = int(parts[1].replace("Draft ", "")) - 1
            old_sql = drafts[idx1]
            new_sql = drafts[idx2]
            old_label = f"Draft {idx1+1}"
            new_label = f"Draft {idx2+1}"

    # Calculate diff
    diff_text = generate_unified_diff(old_sql, new_sql, old_label=old_label, new_label=new_label)
    
    if not diff_text.strip():
        st.info("No text changes between selected drafts.")
        return

    # Render diff2html side-by-side view
    render_diff2html(diff_text, output_format="side-by-side", height=380)

    # Optional fallback view for raw diff
    with st.expander("View Raw Git Diff"):
        st.code(diff_text, language="diff")
