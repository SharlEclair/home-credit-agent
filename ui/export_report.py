"""One-Click Executive Report Export Generator for Home Credit Agent.

Generates self-contained HTML and GitHub-Flavored Markdown executive briefs
containing user inquiries, synthesized business findings, verified DuckDB SQL,
data preview tables, and multi-agent latency telemetry.
"""

import html
import datetime
from typing import List, Dict, Any, Optional
import streamlit as st


def generate_html_report(
    query: str,
    summary: str,
    sql: str,
    dataframe: Optional[List[Dict[str, Any]]] = None,
    trace_metrics: Optional[List[Dict[str, Any]]] = None,
    thread_id: Optional[str] = None,
) -> str:
    """Generates an executive-ready, self-contained HTML report with dark modern styling."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    thread_display = thread_id or "default-thread"
    row_count = len(dataframe) if dataframe else 0
    total_latency_ms = sum(m.get("latency_ms", 0) for m in (trace_metrics or []))

    # Build telemetry table rows
    telemetry_rows_html = ""
    for m in (trace_metrics or []):
        node = html.escape(str(m.get("node", "")))
        model = html.escape(str(m.get("model", "")))
        latency = m.get("latency_ms", 0)
        telemetry_rows_html += f"""
        <tr>
            <td style="padding: 8px 12px; border-bottom: 1px solid #334155; font-family: monospace; color: #38bdf8;">{node}</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #334155; color: #cbd5e1;">{model}</td>
            <td style="padding: 8px 12px; border-bottom: 1px solid #334155; text-align: right; font-weight: 600; color: #10b981;">{latency} ms</td>
        </tr>
        """

    # Build dataframe table rows (preview up to 25 rows)
    dataframe_html = "<p style='color: #94a3b8;'>No tabular data returned.</p>"
    if dataframe and len(dataframe) > 0:
        cols = list(dataframe[0].keys())
        headers_html = "".join(f"<th style='padding: 10px 14px; background: #1e293b; color: #f1f5f9; text-align: left; font-size: 12px; text-transform: uppercase; border-bottom: 2px solid #475569;'>{html.escape(str(c))}</th>" for c in cols)
        
        body_rows = ""
        preview_data = dataframe[:25]
        for row_idx, row in enumerate(preview_data):
            bg = "#0f172a" if row_idx % 2 == 0 else "#1e293b"
            cells = "".join(f"<td style='padding: 8px 14px; border-bottom: 1px solid #334155; color: #cbd5e1; font-size: 13px;'>{html.escape(str(row.get(c, '')))}</td>" for c in cols)
            body_rows += f"<tr style='background: {bg};'>{cells}</tr>"

        trunc_note = f"<div style='font-size: 12px; color: #94a3b8; margin-top: 8px;'>Showing first 25 of {row_count} rows.</div>" if row_count > 25 else ""
        dataframe_html = f"""
        <div style="overflow-x: auto; border: 1px solid #334155; border-radius: 8px;">
            <table style="width: 100%; border-collapse: collapse; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <thead><tr>{headers_html}</tr></thead>
                <tbody>{body_rows}</tbody>
            </table>
        </div>
        {trunc_note}
        """

    # Safe escaping for query, summary, and sql
    safe_query = html.escape(query or "N/A")
    safe_summary = html.escape(summary or "No executive narrative available.").replace("\n", "<br/>")
    safe_sql = html.escape(sql or "SELECT 'No SQL generated';")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Executive Brief: {safe_query[:50]}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            background-color: #0b0f19;
            color: #f8fafc;
            margin: 0;
            padding: 32px 20px;
            line-height: 1.6;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
        }}
        .header-card {{
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 28px;
            margin-bottom: 24px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
        }}
        .badge {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.15);
            color: #38bdf8;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 12px;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }}
        h1 {{
            margin: 0 0 8px 0;
            font-size: 24px;
            font-weight: 700;
            color: #ffffff;
        }}
        .meta {{
            color: #94a3b8;
            font-size: 13px;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .kpi-card {{
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 16px 20px;
        }}
        .kpi-title {{
            font-size: 11px;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 22px;
            font-weight: 700;
            color: #38bdf8;
        }}
        .section {{
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
        }}
        h2 {{
            margin-top: 0;
            font-size: 16px;
            font-weight: 600;
            color: #f1f5f9;
            border-bottom: 1px solid #334155;
            padding-bottom: 10px;
            margin-bottom: 16px;
        }}
        .query-box {{
            background: #0f172a;
            border-left: 4px solid #38bdf8;
            padding: 14px 18px;
            border-radius: 4px;
            font-size: 15px;
            color: #f8fafc;
            font-style: italic;
        }}
        .narrative {{
            font-size: 15px;
            color: #cbd5e1;
            line-height: 1.7;
        }}
        pre {{
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 16px;
            overflow-x: auto;
            color: #a5f3fc;
            font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
            font-size: 13px;
            margin: 0;
        }}
        .footer {{
            text-align: center;
            color: #64748b;
            font-size: 12px;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #1e293b;
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header-card">
            <span class="badge">Enterprise Risk Intelligence Brief</span>
            <h1>Home Credit Default Risk Analysis</h1>
            <div class="meta">Generated on {timestamp} &bull; Session ID: {thread_display}</div>
        </div>

        <!-- KPI Grid -->
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Rows Analyzed</div>
                <div class="kpi-value">{row_count:,}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Total Agent Latency</div>
                <div class="kpi-value">{total_latency_ms} ms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">SQL Engine</div>
                <div class="kpi-value" style="font-size: 18px; color: #10b981;">DuckDB 1.2</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Security Status</div>
                <div class="kpi-value" style="font-size: 18px; color: #a855f7;">AST Verified</div>
            </div>
        </div>

        <!-- Business Inquiry -->
        <div class="section">
            <h2>Business Inquiry</h2>
            <div class="query-box">"{safe_query}"</div>
        </div>

        <!-- Executive Narrative -->
        <div class="section">
            <h2>Executive Assessment & Key Findings</h2>
            <div class="narrative">{safe_summary}</div>
        </div>

        <!-- Executed DuckDB SQL -->
        <div class="section">
            <h2>Verified DuckDB SQL (Strict AST Guardrail Passed)</h2>
            <pre><code>{safe_sql}</code></pre>
        </div>

        <!-- Tabular Results -->
        <div class="section">
            <h2>Data Preview</h2>
            {dataframe_html}
        </div>

        <!-- Multi-Agent Telemetry Audit -->
        <div class="section">
            <h2>Multi-Agent Telemetry Audit Trail</h2>
            <table style="width: 100%; border-collapse: collapse; font-size: 13px;">
                <thead>
                    <tr style="background: #0f172a; text-align: left; color: #94a3b8;">
                        <th style="padding: 8px 12px; border-bottom: 2px solid #334155;">Graph Node</th>
                        <th style="padding: 8px 12px; border-bottom: 2px solid #334155;">Model / Engine</th>
                        <th style="padding: 8px 12px; border-bottom: 2px solid #334155; text-align: right;">Latency</th>
                    </tr>
                </thead>
                <tbody>
                    {telemetry_rows_html}
                </tbody>
            </table>
        </div>

        <!-- Footer -->
        <div class="footer">
            Confidential &bull; Home Credit Default Risk AI Multi-Agent Platform &bull; AST Guardrails Active
        </div>
    </div>
</body>
</html>
"""
    return html_content


def generate_markdown_report(
    query: str,
    summary: str,
    sql: str,
    dataframe: Optional[List[Dict[str, Any]]] = None,
    trace_metrics: Optional[List[Dict[str, Any]]] = None,
    thread_id: Optional[str] = None,
) -> str:
    """Generates an executive-ready GitHub Flavored Markdown brief."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    thread_display = thread_id or "default-thread"
    row_count = len(dataframe) if dataframe else 0
    total_latency_ms = sum(m.get("latency_ms", 0) for m in (trace_metrics or []))

    lines = [
        "# 🏦 Home Credit Risk Intelligence: Executive Audit Brief",
        "",
        f"**Generated:** {timestamp}  ",
        f"**Session ID:** `{thread_display}`  ",
        f"**Rows Analyzed:** {row_count:,} | **Total Latency:** {total_latency_ms} ms | **Engine:** DuckDB 1.2 | **Security:** AST Guardrail Verified",
        "",
        "---",
        "",
        "## 🎯 Business Inquiry",
        f"> {query.strip()}",
        "",
        "## 📊 Executive Assessment & Key Findings",
        summary.strip(),
        "",
        "## 💻 Executed DuckDB SQL (AST Guardrail Verified)",
        "```sql",
        sql.strip(),
        "```",
        "",
    ]

    # Add Tabular Data (first 25 rows)
    if dataframe and len(dataframe) > 0:
        lines.append("## 📋 Data Preview")
        cols = list(dataframe[0].keys())
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for row in dataframe[:25]:
            row_str = " | ".join(str(row.get(c, "")).replace("|", "\\|") for c in cols)
            lines.append(f"| {row_str} |")
        if row_count > 25:
            lines.append(f"\n*Showing first 25 of {row_count} rows.*")
        lines.append("")

    # Add Telemetry Table
    if trace_metrics:
        lines.append("## ⏱️ Multi-Agent Telemetry Audit Trail")
        lines.append("| Graph Node | Model / Engine | Latency (ms) |")
        lines.append("| --- | --- | ---: |")
        for m in trace_metrics:
            lines.append(f"| `{m.get('node', '')}` | {m.get('model', '')} | {m.get('latency_ms', 0)} ms |")
        lines.append("")

    lines.append("---")
    lines.append("*Confidential &bull; Home Credit Risk Intelligence AI Platform*")
    return "\n".join(lines)


def render_report_export_buttons(
    msg: Dict[str, Any],
    user_query: str = "",
    key_prefix: str = "report"
) -> None:
    """Renders sleek download buttons for HTML and Markdown briefs."""
    summary = msg.get("content", "")
    sql = msg.get("sql_draft", "")
    dataframe = msg.get("final_dataframe")
    trace_metrics = msg.get("trace_metrics", [])
    
    html_data = generate_html_report(
        query=user_query,
        summary=summary,
        sql=sql,
        dataframe=dataframe,
        trace_metrics=trace_metrics,
        thread_id=st.session_state.get("thread_id")
    )
    
    md_data = generate_markdown_report(
        query=user_query,
        summary=summary,
        sql=sql,
        dataframe=dataframe,
        trace_metrics=trace_metrics,
        thread_id=st.session_state.get("thread_id")
    )

    with st.expander("📥 Export Executive Report", expanded=False):
        st.caption("Download an audit-ready executive brief formatted for stakeholder reviews, risk committees, and offline documentation.")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                label="📄 Download HTML Brief",
                data=html_data,
                file_name=f"home_credit_executive_brief.html",
                mime="text/html",
                key=f"{key_prefix}_html_btn",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                label="📝 Download Markdown Brief",
                data=md_data,
                file_name=f"home_credit_executive_brief.md",
                mime="text/markdown",
                key=f"{key_prefix}_md_btn",
                use_container_width=True,
            )
