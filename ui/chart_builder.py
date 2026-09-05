from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.express as px
import streamlit as st

COLOR_PALETTE = [
    "#3B82F6",  # Blue
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#EF4444",  # Red
    "#8B5CF6",  # Purple
    "#06B6D4",  # Cyan
    "#EC4899",  # Pink
]

def render_dynamic_chart(
    data: Optional[List[Dict[str, Any]]],
    recommended_chart_type: Optional[str] = None,
    chart_x: Optional[str] = None,
    chart_y: Optional[str] = None,
    key_prefix: str = "chart"
) -> bool:
    """
    Renders an interactive client-side Plotly chart switcher with Bar, Line, Scatter, and Pie views.
    Returns True if a chart was successfully rendered, False otherwise.
    """
    if not data or not isinstance(data, list) or len(data) == 0:
        return False
        
    try:
        df = pd.DataFrame(data)
    except Exception:
        return False
        
    if df.empty or len(df) < 1 or len(df.columns) < 2:
        return False
        
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    all_cols = df.columns.tolist()
    non_numeric_cols = [c for c in all_cols if c not in numeric_cols]
    
    if not numeric_cols:
        # Cannot plot without at least one numeric column
        return False
        
    # Determine X-axis (category/independent variable)
    if chart_x and chart_x in all_cols:
        x_col = chart_x
    elif non_numeric_cols:
        x_col = non_numeric_cols[0]
    else:
        x_col = all_cols[0]
        
    # Determine Y-axis (numeric metric)
    if chart_y and chart_y in numeric_cols:
        y_col = chart_y
    else:
        # Pick the first numeric column that is not x_col, or first numeric
        candidate_y = [c for c in numeric_cols if c != x_col]
        y_col = candidate_y[0] if candidate_y else numeric_cols[0]
        
    # Normalize recommended chart type
    rec_type = (recommended_chart_type or "bar").strip().lower()
    chart_type_map = {
        "bar": "Bar",
        "line": "Line",
        "scatter": "Scatter",
        "pie": "Pie"
    }
    default_chart = chart_type_map.get(rec_type, "Bar")
    
    # Render modern segmented control for instantaneous client-side switching
    chart_options = ["Bar", "Line", "Scatter", "Pie"]
    
    col_ctrl, col_info = st.columns([3, 1], vertical_alignment="center")
    with col_ctrl:
        selected_type = st.segmented_control(
            "Chart Type",
            options=chart_options,
            default=default_chart,
            key=f"{key_prefix}_type_selector",
            label_visibility="collapsed"
        )
        if not selected_type:
            selected_type = default_chart
            
    with col_info:
        if chart_x or chart_y:
            st.caption(f":small[Axes: `{x_col}` vs `{y_col}`]")
        else:
            st.caption(":small[Auto-inferred axes]")

    try:
        fig = None
        if selected_type == "Bar":
            fig = px.bar(
                df,
                x=x_col,
                y=y_col,
                color_discrete_sequence=COLOR_PALETTE,
                title=f"{y_col} by {x_col}"
            )
        elif selected_type == "Line":
            fig = px.line(
                df,
                x=x_col,
                y=y_col,
                markers=True,
                color_discrete_sequence=COLOR_PALETTE,
                title=f"{y_col} across {x_col}"
            )
        elif selected_type == "Scatter":
            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color_discrete_sequence=COLOR_PALETTE,
                title=f"Distribution: {y_col} vs {x_col}"
            )
        elif selected_type == "Pie":
            # For Pie chart, limit slices if too many to avoid cluttered chart
            pie_df = df.head(12) if len(df) > 12 else df
            fig = px.pie(
                pie_df,
                names=x_col,
                values=y_col,
                hole=0.4,
                color_discrete_sequence=COLOR_PALETTE,
                title=f"Proportion of {y_col} by {x_col}"
            )
            
        if fig:
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="sans-serif", color="#E2E8F0"),
                margin=dict(l=20, r=20, t=40, b=20),
                hoverlabel=dict(bgcolor="#1E293B", font_size=12)
            )
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_plot_{selected_type}")
            return True
    except Exception as e:
        with st.expander("Visualization Notice"):
            st.caption(f"Could not render {selected_type} chart: {e}")
            
    return False
