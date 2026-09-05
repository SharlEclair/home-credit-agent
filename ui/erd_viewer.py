import streamlit as st

HOME_CREDIT_MERMAID_ERD = """
erDiagram
    application_train ||--o{ bureau : "1:N (SK_ID_CURR)"
    application_train ||--o{ previous_application : "1:N (SK_ID_CURR)"

    application_train {
        int SK_ID_CURR PK "Client ID"
        int TARGET "Default (1=Late/Default, 0=Paid)"
        string NAME_CONTRACT_TYPE "Cash / Revolving loans"
        string CODE_GENDER "Gender"
        float AMT_INCOME_TOTAL "Total Income"
        float AMT_CREDIT "Credit Amount"
        float AMT_ANNUITY "Loan Annuity"
        int CNT_CHILDREN "Number of Children"
    }

    bureau {
        int SK_ID_BUREAU PK "Bureau Credit ID"
        int SK_ID_CURR FK "Client ID"
        string CREDIT_ACTIVE "Active / Closed / Sold"
        float AMT_CREDIT_SUM "Total Current Credit"
        float AMT_CREDIT_SUM_DEBT "Total Debt"
        float AMT_CREDIT_SUM_OVERDUE "Total Overdue"
        int CNT_CREDIT_PROLONG "Credit Prolong Count"
    }

    previous_application {
        int SK_ID_PREV PK "Prev Application ID"
        int SK_ID_CURR FK "Client ID"
        string NAME_CONTRACT_STATUS "Approved / Refused / Canceled"
        float AMT_APPLICATION "Applied Amount"
        float AMT_CREDIT "Contracted Credit"
        float AMT_ANNUITY "Previous Annuity"
        int DAYS_DECISION "Relative Days to Decision"
    }
"""

def render_warehouse_erd_expander():
    """Renders the Warehouse Entity-Relationship Diagram inside a collapsible container."""
    with st.expander("🏛️ Data Warehouse Schema (ERD)", expanded=False):
        st.markdown(
            "The Home Credit lakehouse consists of **3 relational parquet tables** connected via the primary join key `SK_ID_CURR`:"
        )
        st.mermaid_chart(HOME_CREDIT_MERMAID_ERD.strip(), width="stretch")
        st.caption(
            "💡 **Query Tip**: When joining `bureau` or `previous_application` with `application_train`, "
            "always pre-aggregate at the `SK_ID_CURR` level to prevent row Cartesian explosion."
        )
