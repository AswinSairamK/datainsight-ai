# ============================================================
# DataInsight AI — Your AI Data Analyst
# ============================================================
# Phase 1: Data Upload + Preprocessing + Summary Statistics
# Upload any dataset → Get instant analysis with AI explanations
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import json
import os
from scipy import stats as scipy_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# --- Page Config ---
st.set_page_config(
    page_title="DataInsight AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1B4D3E 0%, #2E8B57 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-top: -10px;
        margin-bottom: 30px;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 12px;
        padding: 20px;
        border-left: 4px solid #2E8B57;
    }
    .insight-box {
        background: #f0f7f4;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #d4edda;
        margin: 10px 0;
    }
    .warning-box {
        background: #fff3cd;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #ffc107;
        margin: 10px 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# AI Service — Groq Integration
# ============================================================

def get_ai_explanation(prompt: str) -> str:
    """Get AI explanation from Groq API."""
    try:
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            try:
                api_key = st.secrets.get("GROQ_API_KEY", "")
            except:
                pass

        if not api_key:
            return "AI explanation unavailable. Add GROQ_API_KEY to use AI features."

        import requests
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a senior data analyst. Explain data analysis concepts clearly and concisely. Always relate findings to business impact. Use simple language that non-technical stakeholders can understand. Be specific with numbers. Keep responses under 200 words."
                    },
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 500,
                "temperature": 0.3
            },
            timeout=30
        )
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"AI explanation temporarily unavailable: {str(e)}"
    
# ============================================================
# PDF Report Generator
# ============================================================

def generate_pdf_report(df, file_name, ai_summary=""):
    """Generate a professional PDF analytics report."""
    from fpdf import FPDF
    import tempfile

    class AnalyticsReport(FPDF):
        def header(self):
            self.set_font('Helvetica', 'B', 10)
            self.set_text_color(46, 139, 87)
            self.cell(0, 8, 'DataInsight AI - Analytics Report', 0, 0, 'L')
            self.set_text_color(150, 150, 150)
            self.set_font('Helvetica', '', 8)
            self.cell(0, 8, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}', 0, 1, 'R')
            self.set_draw_color(46, 139, 87)
            self.set_line_width(0.5)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(4)

        def footer(self):
            self.set_y(-15)
            self.set_font('Helvetica', 'I', 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')

        def section_title(self, title):
            self.set_font('Helvetica', 'B', 14)
            self.set_text_color(10, 37, 64)
            self.ln(6)
            cleaned = str(title).replace('\u2014', '-').replace('\u2013', '-')
            self.cell(0, 10, cleaned, 0, 1, 'L')
            self.set_draw_color(46, 139, 87)
            self.set_line_width(0.3)
            self.line(10, self.get_y(), 80, self.get_y())
            self.ln(4)

        def sub_title(self, title):
            self.set_font('Helvetica', 'B', 11)
            self.set_text_color(50, 50, 50)
            self.ln(3)
            cleaned = str(title).replace('\u2014', '-').replace('\u2013', '-')
            self.cell(0, 8, cleaned, 0, 1, 'L')
            self.ln(2)

        def body_text(self, text):
            self.set_font('Helvetica', '', 10)
            self.set_text_color(60, 60, 60)
            cleaned = str(text).replace('\u2014', '-').replace('\u2013', '-').replace('\u201c', '"').replace('\u201d', '"').replace('\u2018', "'").replace('\u2019', "'").replace('\u2022', '-').replace('\u2026', '...')
            self.multi_cell(0, 5, cleaned)
            self.ln(2)

        def stat_row(self, label, value):
            self.set_font('Helvetica', '', 10)
            self.set_text_color(100, 100, 100)
            cleaned_label = str(label).replace('\u2014', '-').replace('\u2013', '-')
            cleaned_value = str(value).replace('\u2014', '-').replace('\u2013', '-')
            self.cell(70, 6, cleaned_label, 0, 0, 'L')
            self.set_font('Helvetica', 'B', 10)
            self.set_text_color(10, 37, 64)
            self.cell(0, 6, cleaned_value, 0, 1, 'L')

        def add_table(self, headers, data, col_widths=None):
            if col_widths is None:
                col_widths = [190 / len(headers)] * len(headers)

            # Header
            self.set_font('Helvetica', 'B', 9)
            self.set_fill_color(46, 139, 87)
            self.set_text_color(255, 255, 255)
            for i, header in enumerate(headers):
                self.cell(col_widths[i], 7, str(header)[:20], 1, 0, 'C', True)
            self.ln()

            # Data rows
            self.set_font('Helvetica', '', 8)
            self.set_text_color(60, 60, 60)
            for row_idx, row in enumerate(data):
                if row_idx % 2 == 0:
                    self.set_fill_color(245, 245, 245)
                else:
                    self.set_fill_color(255, 255, 255)
                for i, cell in enumerate(row):
                    cell_text = str(cell)[:25] if len(str(cell)) > 25 else str(cell)
                    self.cell(col_widths[i], 6, cell_text, 1, 0, 'C', True)
                self.ln()
            self.ln(4)

    # Create PDF
    pdf = AnalyticsReport()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # Clean text helper - remove unsupported characters
    def clean(text):
        return str(text).replace('—', '-').replace('–', '-').replace('"', '"').replace('"', '"').replace("'", "'").replace("'", "'").replace('•', '-').replace('…', '...')

    # ---- Cover Page ----
    pdf.add_page()
    pdf.ln(40)
    pdf.set_font('Helvetica', 'B', 32)
    pdf.set_text_color(10, 37, 64)
    pdf.cell(0, 15, 'Data Analytics Report', 0, 1, 'C')
    pdf.ln(5)
    pdf.set_font('Helvetica', '', 16)
    pdf.set_text_color(46, 139, 87)
    pdf.cell(0, 10, 'Powered by DataInsight AI', 0, 1, 'C')
    pdf.ln(15)
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, f'Dataset: {file_name}', 0, 1, 'C')
    pdf.cell(0, 8, f'Rows: {len(df):,} | Columns: {len(df.columns)}', 0, 1, 'C')
    pdf.cell(0, 8, f'Report Date: {datetime.now().strftime("%B %d, %Y")}', 0, 1, 'C')

    # ---- Page 2: Executive Summary ----
    pdf.add_page()
    pdf.section_title('1. Executive Summary')

    if ai_summary:
        pdf.body_text(ai_summary)
    else:
        total_nulls = df.isnull().sum().sum()
        total_cells = df.shape[0] * df.shape[1]
        completeness = ((total_cells - total_nulls) / total_cells * 100)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        summary = (
            f"This report analyzes the dataset '{file_name}' containing {len(df):,} records across {len(df.columns)} variables. "
            f"The dataset includes {len(numeric_cols)} numeric and {len(cat_cols)} categorical columns. "
            f"Data completeness is {completeness:.1f}% with {total_nulls:,} missing values. "
            f"There are {df.duplicated().sum():,} duplicate rows detected."
        )
        pdf.body_text(clean(summary))

    # ---- Dataset Overview ----
    pdf.section_title('2. Dataset Overview')

    pdf.sub_title('2.1 General Information')
    pdf.stat_row('Total Rows:', f'{len(df):,}')
    pdf.stat_row('Total Columns:', f'{len(df.columns)}')
    pdf.stat_row('Memory Usage:', f'{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB')
    pdf.stat_row('Duplicate Rows:', f'{df.duplicated().sum():,}')
    total_nulls = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    pdf.stat_row('Missing Values:', f'{total_nulls:,} ({total_nulls/total_cells*100:.2f}%)')

    pdf.sub_title('2.2 Column Types')
    col_type_counts = df.dtypes.value_counts()
    for dtype, count in col_type_counts.items():
        pdf.stat_row(f'  {dtype}:', f'{count} columns')

    # ---- Column Details Table ----
    pdf.sub_title('2.3 Column Details')
    headers = ['Column', 'Type', 'Non-Null', 'Null %', 'Unique']
    data = []
    for col in df.columns:
        null_pct = round(df[col].isnull().sum() / len(df) * 100, 1)
        data.append([col, str(df[col].dtype), str(df[col].notnull().sum()), f'{null_pct}%', str(df[col].nunique())])
    col_widths = [55, 30, 30, 25, 25]
    pdf.add_table(headers, data[:30], col_widths)  # Limit to 30 columns

    # ---- Missing Values ----
    null_cols = {col: df[col].isnull().sum() for col in df.columns if df[col].isnull().sum() > 0}
    if null_cols:
        pdf.section_title('3. Missing Value Analysis')
        headers = ['Column', 'Missing Count', 'Missing %']
        data = [[col, str(count), f'{count/len(df)*100:.2f}%'] for col, count in sorted(null_cols.items(), key=lambda x: x[1], reverse=True)]
        pdf.add_table(headers, data, [80, 50, 50])
    else:
        pdf.section_title('3. Missing Value Analysis')
        pdf.body_text('No missing values detected. The dataset is 100% complete.')

    # ---- Descriptive Statistics ----
    pdf.add_page()
    pdf.section_title('4. Descriptive Statistics')

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 0:
        for col in numeric_cols[:15]:  # Limit to 15 columns
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue

            pdf.sub_title(f'4.x {col}')
            pdf.stat_row('  Count:', f'{len(col_data):,}')
            pdf.stat_row('  Mean:', f'{col_data.mean():.4f}')
            pdf.stat_row('  Median:', f'{col_data.median():.4f}')
            pdf.stat_row('  Std Dev:', f'{col_data.std():.4f}')
            pdf.stat_row('  Min:', f'{col_data.min():.4f}')
            pdf.stat_row('  Max:', f'{col_data.max():.4f}')
            q1 = col_data.quantile(0.25)
            q3 = col_data.quantile(0.75)
            pdf.stat_row('  Q1 / Q3:', f'{q1:.4f} / {q3:.4f}')
            pdf.stat_row('  IQR:', f'{(q3-q1):.4f}')
            pdf.stat_row('  Skewness:', f'{col_data.skew():.4f}')
            pdf.stat_row('  Kurtosis:', f'{col_data.kurtosis():.4f}')

            # Interpretation
            skew = col_data.skew()
            if abs(skew) > 1:
                pdf.body_text(f'  Distribution is highly {"right" if skew > 0 else "left"}-skewed.')
            elif abs(skew) > 0.5:
                pdf.body_text(f'  Distribution is moderately {"right" if skew > 0 else "left"}-skewed.')
            else:
                pdf.body_text(f'  Distribution is approximately symmetric.')

            # Check for page break
            if pdf.get_y() > 240:
                pdf.add_page()

    # ---- Categorical Summary ----
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if len(cat_cols) > 0:
        pdf.add_page()
        pdf.section_title('5. Categorical Summary')

        for col in cat_cols[:10]:  # Limit to 10 columns
            vc = df[col].value_counts().head(8)
            pdf.sub_title(f'5.x {col} ({df[col].nunique()} unique values)')
            headers = ['Value', 'Count', 'Percentage']
            data = [[str(val), str(count), f'{count/len(df)*100:.1f}%'] for val, count in vc.items()]
            pdf.add_table(headers, data, [80, 50, 50])

            if pdf.get_y() > 240:
                pdf.add_page()

    # ---- Correlation Analysis ----
    if len(numeric_cols) >= 2:
        pdf.add_page()
        pdf.section_title('6. Correlation Analysis')

        corr_matrix = df[numeric_cols].corr()

        # Top correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                val = corr_matrix.iloc[i, j]
                if abs(val) > 0.3:
                    strength = "Strong" if abs(val) > 0.7 else "Moderate" if abs(val) > 0.5 else "Weak"
                    corr_pairs.append([corr_matrix.columns[i], corr_matrix.columns[j],
                                       f'{val:.4f}', strength])

        if corr_pairs:
            corr_pairs.sort(key=lambda x: abs(float(x[2])), reverse=True)
            pdf.sub_title('6.1 Notable Correlations')
            headers = ['Variable A', 'Variable B', 'Correlation', 'Strength']
            pdf.add_table(headers, corr_pairs[:15], [50, 50, 40, 40])
        else:
            pdf.body_text('No notable correlations (|r| > 0.3) found between numeric variables.')

    # ---- Charts ----
    pdf.add_page()
    pdf.section_title('7. Key Visualizations')

    chart_files = []
    try:
        # Distribution charts for top numeric columns
        for col in numeric_cols[:6]:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

            # Histogram + KDE
            sns.histplot(col_data, kde=True, color='#2E8B57', alpha=0.6, ax=axes[0], bins=25)
            axes[0].axvline(col_data.mean(), color='red', linestyle='--', linewidth=1)
            axes[0].set_title(f'{col} — Distribution', fontsize=10, fontweight='bold')
            axes[0].tick_params(labelsize=8)

            # Box plot
            sns.boxplot(y=col_data, color='#2E8B57', ax=axes[1])
            axes[1].set_title(f'{col} — Box Plot', fontsize=10, fontweight='bold')
            axes[1].tick_params(labelsize=8)

            plt.tight_layout()
            tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            fig.savefig(tmp.name, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            chart_files.append(tmp.name)

            if pdf.get_y() > 200:
                pdf.add_page()
            pdf.image(tmp.name, x=10, w=190)
            pdf.ln(5)

        # Correlation heatmap
        if len(numeric_cols) >= 2:
            fig, ax = plt.subplots(figsize=(10, max(5, len(numeric_cols[:10])*0.6)))
            corr = df[numeric_cols[:10]].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
            sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                       mask=mask, square=True, ax=ax, linewidths=0.5, annot_kws={'size': 8})
            ax.set_title('Correlation Heatmap', fontsize=12, fontweight='bold')
            plt.tight_layout()
            tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            fig.savefig(tmp.name, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            chart_files.append(tmp.name)

            pdf.add_page()
            pdf.sub_title('7.x Correlation Heatmap')
            pdf.image(tmp.name, x=10, w=190)

        # Categorical bar charts
        if len(cat_cols) > 0:
            pdf.add_page()
            pdf.sub_title('7.x Categorical Distributions')
            for col in cat_cols[:4]:
                vc = df[col].value_counts().head(10)
                fig, ax = plt.subplots(figsize=(10, 3))
                sns.barplot(x=vc.values, y=vc.index.astype(str), palette='Set2', ax=ax)
                ax.set_title(f'{col} — Top Categories', fontsize=10, fontweight='bold')
                ax.tick_params(labelsize=8)
                plt.tight_layout()
                tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                fig.savefig(tmp.name, dpi=150, bbox_inches='tight', facecolor='white')
                plt.close()
                chart_files.append(tmp.name)

                if pdf.get_y() > 210:
                    pdf.add_page()
                pdf.image(tmp.name, x=10, w=190)
                pdf.ln(3)

    except Exception as e:
        pdf.body_text(f'Chart generation error: {str(e)}')

    # ---- Outlier Analysis ----
    pdf.add_page()
    pdf.section_title('8. Outlier Analysis')

    outlier_data = []
    for col in numeric_cols[:15]:
        col_data = df[col].dropna()
        if len(col_data) == 0:
            continue
        q1 = col_data.quantile(0.25)
        q3 = col_data.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = ((col_data < lower) | (col_data > upper)).sum()
        if outlier_count > 0:
            outlier_data.append([col, str(outlier_count), f'{outlier_count/len(col_data)*100:.1f}%',
                                f'{lower:.2f}', f'{upper:.2f}'])

    if outlier_data:
        headers = ['Column', 'Outliers', '% Outliers', 'Lower Fence', 'Upper Fence']
        pdf.add_table(headers, outlier_data, [45, 30, 30, 40, 40])
    else:
        pdf.body_text('No outliers detected using the IQR method (1.5x) across all numeric columns.')

    # ---- Recommendations ----
    pdf.add_page()
    pdf.section_title('9. Recommendations')

    recommendations = []
    # Check for nulls
    if total_nulls > 0:
        recommendations.append(f'Address {total_nulls:,} missing values — consider imputation (mean/median for numeric, mode for categorical) or removal depending on the column importance.')
    # Check for duplicates
    if df.duplicated().sum() > 0:
        recommendations.append(f'Review and remove {df.duplicated().sum():,} duplicate rows to prevent bias in analysis.')
    # Check for skewness
    for col in numeric_cols:
        if abs(df[col].dropna().skew()) > 2:
            recommendations.append(f'Column "{col}" is highly skewed (skew={df[col].dropna().skew():.2f}). Consider log or Box-Cox transformation.')
            break
    # Check for outliers
    if outlier_data:
        recommendations.append(f'{len(outlier_data)} column(s) contain outliers. Investigate whether these are data errors or genuine extreme values.')
    # Check for high cardinality
    for col in cat_cols:
        if df[col].nunique() > 50:
            recommendations.append(f'Column "{col}" has {df[col].nunique()} unique values — consider grouping rare categories.')
            break
    # General
    recommendations.append('Run statistical tests (t-test, ANOVA, chi-square) to validate observed patterns before making business decisions.')
    recommendations.append('Create predictive models using the identified correlations as features for deeper analysis.')

    for i, rec in enumerate(recommendations, 1):
        pdf.body_text(f'{i}. {rec}')

    # ---- End ----
    pdf.add_page()
    pdf.ln(60)
    pdf.set_font('Helvetica', 'B', 18)
    pdf.set_text_color(46, 139, 87)
    pdf.cell(0, 15, 'End of Report', 0, 1, 'C')
    pdf.ln(5)
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 8, 'Generated by DataInsight AI', 0, 1, 'C')
    pdf.cell(0, 8, f'Report contains analysis of {len(df):,} records across {len(df.columns)} variables', 0, 1, 'C')

    # Clean up chart temp files
    for f in chart_files:
        try:
            os.unlink(f)
        except:
            pass

    return pdf.output()

# ============================================================
# Data Loading Functions
# ============================================================

def load_data(uploaded_file) -> pd.DataFrame:
    """Load data from uploaded file. Supports CSV, JSON, Excel, Parquet."""
    file_name = uploaded_file.name.lower()

    try:
        if file_name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif file_name.endswith('.json'):
            df = pd.read_json(uploaded_file)
        elif file_name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        elif file_name.endswith('.parquet'):
            df = pd.read_parquet(uploaded_file)
        elif file_name.endswith('.tsv'):
            df = pd.read_csv(uploaded_file, sep='\t')
        else:
            st.error(f"Unsupported file format: {file_name}")
            return None

        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None

def detect_column_types(df: pd.DataFrame) -> dict:
    """Classify columns into numeric, categorical, datetime, text."""
    col_types = {
        "numeric": [],
        "categorical": [],
        "datetime": [],
        "text": [],
        "boolean": []
    }

    for col in df.columns:
        # Try datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            col_types["datetime"].append(col)
            continue

        # Try to parse as datetime
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col].dropna().head(20))
                col_types["datetime"].append(col)
                continue
            except:
                pass

        # Boolean
        if pd.api.types.is_bool_dtype(df[col]) or set(df[col].dropna().unique()).issubset({0, 1, True, False, 'True', 'False', 'Yes', 'No'}):
            col_types["boolean"].append(col)
            continue

        # Numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].nunique() <= 10 and df[col].nunique() / len(df) < 0.05:
                col_types["categorical"].append(col)
            else:
                col_types["numeric"].append(col)
            continue

        # Categorical vs Text
        if df[col].dtype == 'object':
            avg_len = df[col].dropna().astype(str).str.len().mean()
            unique_ratio = df[col].nunique() / len(df)
            if avg_len > 50 or unique_ratio > 0.8:
                col_types["text"].append(col)
            else:
                col_types["categorical"].append(col)

    return col_types

# ============================================================
# Preprocessing Functions
# ============================================================

def get_null_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Detailed null analysis per column."""
    null_counts = df.isnull().sum()
    null_pct = (df.isnull().sum() / len(df) * 100).round(2)
    non_null = df.notnull().sum()
    dtypes = df.dtypes.astype(str)

    analysis = pd.DataFrame({
        "Column": df.columns,
        "Data Type": dtypes.values,
        "Non-Null Count": non_null.values,
        "Null Count": null_counts.values,
        "Null %": null_pct.values,
        "Unique Values": [df[col].nunique() for col in df.columns],
        "Unique %": [round(df[col].nunique() / len(df) * 100, 2) for col in df.columns]
    })

    return analysis.sort_values("Null %", ascending=False).reset_index(drop=True)

def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Comprehensive summary statistics for numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        return pd.DataFrame()

    stats = []
    for col in numeric_cols:
        data = df[col].dropna()
        if len(data) == 0:
            continue

        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1

        stat = {
            "Column": col,
            "Count": int(data.count()),
            "Mean": round(data.mean(), 4),
            "Median": round(data.median(), 4),
            "Mode": round(data.mode().iloc[0], 4) if len(data.mode()) > 0 else None,
            "Std Dev": round(data.std(), 4),
            "Variance": round(data.var(), 4),
            "Min": round(data.min(), 4),
            "Max": round(data.max(), 4),
            "Range": round(data.max() - data.min(), 4),
            "Q1 (25%)": round(q1, 4),
            "Q2 (50%)": round(data.quantile(0.50), 4),
            "Q3 (75%)": round(q3, 4),
            "IQR": round(iqr, 4),
            "Skewness": round(data.skew(), 4),
            "Kurtosis": round(data.kurtosis(), 4),
            "CV (%)": round((data.std() / data.mean() * 100), 2) if data.mean() != 0 else None
        }
        stats.append(stat)

    return pd.DataFrame(stats)

def get_categorical_summary(df: pd.DataFrame) -> dict:
    """Summary for categorical columns."""
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    summaries = {}

    for col in cat_cols:
        vc = df[col].value_counts()
        summaries[col] = {
            "unique_count": df[col].nunique(),
            "top_value": vc.index[0] if len(vc) > 0 else None,
            "top_count": int(vc.iloc[0]) if len(vc) > 0 else 0,
            "top_pct": round(vc.iloc[0] / len(df) * 100, 2) if len(vc) > 0 else 0,
            "value_counts": vc.head(15).to_dict()
        }

    return summaries

# ============================================================
# Session State Initialization
# ============================================================

if "df" not in st.session_state:
    st.session_state.df = None
if "df_original" not in st.session_state:
    st.session_state.df_original = None
if "df_cleaned" not in st.session_state:
    st.session_state.df_cleaned = None
if "file_name" not in st.session_state:
    st.session_state.file_name = None
if "preprocessing_log" not in st.session_state:
    st.session_state.preprocessing_log = []

# ============================================================
# Sidebar — File Upload
# ============================================================

with st.sidebar:
    st.markdown("## 📊 DataInsight AI")
    st.markdown("---")

    st.markdown("### Upload your data")
    uploaded_file = st.file_uploader(
        "Drop your file here",
        type=["csv", "json", "xlsx", "xls", "parquet", "tsv"],
        help="Supported: CSV, JSON, Excel, Parquet, TSV"
    )

    if uploaded_file:
        if st.session_state.file_name != uploaded_file.name:
            df = load_data(uploaded_file)
            if df is not None:
                st.session_state.df = df.copy()
                st.session_state.df_original = df.copy()
                st.session_state.df_cleaned = None
                st.session_state.file_name = uploaded_file.name
                st.session_state.preprocessing_log = []
                st.success(f"Loaded: {uploaded_file.name}")

    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown("---")
        st.markdown("### Dataset Info")
        st.markdown(f"**File:** {st.session_state.file_name}")
        st.markdown(f"**Rows:** {len(df):,}")
        st.markdown(f"**Columns:** {len(df.columns)}")
        st.markdown(f"**Memory:** {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")

        null_total = df.isnull().sum().sum()
        total_cells = df.shape[0] * df.shape[1]
        completeness = ((total_cells - null_total) / total_cells * 100)
        st.markdown(f"**Completeness:** {completeness:.1f}%")

        dup_count = df.duplicated().sum()
        st.markdown(f"**Duplicates:** {dup_count:,}")

        st.markdown("---")
        st.markdown("### Column Types")
        col_types = detect_column_types(df)
        if col_types["numeric"]:
            st.markdown(f"🔢 **Numeric:** {len(col_types['numeric'])}")
        if col_types["categorical"]:
            st.markdown(f"🏷️ **Categorical:** {len(col_types['categorical'])}")
        if col_types["datetime"]:
            st.markdown(f"📅 **Datetime:** {len(col_types['datetime'])}")
        if col_types["text"]:
            st.markdown(f"📝 **Text:** {len(col_types['text'])}")
        if col_types["boolean"]:
            st.markdown(f"✅ **Boolean:** {len(col_types['boolean'])}")

        st.markdown("---")
        if st.button("🔄 Reset to Original", use_container_width=True):
            st.session_state.df = st.session_state.df_original.copy()
            st.session_state.df_cleaned = None
            st.session_state.preprocessing_log = []
            st.rerun()

# ============================================================
# Main Content
# ============================================================

if st.session_state.df is None:
    # Landing page
    st.markdown('<p class="main-header">DataInsight AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Your AI-powered Data Analyst. Upload any dataset and get a complete analysis in seconds.</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📥 Upload")
        st.markdown("CSV, JSON, Excel, Parquet — drop any file and get started instantly.")
    with col2:
        st.markdown("### 🔬 Analyze")
        st.markdown("Preprocessing, EDA, statistical tests — all automated with AI explanations.")
    with col3:
        st.markdown("### 📄 Report")
        st.markdown("Download a professional PDF report with charts, insights, and recommendations.")

    st.markdown("---")
    st.info("👈 Upload a file in the sidebar to get started")

else:
    df = st.session_state.df

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📋 Data Preview",
        "🔧 Preprocessing",
        "📊 Summary Statistics",
        "🔬 EDA",
        "📐 Statistical Tests",
        "📈 Visualizations",
        "📄 PDF Report",
        "🤖 AI Insights"
    ]) 

    # ==========================================================
    # TAB 1: Data Preview
    # ==========================================================
    with tab1:
        st.markdown("### 📋 Data Preview")

        # Quick metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Rows", f"{len(df):,}")
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            null_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)
            st.metric("Missing %", f"{null_pct:.1f}%")
        with col4:
            st.metric("Duplicates", f"{df.duplicated().sum():,}")
        with col5:
            st.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")

        st.markdown("---")

        # Data view options
        view_option = st.radio(
            "View:",
            ["First rows", "Last rows", "Random sample", "Full data"],
            horizontal=True
        )

        if view_option == "First rows":
            n = st.slider("Number of rows", 5, min(100, len(df)), 10, key="head_slider")
            st.dataframe(df.head(n), use_container_width=True)
        elif view_option == "Last rows":
            n = st.slider("Number of rows", 5, min(100, len(df)), 10, key="tail_slider")
            st.dataframe(df.tail(n), use_container_width=True)
        elif view_option == "Random sample":
            n = st.slider("Sample size", 5, min(100, len(df)), 10, key="sample_slider")
            st.dataframe(df.sample(n), use_container_width=True)
        else:
            st.dataframe(df, use_container_width=True, height=400)

        # Column info
        st.markdown("---")
        st.markdown("### Column Details")
        col_info = pd.DataFrame({
            "Column": df.columns,
            "Type": df.dtypes.astype(str).values,
            "Non-Null": df.notnull().sum().values,
            "Null": df.isnull().sum().values,
            "Null %": (df.isnull().sum() / len(df) * 100).round(2).values,
            "Unique": [df[c].nunique() for c in df.columns],
            "Sample Value": [str(df[c].dropna().iloc[0])[:50] if df[c].notnull().any() else "N/A" for c in df.columns]
        })
        st.dataframe(col_info, use_container_width=True, hide_index=True)

    # ==========================================================
    # TAB 2: Preprocessing
    # ==========================================================
    with tab2:
        st.markdown("### 🔧 Data Preprocessing")
        st.markdown("Clean and prepare your data for analysis.")

        preprocess_tabs = st.tabs([
            "🔍 Null Analysis",
            "🔄 Handle Nulls",
            "📋 Duplicates",
            "🔢 Type Casting",
            "📐 Scaling",
            "🏷️ Encoding",
            "📝 Preprocessing Log"
        ])

        # --- Null Analysis ---
        with preprocess_tabs[0]:
            st.markdown("#### Null Value Analysis")

            null_analysis = get_null_analysis(df)

            # Summary metrics
            total_nulls = df.isnull().sum().sum()
            total_cells = df.shape[0] * df.shape[1]
            cols_with_nulls = (df.isnull().sum() > 0).sum()

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total Missing", f"{total_nulls:,}")
            with c2:
                st.metric("Missing %", f"{(total_nulls/total_cells*100):.2f}%")
            with c3:
                st.metric("Columns Affected", f"{cols_with_nulls}/{len(df.columns)}")
            with c4:
                st.metric("Complete Rows", f"{df.dropna().shape[0]:,}/{len(df):,}")

            st.markdown("---")

            # Null table
            st.dataframe(null_analysis, use_container_width=True, hide_index=True)

            # Null heatmap
            if total_nulls > 0:
                st.markdown("#### Missing Value Pattern")
                null_matrix = df.isnull().astype(int)

                # Show first 100 rows for performance
                display_rows = min(100, len(df))
                fig = px.imshow(
                    null_matrix.head(display_rows).T,
                    labels=dict(x="Row Index", y="Column", color="Missing"),
                    aspect="auto",
                    color_continuous_scale=["#2E8B57", "#FF6B6B"],
                    title=f"Missing Value Heatmap (first {display_rows} rows)"
                )
                fig.update_layout(height=max(300, len(df.columns) * 25))
                st.plotly_chart(fig, use_container_width=True)

                # Bar chart of null percentages
                null_cols = null_analysis[null_analysis["Null %"] > 0].sort_values("Null %", ascending=True)
                if len(null_cols) > 0:
                    fig_bar = px.bar(
                        null_cols,
                        x="Null %",
                        y="Column",
                        orientation='h',
                        title="Missing Values by Column",
                        color="Null %",
                        color_continuous_scale=["#FFC107", "#FF6B6B"]
                    )
                    fig_bar.update_layout(height=max(300, len(null_cols) * 35))
                    st.plotly_chart(fig_bar, use_container_width=True)

        # --- Handle Nulls ---
        with preprocess_tabs[1]:
            st.markdown("#### Handle Missing Values")

            null_cols = [c for c in df.columns if df[c].isnull().sum() > 0]

            if len(null_cols) == 0:
                st.success("No missing values found! Your data is complete.")
            else:
                st.warning(f"{len(null_cols)} column(s) have missing values.")

                selected_col = st.selectbox("Select column to fix:", null_cols)
                null_count = df[selected_col].isnull().sum()
                null_pct = (null_count / len(df) * 100)

                st.markdown(f"**{selected_col}**: {null_count:,} missing values ({null_pct:.2f}%)")

                col_dtype = str(df[selected_col].dtype)
                is_numeric = pd.api.types.is_numeric_dtype(df[selected_col])

                if is_numeric:
                    strategy = st.selectbox(
                        "Fill strategy:",
                        ["Drop rows with nulls", "Fill with Mean", "Fill with Median",
                         "Fill with Mode", "Fill with Zero", "Fill with Custom Value",
                         "Forward Fill", "Backward Fill"]
                    )
                else:
                    strategy = st.selectbox(
                        "Fill strategy:",
                        ["Drop rows with nulls", "Fill with Mode",
                         "Fill with 'Unknown'", "Fill with Custom Value",
                         "Forward Fill", "Backward Fill"]
                    )

                if st.button(f"Apply to '{selected_col}'", type="primary"):
                    before_nulls = df[selected_col].isnull().sum()

                    if strategy == "Drop rows with nulls":
                        st.session_state.df = df.dropna(subset=[selected_col])
                    elif strategy == "Fill with Mean":
                        st.session_state.df[selected_col] = df[selected_col].fillna(df[selected_col].mean())
                    elif strategy == "Fill with Median":
                        st.session_state.df[selected_col] = df[selected_col].fillna(df[selected_col].median())
                    elif strategy == "Fill with Mode":
                        mode_val = df[selected_col].mode()
                        if len(mode_val) > 0:
                            st.session_state.df[selected_col] = df[selected_col].fillna(mode_val.iloc[0])
                    elif strategy == "Fill with Zero":
                        st.session_state.df[selected_col] = df[selected_col].fillna(0)
                    elif strategy == "Fill with 'Unknown'":
                        st.session_state.df[selected_col] = df[selected_col].fillna("Unknown")
                    elif strategy == "Fill with Custom Value":
                        custom_val = st.text_input("Enter custom value:")
                        if custom_val:
                            if is_numeric:
                                st.session_state.df[selected_col] = df[selected_col].fillna(float(custom_val))
                            else:
                                st.session_state.df[selected_col] = df[selected_col].fillna(custom_val)
                    elif strategy == "Forward Fill":
                        st.session_state.df[selected_col] = df[selected_col].ffill()
                    elif strategy == "Backward Fill":
                        st.session_state.df[selected_col] = df[selected_col].bfill()

                    after_nulls = st.session_state.df[selected_col].isnull().sum()
                    st.session_state.preprocessing_log.append(
                        f"Handled nulls in '{selected_col}': {strategy} ({before_nulls} → {after_nulls} nulls)"
                    )
                    st.success(f"Applied '{strategy}' to {selected_col}. Nulls: {before_nulls} → {after_nulls}")
                    st.rerun()

                # Bulk actions
                st.markdown("---")
                st.markdown("#### Bulk Actions")
                c1, c2, c3 = st.columns(3)
                with c1:
                    if st.button("Drop ALL rows with ANY null", use_container_width=True):
                        before = len(st.session_state.df)
                        st.session_state.df = st.session_state.df.dropna()
                        after = len(st.session_state.df)
                        st.session_state.preprocessing_log.append(f"Dropped all rows with nulls: {before} → {after} rows")
                        st.rerun()
                with c2:
                    if st.button("Fill ALL numeric with Median", use_container_width=True):
                        num_cols = st.session_state.df.select_dtypes(include=[np.number]).columns
                        for c in num_cols:
                            st.session_state.df[c] = st.session_state.df[c].fillna(st.session_state.df[c].median())
                        st.session_state.preprocessing_log.append(f"Filled all numeric columns with median")
                        st.rerun()
                with c3:
                    if st.button("Fill ALL categorical with Mode", use_container_width=True):
                        cat_cols = st.session_state.df.select_dtypes(include=['object']).columns
                        for c in cat_cols:
                            mode = st.session_state.df[c].mode()
                            if len(mode) > 0:
                                st.session_state.df[c] = st.session_state.df[c].fillna(mode.iloc[0])
                        st.session_state.preprocessing_log.append(f"Filled all categorical columns with mode")
                        st.rerun()

        # --- Duplicates ---
        with preprocess_tabs[2]:
            st.markdown("#### Duplicate Analysis")

            dup_count = df.duplicated().sum()
            dup_pct = (dup_count / len(df) * 100)

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Duplicate Rows", f"{dup_count:,}")
            with c2:
                st.metric("Duplicate %", f"{dup_pct:.2f}%")

            if dup_count > 0:
                st.markdown("#### Sample Duplicates")
                dup_df = df[df.duplicated(keep=False)].head(20)
                st.dataframe(dup_df, use_container_width=True)

                if st.button("Remove Duplicates", type="primary"):
                    before = len(st.session_state.df)
                    st.session_state.df = st.session_state.df.drop_duplicates()
                    after = len(st.session_state.df)
                    st.session_state.preprocessing_log.append(f"Removed duplicates: {before} → {after} rows ({before - after} removed)")
                    st.success(f"Removed {before - after} duplicate rows")
                    st.rerun()
            else:
                st.success("No duplicate rows found!")

        # --- Type Casting ---
        with preprocess_tabs[3]:
            st.markdown("#### Data Type Casting")
            st.markdown("Convert columns to the correct data type.")

            selected_col = st.selectbox("Select column:", df.columns, key="type_cast_col")
            current_type = str(df[selected_col].dtype)
            st.markdown(f"**Current type:** `{current_type}`")

            target_type = st.selectbox(
                "Convert to:",
                ["int64", "float64", "string", "category", "datetime", "bool"],
                key="target_type"
            )

            if st.button("Convert", type="primary", key="convert_btn"):
                try:
                    if target_type == "datetime":
                        st.session_state.df[selected_col] = pd.to_datetime(st.session_state.df[selected_col], errors='coerce')
                    elif target_type == "int64":
                        st.session_state.df[selected_col] = pd.to_numeric(st.session_state.df[selected_col], errors='coerce').astype('Int64')
                    elif target_type == "float64":
                        st.session_state.df[selected_col] = pd.to_numeric(st.session_state.df[selected_col], errors='coerce')
                    elif target_type == "string":
                        st.session_state.df[selected_col] = st.session_state.df[selected_col].astype(str)
                    elif target_type == "category":
                        st.session_state.df[selected_col] = st.session_state.df[selected_col].astype('category')
                    elif target_type == "bool":
                        st.session_state.df[selected_col] = st.session_state.df[selected_col].astype(bool)

                    st.session_state.preprocessing_log.append(f"Converted '{selected_col}': {current_type} → {target_type}")
                    st.success(f"Converted '{selected_col}' from {current_type} to {target_type}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Conversion failed: {str(e)}")

        # --- Scaling ---
        with preprocess_tabs[4]:
            st.markdown("#### Feature Scaling / Normalization")

            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) == 0:
                st.info("No numeric columns available for scaling.")
            else:
                selected_cols = st.multiselect("Select columns to scale:", numeric_cols, key="scale_cols")
                scale_method = st.selectbox(
                    "Scaling method:",
                    ["StandardScaler (Z-score)", "MinMaxScaler (0-1)", "RobustScaler (IQR-based)", "Log Transform"],
                    key="scale_method"
                )

                if selected_cols and st.button("Apply Scaling", type="primary", key="scale_btn"):
                    for col in selected_cols:
                        data = st.session_state.df[col].dropna()
                        if scale_method == "StandardScaler (Z-score)":
                            mean, std = data.mean(), data.std()
                            if std != 0:
                                st.session_state.df[col] = (st.session_state.df[col] - mean) / std
                        elif scale_method == "MinMaxScaler (0-1)":
                            min_val, max_val = data.min(), data.max()
                            if max_val != min_val:
                                st.session_state.df[col] = (st.session_state.df[col] - min_val) / (max_val - min_val)
                        elif scale_method == "RobustScaler (IQR-based)":
                            median = data.median()
                            q1, q3 = data.quantile(0.25), data.quantile(0.75)
                            iqr = q3 - q1
                            if iqr != 0:
                                st.session_state.df[col] = (st.session_state.df[col] - median) / iqr
                        elif scale_method == "Log Transform":
                            if (st.session_state.df[col] > 0).all():
                                st.session_state.df[col] = np.log1p(st.session_state.df[col])
                            else:
                                st.warning(f"Cannot log transform '{col}' — contains zero or negative values")
                                continue

                    st.session_state.preprocessing_log.append(f"Scaled columns {selected_cols} using {scale_method}")
                    st.success(f"Applied {scale_method} to {len(selected_cols)} column(s)")
                    st.rerun()

        # --- Encoding ---
        with preprocess_tabs[5]:
            st.markdown("#### Categorical Encoding")

            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            if len(cat_cols) == 0:
                st.info("No categorical columns available for encoding.")
            else:
                selected_col = st.selectbox("Select column:", cat_cols, key="encode_col")
                unique_count = df[selected_col].nunique()
                st.markdown(f"**Unique values:** {unique_count}")

                encode_method = st.selectbox(
                    "Encoding method:",
                    ["Label Encoding (0, 1, 2...)", "One-Hot Encoding (dummy variables)", "Frequency Encoding"],
                    key="encode_method"
                )

                # Preview
                if encode_method == "Label Encoding (0, 1, 2...)":
                    preview = {v: i for i, v in enumerate(df[selected_col].unique())}
                    st.markdown("**Preview mapping:**")
                    st.json(preview)

                if st.button("Apply Encoding", type="primary", key="encode_btn"):
                    if encode_method == "Label Encoding (0, 1, 2...)":
                        mapping = {v: i for i, v in enumerate(st.session_state.df[selected_col].unique())}
                        st.session_state.df[selected_col] = st.session_state.df[selected_col].map(mapping)
                    elif encode_method == "One-Hot Encoding (dummy variables)":
                        dummies = pd.get_dummies(st.session_state.df[selected_col], prefix=selected_col, drop_first=True)
                        st.session_state.df = pd.concat([st.session_state.df.drop(columns=[selected_col]), dummies], axis=1)
                    elif encode_method == "Frequency Encoding":
                        freq = st.session_state.df[selected_col].value_counts(normalize=True)
                        st.session_state.df[selected_col] = st.session_state.df[selected_col].map(freq)

                    st.session_state.preprocessing_log.append(f"Encoded '{selected_col}' using {encode_method}")
                    st.success(f"Applied {encode_method} to '{selected_col}'")
                    st.rerun()

        # --- Preprocessing Log ---
        with preprocess_tabs[6]:
            st.markdown("#### Preprocessing Log")

            if len(st.session_state.preprocessing_log) == 0:
                st.info("No preprocessing steps applied yet.")
            else:
                for i, step in enumerate(st.session_state.preprocessing_log, 1):
                    st.markdown(f"**Step {i}:** {step}")

                st.markdown("---")
                st.markdown(f"**Current dataset:** {len(st.session_state.df):,} rows × {len(st.session_state.df.columns)} columns")
                st.markdown(f"**Original dataset:** {len(st.session_state.df_original):,} rows × {len(st.session_state.df_original.columns)} columns")

    # ==========================================================
    # TAB 3: Summary Statistics
    # ==========================================================
    with tab3:
        st.markdown("### 📊 Summary Statistics")

        stats_tabs = st.tabs(["📈 Numeric Summary", "🏷️ Categorical Summary", "📊 Distributions"])

        with stats_tabs[0]:
            st.markdown("#### Numeric Column Statistics")

            summary_stats = get_summary_statistics(df)
            if len(summary_stats) == 0:
                st.info("No numeric columns found in the dataset.")
            else:
                st.dataframe(summary_stats, use_container_width=True, hide_index=True)

                # Quick distribution charts
                st.markdown("---")
                st.markdown("#### Quick Distribution View")

                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                selected_num_col = st.selectbox("Select column:", numeric_cols, key="dist_col")

                col1, col2 = st.columns(2)

                with col1:
                    fig_hist = px.histogram(
                        df, x=selected_num_col,
                        title=f"Distribution of {selected_num_col}",
                        nbins=30,
                        color_discrete_sequence=["#2E8B57"]
                    )
                    fig_hist.update_layout(height=350)
                    st.plotly_chart(fig_hist, use_container_width=True)

                with col2:
                    fig_box = px.box(
                        df, y=selected_num_col,
                        title=f"Boxplot of {selected_num_col}",
                        color_discrete_sequence=["#2E8B57"]
                    )
                    fig_box.update_layout(height=350)
                    st.plotly_chart(fig_box, use_container_width=True)

                # Key stats for selected column
                col_data = df[selected_num_col].dropna()
                if len(col_data) > 0:
                    skew = col_data.skew()
                    kurt = col_data.kurtosis()

                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Mean", f"{col_data.mean():.4f}")
                    with c2:
                        st.metric("Median", f"{col_data.median():.4f}")
                    with c3:
                        skew_label = "Right-skewed" if skew > 0.5 else "Left-skewed" if skew < -0.5 else "Symmetric"
                        st.metric("Skewness", f"{skew:.4f}", skew_label)
                    with c4:
                        kurt_label = "Heavy-tailed" if kurt > 1 else "Light-tailed" if kurt < -1 else "Normal-tailed"
                        st.metric("Kurtosis", f"{kurt:.4f}", kurt_label)

        with stats_tabs[1]:
            st.markdown("#### Categorical Column Statistics")

            cat_summary = get_categorical_summary(df)
            if len(cat_summary) == 0:
                st.info("No categorical columns found in the dataset.")
            else:
                for col_name, stats in cat_summary.items():
                    with st.expander(f"📊 {col_name} ({stats['unique_count']} unique values)", expanded=False):
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Unique Values", stats["unique_count"])
                        with c2:
                            st.metric("Top Value", str(stats["top_value"]))
                        with c3:
                            st.metric("Top Frequency", f"{stats['top_pct']}%")

                        # Bar chart of value counts
                        vc_data = pd.DataFrame({
                            "Value": list(stats["value_counts"].keys()),
                            "Count": list(stats["value_counts"].values())
                        })
                        fig = px.bar(
                            vc_data, x="Value", y="Count",
                            title=f"Value Counts for {col_name}",
                            color_discrete_sequence=["#2E8B57"]
                        )
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)

        with stats_tabs[2]:
            st.markdown("#### Distribution Overview (All Numeric Columns)")

            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) == 0:
                st.info("No numeric columns available.")
            else:
                # Grid of histograms
                cols_per_row = 3
                for i in range(0, len(numeric_cols), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col_name in enumerate(numeric_cols[i:i+cols_per_row]):
                        with cols[j]:
                            fig = px.histogram(
                                df, x=col_name,
                                title=col_name,
                                nbins=25,
                                color_discrete_sequence=["#2E8B57"]
                            )
                            fig.update_layout(height=250, showlegend=False)
                            st.plotly_chart(fig, use_container_width=True)
    # ==========================================================
    # TAB 4: Exploratory Data Analysis (EDA)
    # ==========================================================
    with tab4:
        st.markdown("### 🔬 Exploratory Data Analysis")

        eda_tabs = st.tabs([
            "📏 Descriptive Stats",
            "📐 Skewness & Kurtosis",
            "🎯 Outlier Detection",
            "🔗 Correlation Analysis",
            "📊 Distribution Deep Dive",
            "🔍 Bivariate Analysis"
        ])

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # --- Descriptive Statistics (Complete) ---
        with eda_tabs[0]:
            st.markdown("#### Complete Descriptive Statistics")
            st.markdown("Every key metric for each numeric column — with explanations.")

            if len(numeric_cols) == 0:
                st.info("No numeric columns available.")
            else:
                selected_col = st.selectbox("Select column for detailed analysis:", numeric_cols, key="desc_stats_col")
                col_data = df[selected_col].dropna()

                if len(col_data) == 0:
                    st.warning("No data in this column.")
                else:
                    # ---- Central Tendency ----
                    st.markdown("---")
                    st.markdown("##### Central Tendency")
                    st.markdown("*Where is the center of your data?*")

                    mean_val = col_data.mean()
                    median_val = col_data.median()
                    mode_vals = col_data.mode()
                    mode_val = mode_vals.iloc[0] if len(mode_vals) > 0 else None

                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Mean (Average)", f"{mean_val:.4f}")
                        st.caption("Sum of all values divided by count. Sensitive to outliers.")
                    with c2:
                        st.metric("Median (Middle)", f"{median_val:.4f}")
                        st.caption("The middle value when sorted. Not affected by outliers.")
                    with c3:
                        st.metric("Mode (Most Common)", f"{mode_val:.4f}" if mode_val is not None else "N/A")
                        st.caption(f"Most frequent value. {len(mode_vals)} mode(s) found.")
                    with c4:
                        # Trimmed mean (10%)
                        trimmed = scipy_stats.trim_mean(col_data, 0.1)
                        st.metric("Trimmed Mean (10%)", f"{trimmed:.4f}")
                        st.caption("Mean after removing top/bottom 10%. Robust to outliers.")

                    # Mean vs Median interpretation
                    if mean_val != 0:
                        diff_pct = abs(mean_val - median_val) / abs(mean_val) * 100
                        if diff_pct > 10:
                            st.warning(f"Mean and Median differ by {diff_pct:.1f}% — this indicates skewed data or outliers pulling the mean {'up' if mean_val > median_val else 'down'}. Use **Median** as the better measure of center.")
                        else:
                            st.success(f"Mean and Median differ by only {diff_pct:.1f}% — data is fairly symmetric. Both are reliable measures of center.")

                    # ---- Spread / Dispersion ----
                    st.markdown("---")
                    st.markdown("##### Spread / Dispersion")
                    st.markdown("*How spread out is your data?*")

                    std_val = col_data.std()
                    var_val = col_data.var()
                    range_val = col_data.max() - col_data.min()
                    cv_val = (std_val / mean_val * 100) if mean_val != 0 else None

                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Std Deviation", f"{std_val:.4f}")
                        st.caption("Average distance from the mean. Lower = more consistent.")
                    with c2:
                        st.metric("Variance", f"{var_val:.4f}")
                        st.caption("Std Dev squared. Used in statistical formulas.")
                    with c3:
                        st.metric("Range", f"{range_val:.4f}")
                        st.caption(f"Max ({col_data.max():.4f}) minus Min ({col_data.min():.4f})")
                    with c4:
                        st.metric("CV (%)", f"{cv_val:.2f}%" if cv_val else "N/A")
                        st.caption("Coefficient of Variation. >30% = high variability.")

                    # CV interpretation
                    if cv_val:
                        if cv_val > 100:
                            st.error(f"CV = {cv_val:.1f}% — Extremely high variability. Data spans a very wide range relative to its mean.")
                        elif cv_val > 30:
                            st.warning(f"CV = {cv_val:.1f}% — High variability. Consider whether outliers are causing this spread.")
                        else:
                            st.success(f"CV = {cv_val:.1f}% — Moderate to low variability. Data is fairly consistent.")

                    # ---- Quartiles & IQR ----
                    st.markdown("---")
                    st.markdown("##### Quartiles & Interquartile Range (IQR)")
                    st.markdown("*Dividing your data into 4 equal parts*")

                    q1 = col_data.quantile(0.25)
                    q2 = col_data.quantile(0.50)
                    q3 = col_data.quantile(0.75)
                    iqr = q3 - q1
                    lower_fence = q1 - 1.5 * iqr
                    upper_fence = q3 + 1.5 * iqr
                    outlier_count = ((col_data < lower_fence) | (col_data > upper_fence)).sum()

                    c1, c2, c3, c4, c5 = st.columns(5)
                    with c1:
                        st.metric("Min", f"{col_data.min():.4f}")
                        st.caption("Smallest value")
                    with c2:
                        st.metric("Q1 (25th)", f"{q1:.4f}")
                        st.caption("25% of data is below this")
                    with c3:
                        st.metric("Q2 / Median", f"{q2:.4f}")
                        st.caption("50% of data is below this")
                    with c4:
                        st.metric("Q3 (75th)", f"{q3:.4f}")
                        st.caption("75% of data is below this")
                    with c5:
                        st.metric("Max", f"{col_data.max():.4f}")
                        st.caption("Largest value")

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("IQR", f"{iqr:.4f}")
                        st.caption("Q3 - Q1. The middle 50% of data spans this range.")
                    with c2:
                        st.metric("Lower Fence", f"{lower_fence:.4f}")
                        st.caption("Q1 - 1.5×IQR. Values below are outliers.")
                    with c3:
                        st.metric("Upper Fence", f"{upper_fence:.4f}")
                        st.caption("Q3 + 1.5×IQR. Values above are outliers.")

                    if outlier_count > 0:
                        st.warning(f"**{outlier_count} outlier(s)** detected outside the fences [{lower_fence:.4f}, {upper_fence:.4f}]")
                    else:
                        st.success("No outliers detected using the IQR method.")

                    # ---- Shape: Skewness & Kurtosis ----
                    st.markdown("---")
                    st.markdown("##### Shape of Distribution")
                    st.markdown("*Is your data symmetric? Does it have heavy tails?*")

                    skew_val = col_data.skew()
                    kurt_val = col_data.kurtosis()

                    c1, c2 = st.columns(2)
                    with c1:
                        st.metric("Skewness", f"{skew_val:.4f}")
                        if skew_val > 1:
                            st.caption("Highly right-skewed: Long tail to the right. Most values cluster on the left. Mean > Median.")
                        elif skew_val > 0.5:
                            st.caption("Moderately right-skewed: Slight tail to the right. Some high values pulling the mean up.")
                        elif skew_val > -0.5:
                            st.caption("Approximately symmetric: Data is balanced around the center. Mean ≈ Median.")
                        elif skew_val > -1:
                            st.caption("Moderately left-skewed: Slight tail to the left. Some low values pulling the mean down.")
                        else:
                            st.caption("Highly left-skewed: Long tail to the left. Most values cluster on the right. Mean < Median.")

                    with c2:
                        st.metric("Kurtosis (Excess)", f"{kurt_val:.4f}")
                        if kurt_val > 3:
                            st.caption("Leptokurtic (very heavy tails): Many extreme values. Sharp peak with fat tails. Outliers are very likely.")
                        elif kurt_val > 1:
                            st.caption("Leptokurtic (heavy tails): More extreme values than a normal distribution. Outliers are probable.")
                        elif kurt_val > -1:
                            st.caption("Mesokurtic (normal tails): Similar tail weight to a normal distribution. Standard behavior.")
                        else:
                            st.caption("Platykurtic (light tails): Fewer extreme values than normal. Flatter peak, thinner tails. Outliers are rare.")

                    # ---- Z-Score Summary ----
                    st.markdown("---")
                    st.markdown("##### Z-Score Analysis")
                    st.markdown("*How many standard deviations is each value from the mean?*")

                    z_scores = (col_data - mean_val) / std_val if std_val > 0 else pd.Series(np.zeros(len(col_data)))

                    within_1sd = ((z_scores >= -1) & (z_scores <= 1)).sum()
                    within_2sd = ((z_scores >= -2) & (z_scores <= 2)).sum()
                    within_3sd = ((z_scores >= -3) & (z_scores <= 3)).sum()
                    beyond_3sd = (abs(z_scores) > 3).sum()

                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        pct_1 = within_1sd / len(col_data) * 100
                        st.metric("Within ±1 SD", f"{pct_1:.1f}%")
                        st.caption(f"Expected ~68%. Got {within_1sd}/{len(col_data)}")
                    with c2:
                        pct_2 = within_2sd / len(col_data) * 100
                        st.metric("Within ±2 SD", f"{pct_2:.1f}%")
                        st.caption(f"Expected ~95%. Got {within_2sd}/{len(col_data)}")
                    with c3:
                        pct_3 = within_3sd / len(col_data) * 100
                        st.metric("Within ±3 SD", f"{pct_3:.1f}%")
                        st.caption(f"Expected ~99.7%. Got {within_3sd}/{len(col_data)}")
                    with c4:
                        st.metric("Beyond ±3 SD (Outliers)", f"{beyond_3sd}")
                        st.caption("Values more than 3 std devs from mean — likely outliers.")

                    # Compare to empirical rule
                    if abs(pct_1 - 68) > 10 or abs(pct_2 - 95) > 5:
                        st.warning("Data does NOT follow the empirical rule (68-95-99.7%) — it is likely not normally distributed. Use median and IQR instead of mean and std dev.")
                    else:
                        st.success("Data approximately follows the empirical rule — it's close to a normal distribution.")

                    # ---- Visual Summary ----
                    st.markdown("---")
                    st.markdown("##### Visual Summary")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        fig = px.histogram(
                            df, x=selected_col, nbins=35,
                            title="Histogram",
                            color_discrete_sequence=["#2E8B57"]
                        )
                        fig.add_vline(x=mean_val, line_dash="dash", line_color="blue", annotation_text="Mean")
                        fig.add_vline(x=median_val, line_dash="dot", line_color="red", annotation_text="Median")
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        fig = px.box(
                            df, y=selected_col,
                            title="Box Plot",
                            color_discrete_sequence=["#2E8B57"],
                            points="outliers"
                        )
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, use_container_width=True)

                    with col3:
                        fig = px.violin(
                            df, y=selected_col,
                            title="Violin Plot",
                            color_discrete_sequence=["#2E8B57"],
                            box=True, points="outliers"
                        )
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, use_container_width=True)

                    # ---- AI Explain Everything ----
                    st.markdown("---")
                    if st.button("🤖 AI: Explain All Stats for This Column", key="ai_desc_stats"):
                        with st.spinner("AI analyzing..."):
                            prompt = f"""Provide a complete analysis of the column '{selected_col}' for a business audience:

CENTRAL TENDENCY:
- Mean: {mean_val:.4f}, Median: {median_val:.4f}, Mode: {mode_val}, Trimmed Mean (10%): {trimmed:.4f}
- Mean vs Median difference: {abs(mean_val - median_val):.4f}

SPREAD:
- Std Dev: {std_val:.4f}, Variance: {var_val:.4f}, Range: {range_val:.4f}, CV: {cv_val:.2f}%

QUARTILES:
- Min: {col_data.min():.4f}, Q1: {q1:.4f}, Median: {q2:.4f}, Q3: {q3:.4f}, Max: {col_data.max():.4f}
- IQR: {iqr:.4f}, Lower fence: {lower_fence:.4f}, Upper fence: {upper_fence:.4f}
- Outliers: {outlier_count}

SHAPE:
- Skewness: {skew_val:.4f}, Kurtosis: {kurt_val:.4f}

Z-SCORE:
- Within ±1 SD: {pct_1:.1f}% (expected 68%)
- Within ±2 SD: {pct_2:.1f}% (expected 95%)
- Beyond ±3 SD: {beyond_3sd} values

Explain each section in plain English:
1. What the center tells us about typical values
2. How spread out the data is and what that means
3. What the quartiles reveal about the distribution shape
4. Whether the data is normal or skewed and why it matters
5. Key business takeaways and recommendations"""
                            response = get_ai_explanation(prompt)
                            st.markdown(response)
        # --- Skewness & Kurtosis ---
        with eda_tabs[1]:
            st.markdown("#### Skewness & Kurtosis Analysis")

            if len(numeric_cols) == 0:
                st.info("No numeric columns available for analysis.")
            else:
                # Calculate skewness and kurtosis for all numeric columns
                skew_kurt_data = []
                for col in numeric_cols:
                    data = df[col].dropna()
                    if len(data) == 0:
                        continue
                    skew_val = data.skew()
                    kurt_val = data.kurtosis()

                    # Interpret skewness
                    if skew_val > 1:
                        skew_type = "Highly Right-Skewed"
                        skew_color = "#FF6B6B"
                    elif skew_val > 0.5:
                        skew_type = "Moderately Right-Skewed"
                        skew_color = "#FFA07A"
                    elif skew_val > -0.5:
                        skew_type = "Approximately Symmetric"
                        skew_color = "#2E8B57"
                    elif skew_val > -1:
                        skew_type = "Moderately Left-Skewed"
                        skew_color = "#FFA07A"
                    else:
                        skew_type = "Highly Left-Skewed"
                        skew_color = "#FF6B6B"

                    # Interpret kurtosis (excess kurtosis, where normal = 0)
                    if kurt_val > 3:
                        kurt_type = "Leptokurtic (Very Heavy Tails)"
                        kurt_meaning = "Many extreme outliers likely"
                    elif kurt_val > 1:
                        kurt_type = "Leptokurtic (Heavy Tails)"
                        kurt_meaning = "More outliers than normal"
                    elif kurt_val > -1:
                        kurt_type = "Mesokurtic (Normal Tails)"
                        kurt_meaning = "Similar to normal distribution"
                    else:
                        kurt_type = "Platykurtic (Light Tails)"
                        kurt_meaning = "Fewer outliers than normal"

                    skew_kurt_data.append({
                        "Column": col,
                        "Skewness": round(skew_val, 4),
                        "Skew Type": skew_type,
                        "Kurtosis": round(kurt_val, 4),
                        "Kurtosis Type": kurt_type,
                        "Kurtosis Meaning": kurt_meaning
                    })

                sk_df = pd.DataFrame(skew_kurt_data)
                st.dataframe(sk_df, use_container_width=True, hide_index=True)

                # Visual: Skewness bar chart
                st.markdown("---")
                st.markdown("#### Skewness Overview")

                fig_skew = go.Figure()
                colors = []
                for s in sk_df["Skewness"]:
                    if abs(s) > 1:
                        colors.append("#FF6B6B")
                    elif abs(s) > 0.5:
                        colors.append("#FFA07A")
                    else:
                        colors.append("#2E8B57")

                fig_skew.add_trace(go.Bar(
                    x=sk_df["Column"],
                    y=sk_df["Skewness"],
                    marker_color=colors,
                    text=sk_df["Skewness"].apply(lambda x: f"{x:.2f}"),
                    textposition="outside"
                ))
                fig_skew.add_hline(y=0.5, line_dash="dash", line_color="orange",
                                  annotation_text="Moderate skew threshold (+0.5)")
                fig_skew.add_hline(y=-0.5, line_dash="dash", line_color="orange",
                                  annotation_text="Moderate skew threshold (-0.5)")
                fig_skew.add_hline(y=1, line_dash="dash", line_color="red",
                                  annotation_text="High skew threshold (+1)")
                fig_skew.add_hline(y=-1, line_dash="dash", line_color="red",
                                  annotation_text="High skew threshold (-1)")
                fig_skew.update_layout(
                    title="Skewness by Column",
                    xaxis_title="Column",
                    yaxis_title="Skewness",
                    height=400
                )
                st.plotly_chart(fig_skew, use_container_width=True)

                # Visual: Kurtosis bar chart
                st.markdown("#### Kurtosis Overview")

                kurt_colors = []
                for k in sk_df["Kurtosis"]:
                    if k > 3:
                        kurt_colors.append("#FF6B6B")
                    elif k > 1:
                        kurt_colors.append("#FFA07A")
                    elif k > -1:
                        kurt_colors.append("#2E8B57")
                    else:
                        kurt_colors.append("#6495ED")

                fig_kurt = go.Figure()
                fig_kurt.add_trace(go.Bar(
                    x=sk_df["Column"],
                    y=sk_df["Kurtosis"],
                    marker_color=kurt_colors,
                    text=sk_df["Kurtosis"].apply(lambda x: f"{x:.2f}"),
                    textposition="outside"
                ))
                fig_kurt.add_hline(y=0, line_dash="dash", line_color="gray",
                                  annotation_text="Normal distribution (0)")
                fig_kurt.add_hline(y=3, line_dash="dash", line_color="red",
                                  annotation_text="Very heavy tails (3)")
                fig_kurt.update_layout(
                    title="Kurtosis by Column (Excess Kurtosis)",
                    xaxis_title="Column",
                    yaxis_title="Kurtosis",
                    height=400
                )
                st.plotly_chart(fig_kurt, use_container_width=True)

                # AI Explanation
                st.markdown("---")
                if st.button("🤖 AI: Explain Skewness & Kurtosis", key="ai_skew_kurt"):
                    with st.spinner("AI analyzing distributions..."):
                        prompt = f"""Analyze these skewness and kurtosis results for a business audience:

{sk_df.to_string()}

For each column:
1. Explain what the skewness value means in plain English (e.g., "most values are clustered on the left with a long tail to the right")
2. Explain what kurtosis means (e.g., "this column has many extreme values / outliers")
3. Recommend if any transformation is needed (log, sqrt, Box-Cox)
4. Flag any columns that need attention

Use simple analogies. Avoid jargon. Be specific with the numbers."""
                        response = get_ai_explanation(prompt)
                        st.markdown(response)

        # --- Outlier Detection ---
        with eda_tabs[2]:
            st.markdown("#### Outlier Detection")

            if len(numeric_cols) == 0:
                st.info("No numeric columns available for outlier detection.")
            else:
                selected_col = st.selectbox("Select column:", numeric_cols, key="outlier_col")
                col_data = df[selected_col].dropna()

                if len(col_data) == 0:
                    st.warning("No data in this column.")
                else:
                    method = st.radio(
                        "Detection method:",
                        ["IQR Method (1.5x)", "Z-Score Method (|z| > 3)", "Modified Z-Score (Median-based)", "All Methods"],
                        horizontal=True,
                        key="outlier_method"
                    )

                    # IQR Method
                    q1 = col_data.quantile(0.25)
                    q3 = col_data.quantile(0.75)
                    iqr = q3 - q1
                    lower_iqr = q1 - 1.5 * iqr
                    upper_iqr = q3 + 1.5 * iqr
                    iqr_outliers = col_data[(col_data < lower_iqr) | (col_data > upper_iqr)]

                    # Z-Score Method
                    z_scores = (col_data - col_data.mean()) / col_data.std()
                    z_outliers = col_data[abs(z_scores) > 3]

                    # Modified Z-Score
                    median = col_data.median()
                    mad = np.median(np.abs(col_data - median))
                    if mad == 0:
                        modified_z = pd.Series(np.zeros(len(col_data)), index=col_data.index)
                    else:
                        modified_z = 0.6745 * (col_data - median) / mad
                    mod_z_outliers = col_data[abs(modified_z) > 3.5]

                    # Display results
                    if method == "All Methods" or method == "IQR Method (1.5x)":
                        st.markdown(f"##### IQR Method")
                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("Q1", f"{q1:.4f}")
                        with c2:
                            st.metric("Q3", f"{q3:.4f}")
                        with c3:
                            st.metric("IQR", f"{iqr:.4f}")
                        with c4:
                            st.metric("Outliers Found", f"{len(iqr_outliers)}")

                        st.markdown(f"**Bounds:** [{lower_iqr:.4f}, {upper_iqr:.4f}] — anything outside is an outlier")

                        if len(iqr_outliers) > 0:
                            st.markdown(f"**Outlier values:** {sorted(iqr_outliers.values)[:20]}")

                    if method == "All Methods" or method == "Z-Score Method (|z| > 3)":
                        st.markdown(f"##### Z-Score Method")
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Mean", f"{col_data.mean():.4f}")
                        with c2:
                            st.metric("Std Dev", f"{col_data.std():.4f}")
                        with c3:
                            st.metric("Outliers Found", f"{len(z_outliers)}")

                        st.markdown("Values with |Z-score| > 3 are considered outliers (99.7% rule)")

                        if len(z_outliers) > 0:
                            st.markdown(f"**Outlier values:** {sorted(z_outliers.values)[:20]}")

                    if method == "All Methods" or method == "Modified Z-Score (Median-based)":
                        st.markdown(f"##### Modified Z-Score Method")
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Median", f"{median:.4f}")
                        with c2:
                            st.metric("MAD", f"{mad:.4f}")
                        with c3:
                            st.metric("Outliers Found", f"{len(mod_z_outliers)}")

                        st.markdown("More robust than Z-score — uses median instead of mean. Threshold: |modified Z| > 3.5")

                        if len(mod_z_outliers) > 0:
                            st.markdown(f"**Outlier values:** {sorted(mod_z_outliers.values)[:20]}")

                    # Visualizations
                    st.markdown("---")
                    st.markdown("#### Outlier Visualizations")

                    col1, col2 = st.columns(2)

                    with col1:
                        # Box plot
                        fig_box = px.box(
                            df, y=selected_col,
                            title=f"Boxplot — {selected_col}",
                            color_discrete_sequence=["#2E8B57"],
                            points="outliers"
                        )
                        fig_box.update_layout(height=400)
                        st.plotly_chart(fig_box, use_container_width=True)

                    with col2:
                        # Violin plot
                        fig_violin = px.violin(
                            df, y=selected_col,
                            title=f"Violin Plot — {selected_col}",
                            color_discrete_sequence=["#2E8B57"],
                            box=True, points="outliers"
                        )
                        fig_violin.update_layout(height=400)
                        st.plotly_chart(fig_violin, use_container_width=True)

                    # Histogram with outlier bounds
                    fig_hist = px.histogram(
                        df, x=selected_col,
                        title=f"Distribution with IQR Outlier Bounds — {selected_col}",
                        nbins=40,
                        color_discrete_sequence=["#2E8B57"]
                    )
                    fig_hist.add_vline(x=lower_iqr, line_dash="dash", line_color="red",
                                      annotation_text=f"Lower: {lower_iqr:.2f}")
                    fig_hist.add_vline(x=upper_iqr, line_dash="dash", line_color="red",
                                      annotation_text=f"Upper: {upper_iqr:.2f}")
                    fig_hist.update_layout(height=400)
                    st.plotly_chart(fig_hist, use_container_width=True)

                    # Handle outliers
                    st.markdown("---")
                    st.markdown("#### Handle Outliers")

                    handle_method = st.selectbox(
                        "How to handle outliers?",
                        ["Don't handle (keep as is)", "Remove outliers (IQR)", "Cap/Floor (Winsorize)",
                         "Log Transform", "Square Root Transform"],
                        key="handle_outlier"
                    )

                    if handle_method != "Don't handle (keep as is)":
                        if st.button("Apply Outlier Treatment", type="primary", key="apply_outlier"):
                            before_count = len(st.session_state.df)

                            if handle_method == "Remove outliers (IQR)":
                                mask = (st.session_state.df[selected_col] >= lower_iqr) & (st.session_state.df[selected_col] <= upper_iqr)
                                st.session_state.df = st.session_state.df[mask | st.session_state.df[selected_col].isnull()]
                                removed = before_count - len(st.session_state.df)
                                st.session_state.preprocessing_log.append(f"Removed {removed} outliers from '{selected_col}' using IQR method")

                            elif handle_method == "Cap/Floor (Winsorize)":
                                st.session_state.df[selected_col] = st.session_state.df[selected_col].clip(lower=lower_iqr, upper=upper_iqr)
                                st.session_state.preprocessing_log.append(f"Winsorized '{selected_col}' to [{lower_iqr:.4f}, {upper_iqr:.4f}]")

                            elif handle_method == "Log Transform":
                                if (st.session_state.df[selected_col].dropna() > 0).all():
                                    st.session_state.df[selected_col] = np.log1p(st.session_state.df[selected_col])
                                    st.session_state.preprocessing_log.append(f"Applied log transform to '{selected_col}'")
                                else:
                                    st.error("Cannot log transform — column contains zero or negative values")
                                    st.stop()

                            elif handle_method == "Square Root Transform":
                                if (st.session_state.df[selected_col].dropna() >= 0).all():
                                    st.session_state.df[selected_col] = np.sqrt(st.session_state.df[selected_col])
                                    st.session_state.preprocessing_log.append(f"Applied sqrt transform to '{selected_col}'")
                                else:
                                    st.error("Cannot sqrt transform — column contains negative values")
                                    st.stop()

                            st.success(f"Applied: {handle_method}")
                            st.rerun()

                    # AI Explanation
                    st.markdown("---")
                    if st.button("🤖 AI: Explain Outliers", key="ai_outliers"):
                        with st.spinner("AI analyzing outliers..."):
                            prompt = f"""Analyze outliers in the column '{selected_col}':

- Total values: {len(col_data)}
- IQR method found {len(iqr_outliers)} outliers (bounds: [{lower_iqr:.4f}, {upper_iqr:.4f}])
- Z-Score method found {len(z_outliers)} outliers
- Modified Z-Score found {len(mod_z_outliers)} outliers
- Mean: {col_data.mean():.4f}, Median: {col_data.median():.4f}
- Min: {col_data.min():.4f}, Max: {col_data.max():.4f}
- Skewness: {col_data.skew():.4f}

Explain:
1. Are these outliers concerning? Why or why not?
2. Which method is most appropriate for this data and why?
3. Should we remove, cap, or transform them?
4. What's the business impact of keeping vs removing outliers?
Use plain English with specific numbers."""
                            response = get_ai_explanation(prompt)
                            st.markdown(response)

        # --- Correlation Analysis ---
        with eda_tabs[3]:
            st.markdown("#### Correlation Analysis")

            if len(numeric_cols) < 2:
                st.info("Need at least 2 numeric columns for correlation analysis.")
            else:
                corr_method = st.radio(
                    "Correlation method:",
                    ["Pearson (linear)", "Spearman (monotonic)", "Kendall (ordinal)"],
                    horizontal=True,
                    key="corr_method"
                )

                method_map = {
                    "Pearson (linear)": "pearson",
                    "Spearman (monotonic)": "spearman",
                    "Kendall (ordinal)": "kendall"
                }

                corr_matrix = df[numeric_cols].corr(method=method_map[corr_method])

                # Heatmap
                fig_corr = px.imshow(
                    corr_matrix,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    color_continuous_midpoint=0,
                    title=f"{corr_method} Correlation Matrix",
                    aspect="auto"
                )
                fig_corr.update_layout(height=max(400, len(numeric_cols) * 40))
                st.plotly_chart(fig_corr, use_container_width=True)

                # Top correlations
                st.markdown("---")
                st.markdown("#### Strongest Correlations")

                corr_pairs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        col_a = corr_matrix.columns[i]
                        col_b = corr_matrix.columns[j]
                        corr_val = corr_matrix.iloc[i, j]
                        if abs(corr_val) > 0.3:
                            if abs(corr_val) > 0.7:
                                strength = "Strong"
                            elif abs(corr_val) > 0.5:
                                strength = "Moderate"
                            else:
                                strength = "Weak"
                            direction = "Positive" if corr_val > 0 else "Negative"
                            corr_pairs.append({
                                "Column A": col_a,
                                "Column B": col_b,
                                "Correlation": round(corr_val, 4),
                                "Strength": strength,
                                "Direction": direction
                            })

                if len(corr_pairs) > 0:
                    corr_pairs_df = pd.DataFrame(corr_pairs).sort_values("Correlation", key=abs, ascending=False)
                    st.dataframe(corr_pairs_df, use_container_width=True, hide_index=True)

                    # Scatter plot for top correlation
                    st.markdown("---")
                    st.markdown("#### Scatter Plot Explorer")

                    top_pair = corr_pairs_df.iloc[0]
                    col_a_default = top_pair["Column A"]
                    col_b_default = top_pair["Column B"]

                    c1, c2 = st.columns(2)
                    with c1:
                        scatter_x = st.selectbox("X axis:", numeric_cols,
                                                 index=numeric_cols.index(col_a_default) if col_a_default in numeric_cols else 0,
                                                 key="scatter_x")
                    with c2:
                        scatter_y = st.selectbox("Y axis:", numeric_cols,
                                                 index=numeric_cols.index(col_b_default) if col_b_default in numeric_cols else min(1, len(numeric_cols)-1),
                                                 key="scatter_y")

                    fig_scatter = px.scatter(
                        df, x=scatter_x, y=scatter_y,
                        title=f"{scatter_x} vs {scatter_y} (r = {corr_matrix.loc[scatter_x, scatter_y]:.4f})",
                        trendline="ols",
                        color_discrete_sequence=["#2E8B57"],
                        opacity=0.6
                    )
                    fig_scatter.update_layout(height=450)
                    st.plotly_chart(fig_scatter, use_container_width=True)
                else:
                    st.info("No correlations stronger than 0.3 found between columns.")

                # Multicollinearity (VIF)
                st.markdown("---")
                st.markdown("#### Multicollinearity Check (VIF)")
                st.markdown("VIF > 5 suggests multicollinearity. VIF > 10 is severe.")

                if len(numeric_cols) >= 2:
                    from numpy.linalg import LinAlgError
                    try:
                        numeric_df = df[numeric_cols].dropna()
                        if len(numeric_df) > 0:
                            # Simple VIF calculation
                            corr_mat = numeric_df.corr().values
                            try:
                                inv_corr = np.linalg.inv(corr_mat)
                                vif_values = np.diag(inv_corr)
                                vif_df = pd.DataFrame({
                                    "Column": numeric_cols,
                                    "VIF": [round(v, 4) for v in vif_values],
                                    "Status": ["Severe Multicollinearity" if v > 10 else "Moderate" if v > 5 else "OK" for v in vif_values]
                                }).sort_values("VIF", ascending=False)
                                st.dataframe(vif_df, use_container_width=True, hide_index=True)
                            except LinAlgError:
                                st.warning("Cannot compute VIF — correlation matrix is singular. This often means some columns are perfectly correlated or constant.")
                    except Exception as e:
                        st.warning(f"VIF calculation failed: {str(e)}")

                # AI Explanation
                st.markdown("---")
                if st.button("🤖 AI: Explain Correlations", key="ai_corr"):
                    with st.spinner("AI analyzing correlations..."):
                        prompt = f"""Analyze these correlation findings:

Method: {corr_method}
Top correlations:
{pd.DataFrame(corr_pairs).to_string() if len(corr_pairs) > 0 else 'No strong correlations found'}

Explain:
1. Which correlations are most important and why?
2. Do any correlations suggest a causal relationship?
3. Are there any surprising or unexpected correlations?
4. Which pairs should we investigate further?
5. Any multicollinearity concerns for modeling?
Use plain English with business context."""
                        response = get_ai_explanation(prompt)
                        st.markdown(response)

        # --- Distribution Deep Dive ---
        with eda_tabs[4]:
            st.markdown("#### Distribution Deep Dive")

            if len(numeric_cols) == 0:
                st.info("No numeric columns available.")
            else:
                selected_col = st.selectbox("Select column:", numeric_cols, key="dist_deep_col")
                col_data = df[selected_col].dropna()

                if len(col_data) > 0:
                    # Distribution metrics
                    c1, c2, c3, c4, c5 = st.columns(5)
                    with c1:
                        st.metric("Mean", f"{col_data.mean():.4f}")
                    with c2:
                        st.metric("Median", f"{col_data.median():.4f}")
                    with c3:
                        st.metric("Std Dev", f"{col_data.std():.4f}")
                    with c4:
                        st.metric("Skewness", f"{col_data.skew():.4f}")
                    with c5:
                        st.metric("Kurtosis", f"{col_data.kurtosis():.4f}")

                    # Mean vs Median comparison
                    mean_median_diff = abs(col_data.mean() - col_data.median())
                    if mean_median_diff / col_data.std() > 0.2 if col_data.std() > 0 else False:
                        st.warning(f"Mean ({col_data.mean():.4f}) and Median ({col_data.median():.4f}) differ significantly — this suggests skewness or outliers pulling the mean.")
                    else:
                        st.success(f"Mean ({col_data.mean():.4f}) and Median ({col_data.median():.4f}) are close — distribution is relatively symmetric.")

                    st.markdown("---")

                    # Plots
                    col1, col2 = st.columns(2)

                    with col1:
                        # Histogram + KDE
                        fig_hist = go.Figure()
                        fig_hist.add_trace(go.Histogram(
                            x=col_data, nbinsx=40,
                            name="Histogram",
                            marker_color="#2E8B57",
                            opacity=0.7,
                            histnorm="probability density"
                        ))
                        # Add KDE curve
                        from scipy import stats as scipy_stats
                        kde_x = np.linspace(col_data.min(), col_data.max(), 200)
                        try:
                            kde = scipy_stats.gaussian_kde(col_data)
                            fig_hist.add_trace(go.Scatter(
                                x=kde_x, y=kde(kde_x),
                                mode='lines', name='KDE',
                                line=dict(color='#FF6B6B', width=2)
                            ))
                        except:
                            pass
                        fig_hist.add_vline(x=col_data.mean(), line_dash="dash", line_color="blue",
                                          annotation_text="Mean")
                        fig_hist.add_vline(x=col_data.median(), line_dash="dot", line_color="orange",
                                          annotation_text="Median")
                        fig_hist.update_layout(title=f"Distribution of {selected_col}", height=400)
                        st.plotly_chart(fig_hist, use_container_width=True)

                    with col2:
                        # QQ Plot
                        try:
                            sorted_data = np.sort(col_data)
                            n = len(sorted_data)
                            theoretical_quantiles = scipy_stats.norm.ppf(np.arange(1, n+1) / (n+1))

                            fig_qq = go.Figure()
                            fig_qq.add_trace(go.Scatter(
                                x=theoretical_quantiles, y=sorted_data,
                                mode='markers', name='Data',
                                marker=dict(color='#2E8B57', size=4, opacity=0.5)
                            ))
                            # Add reference line
                            min_val = min(theoretical_quantiles.min(), sorted_data.min())
                            max_val = max(theoretical_quantiles.max(), sorted_data.max())
                            slope = col_data.std()
                            intercept = col_data.mean()
                            ref_x = np.array([theoretical_quantiles.min(), theoretical_quantiles.max()])
                            ref_y = intercept + slope * ref_x
                            fig_qq.add_trace(go.Scatter(
                                x=ref_x, y=ref_y,
                                mode='lines', name='Normal Reference',
                                line=dict(color='red', dash='dash')
                            ))
                            fig_qq.update_layout(
                                title=f"QQ Plot — {selected_col}",
                                xaxis_title="Theoretical Quantiles",
                                yaxis_title="Sample Quantiles",
                                height=400
                            )
                            st.plotly_chart(fig_qq, use_container_width=True)
                        except Exception as e:
                            st.warning(f"QQ plot failed: {str(e)}")

                    # Percentile breakdown
                    st.markdown("---")
                    st.markdown("#### Percentile Breakdown")

                    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
                    perc_values = [round(col_data.quantile(p/100), 4) for p in percentiles]
                    perc_df = pd.DataFrame({
                        "Percentile": [f"{p}th" for p in percentiles],
                        "Value": perc_values
                    })
                    st.dataframe(perc_df.T, use_container_width=True)

                    # Normality test
                    st.markdown("---")
                    st.markdown("#### Normality Test")

                    try:
                        sample = col_data.sample(min(5000, len(col_data)), random_state=42)
                        if len(sample) >= 8:
                            shapiro_stat, shapiro_p = scipy_stats.shapiro(sample)
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.metric("Shapiro-Wilk Statistic", f"{shapiro_stat:.6f}")
                            with c2:
                                st.metric("P-value", f"{shapiro_p:.6f}")
                            with c3:
                                if shapiro_p > 0.05:
                                    st.metric("Result", "Normal", "Cannot reject normality (p > 0.05)")
                                else:
                                    st.metric("Result", "Not Normal", "Data is NOT normally distributed (p < 0.05)")
                    except Exception as e:
                        st.warning(f"Normality test failed: {str(e)}")

        # --- Bivariate Analysis ---
        with eda_tabs[5]:
            st.markdown("#### Bivariate Analysis")
            st.markdown("Explore relationships between two variables.")

            if len(df.columns) < 2:
                st.info("Need at least 2 columns for bivariate analysis.")
            else:
                c1, c2 = st.columns(2)
                with c1:
                    col_x = st.selectbox("X variable:", df.columns, key="biv_x")
                with c2:
                    remaining_cols = [c for c in df.columns if c != col_x]
                    col_y = st.selectbox("Y variable:", remaining_cols, key="biv_y")

                x_is_numeric = pd.api.types.is_numeric_dtype(df[col_x])
                y_is_numeric = pd.api.types.is_numeric_dtype(df[col_y])

                # Numeric vs Numeric
                if x_is_numeric and y_is_numeric:
                    st.markdown(f"**Analysis type:** Numeric vs Numeric")

                    col1, col2 = st.columns(2)
                    with col1:
                        fig = px.scatter(
                            df, x=col_x, y=col_y,
                            trendline="ols",
                            title=f"Scatter: {col_x} vs {col_y}",
                            color_discrete_sequence=["#2E8B57"],
                            opacity=0.5
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        fig = px.density_heatmap(
                            df, x=col_x, y=col_y,
                            title=f"Density: {col_x} vs {col_y}",
                            color_continuous_scale="Greens"
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)

                    # Correlation
                    corr = df[[col_x, col_y]].corr().iloc[0, 1]
                    st.metric(f"Pearson Correlation", f"{corr:.4f}",
                              "Strong" if abs(corr) > 0.7 else "Moderate" if abs(corr) > 0.4 else "Weak")

                # Categorical vs Numeric
                elif (not x_is_numeric and y_is_numeric) or (x_is_numeric and not y_is_numeric):
                    cat_col = col_x if not x_is_numeric else col_y
                    num_col = col_y if not x_is_numeric else col_x

                    st.markdown(f"**Analysis type:** Categorical vs Numeric")

                    if df[cat_col].nunique() <= 20:
                        col1, col2 = st.columns(2)
                        with col1:
                            fig = px.box(
                                df, x=cat_col, y=num_col,
                                title=f"Box Plot: {num_col} by {cat_col}",
                                color=cat_col
                            )
                            fig.update_layout(height=400, showlegend=False)
                            st.plotly_chart(fig, use_container_width=True)

                        with col2:
                            fig = px.violin(
                                df, x=cat_col, y=num_col,
                                title=f"Violin: {num_col} by {cat_col}",
                                color=cat_col, box=True
                            )
                            fig.update_layout(height=400, showlegend=False)
                            st.plotly_chart(fig, use_container_width=True)

                        # Group stats
                        group_stats = df.groupby(cat_col)[num_col].agg(['count', 'mean', 'median', 'std', 'min', 'max']).round(4)
                        group_stats.columns = ['Count', 'Mean', 'Median', 'Std Dev', 'Min', 'Max']
                        st.markdown("#### Group Statistics")
                        st.dataframe(group_stats, use_container_width=True)
                    else:
                        st.warning(f"Too many unique values in '{cat_col}' ({df[cat_col].nunique()}). Select a column with fewer categories.")

                # Categorical vs Categorical
                else:
                    st.markdown(f"**Analysis type:** Categorical vs Categorical")

                    if df[col_x].nunique() <= 15 and df[col_y].nunique() <= 15:
                        # Cross tabulation
                        cross_tab = pd.crosstab(df[col_x], df[col_y])
                        st.markdown("#### Cross Tabulation")
                        st.dataframe(cross_tab, use_container_width=True)

                        # Stacked bar
                        fig = px.histogram(
                            df, x=col_x, color=col_y,
                            title=f"Stacked Bar: {col_x} by {col_y}",
                            barmode="group"
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)

                        # Chi-square test
                        try:
                            chi2, p_val, dof, expected = scipy_stats.chi2_contingency(cross_tab)
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.metric("Chi-Square", f"{chi2:.4f}")
                            with c2:
                                st.metric("P-value", f"{p_val:.6f}")
                            with c3:
                                if p_val < 0.05:
                                    st.metric("Result", "Significant", "Variables ARE related (p < 0.05)")
                                else:
                                    st.metric("Result", "Not Significant", "Variables are NOT related (p > 0.05)")
                        except Exception as e:
                            st.warning(f"Chi-square test failed: {str(e)}")
                    else:
                        st.warning("Too many unique values for cross-tabulation. Select columns with fewer categories.")

# ==========================================================
    # TAB 5: Statistical Testing & Hypothesis
    # ==========================================================
    with tab5:
        st.markdown("### 📐 Statistical Testing & Hypothesis")
        st.markdown("Run statistical tests on your data. The AI auto-selects the right test and explains results.")

        stat_tabs = st.tabs([
            "🧪 Normality Tests",
            "📊 T-Tests",
            "📈 ANOVA",
            "🔢 Chi-Square",
            "📉 Non-Parametric Tests",
            "📏 Regression Analysis",
            "🎯 Confidence Intervals",
            "⚡ Auto-Test (AI Picks)"
        ])

        numeric_cols_stat = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols_stat = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # --- Normality Tests ---
        with stat_tabs[0]:
            st.markdown("#### Normality Tests")
            st.markdown("Check if your data follows a normal (bell curve) distribution. Many statistical tests assume normality.")

            if len(numeric_cols_stat) == 0:
                st.info("No numeric columns available.")
            else:
                selected_col = st.selectbox("Select column:", numeric_cols_stat, key="norm_test_col")
                col_data = df[selected_col].dropna()

                if len(col_data) < 8:
                    st.warning("Need at least 8 data points for normality testing.")
                else:
                    sample_data = col_data.sample(min(5000, len(col_data)), random_state=42)

                    st.markdown("---")

                    # Shapiro-Wilk
                    st.markdown("##### 1. Shapiro-Wilk Test")
                    st.markdown("*Best for small to medium datasets (n < 5000). Most powerful normality test.*")
                    try:
                        sw_stat, sw_p = scipy_stats.shapiro(sample_data)
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Test Statistic (W)", f"{sw_stat:.6f}")
                        with c2:
                            st.metric("P-value", f"{sw_p:.6f}")
                        with c3:
                            if sw_p > 0.05:
                                st.metric("Conclusion", "Normal ✅")
                            else:
                                st.metric("Conclusion", "NOT Normal ❌")

                        if sw_p > 0.05:
                            st.success(f"p = {sw_p:.6f} > 0.05 → Cannot reject normality. Data is consistent with a normal distribution. You can use parametric tests (t-test, ANOVA).")
                        else:
                            st.error(f"p = {sw_p:.6f} < 0.05 → Data is NOT normally distributed. Consider using non-parametric tests (Mann-Whitney, Kruskal-Wallis) or transforming the data.")
                    except Exception as e:
                        st.warning(f"Shapiro-Wilk failed: {str(e)}")

                    st.markdown("---")

                    # D'Agostino-Pearson
                    st.markdown("##### 2. D'Agostino-Pearson Test")
                    st.markdown("*Tests both skewness and kurtosis. Good for larger datasets (n > 20).*")
                    try:
                        if len(sample_data) >= 20:
                            dag_stat, dag_p = scipy_stats.normaltest(sample_data)
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.metric("Test Statistic (K²)", f"{dag_stat:.6f}")
                            with c2:
                                st.metric("P-value", f"{dag_p:.6f}")
                            with c3:
                                if dag_p > 0.05:
                                    st.metric("Conclusion", "Normal ✅")
                                else:
                                    st.metric("Conclusion", "NOT Normal ❌")

                            if dag_p > 0.05:
                                st.success(f"p = {dag_p:.6f} > 0.05 → Data passes the D'Agostino-Pearson normality test.")
                            else:
                                st.error(f"p = {dag_p:.6f} < 0.05 → Data fails the D'Agostino-Pearson test. Skewness or kurtosis deviates from normal.")
                        else:
                            st.info("Need at least 20 data points for D'Agostino-Pearson test.")
                    except Exception as e:
                        st.warning(f"D'Agostino-Pearson failed: {str(e)}")

                    st.markdown("---")

                    # Anderson-Darling
                    st.markdown("##### 3. Anderson-Darling Test")
                    st.markdown("*More sensitive to tails than Shapiro-Wilk. Tests at multiple significance levels.*")
                    try:
                        ad_result = scipy_stats.anderson(sample_data, dist='norm')
                        st.metric("Test Statistic (A²)", f"{ad_result.statistic:.6f}")

                        ad_data = []
                        for i, (cv, sl) in enumerate(zip(ad_result.critical_values, ad_result.significance_level)):
                            passed = ad_result.statistic < cv
                            ad_data.append({
                                "Significance Level": f"{sl}%",
                                "Critical Value": round(cv, 6),
                                "Test Statistic": round(ad_result.statistic, 6),
                                "Result": "Normal ✅" if passed else "NOT Normal ❌"
                            })

                        st.dataframe(pd.DataFrame(ad_data), use_container_width=True, hide_index=True)
                    except Exception as e:
                        st.warning(f"Anderson-Darling failed: {str(e)}")

                    # Kolmogorov-Smirnov
                    st.markdown("---")
                    st.markdown("##### 4. Kolmogorov-Smirnov Test")
                    st.markdown("*Compares your data to a theoretical normal distribution.*")
                    try:
                        ks_stat, ks_p = scipy_stats.kstest(sample_data, 'norm',
                                                           args=(sample_data.mean(), sample_data.std()))
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Test Statistic (D)", f"{ks_stat:.6f}")
                        with c2:
                            st.metric("P-value", f"{ks_p:.6f}")
                        with c3:
                            if ks_p > 0.05:
                                st.metric("Conclusion", "Normal ✅")
                            else:
                                st.metric("Conclusion", "NOT Normal ❌")
                    except Exception as e:
                        st.warning(f"KS test failed: {str(e)}")

                    # Summary
                    st.markdown("---")
                    st.markdown("##### Summary & Recommendation")
                    tests_passed = sum([
                        sw_p > 0.05 if 'sw_p' in dir() else False,
                        dag_p > 0.05 if 'dag_p' in dir() else False,
                        ks_p > 0.05 if 'ks_p' in dir() else False
                    ])
                    total_tests = 3

                    if tests_passed >= 2:
                        st.success(f"**{tests_passed}/{total_tests} tests passed** — Data appears normally distributed. Safe to use parametric tests (t-test, ANOVA, Pearson correlation).")
                    elif tests_passed == 1:
                        st.warning(f"**{tests_passed}/{total_tests} tests passed** — Mixed results. Consider using non-parametric alternatives or transforming the data.")
                    else:
                        st.error(f"**{tests_passed}/{total_tests} tests passed** — Data is NOT normally distributed. Use non-parametric tests (Mann-Whitney, Kruskal-Wallis, Spearman).")

                    # AI Explanation
                    if st.button("🤖 AI: Explain Normality Results", key="ai_normality"):
                        with st.spinner("AI analyzing..."):
                            prompt = f"""Explain these normality test results for '{selected_col}' to a business audience:

- Shapiro-Wilk: W={sw_stat:.6f}, p={sw_p:.6f}
- Skewness: {col_data.skew():.4f}, Kurtosis: {col_data.kurtosis():.4f}
- Sample size: {len(sample_data)}
- Tests passed: {tests_passed}/3

Explain:
1. What normality means in simple terms
2. Why it matters for analysis
3. What these specific results mean
4. What tests/methods to use based on these results
5. Any recommended transformations"""
                            response = get_ai_explanation(prompt)
                            st.markdown(response)

        # --- T-Tests ---
        with stat_tabs[1]:
            st.markdown("#### T-Tests")
            st.markdown("Compare means between groups to determine if differences are statistically significant.")

            if len(numeric_cols_stat) == 0:
                st.info("No numeric columns available.")
            else:
                ttest_type = st.radio(
                    "Type of T-Test:",
                    ["One-Sample T-Test", "Two-Sample T-Test (Independent)", "Paired T-Test"],
                    horizontal=True,
                    key="ttest_type"
                )

                if ttest_type == "One-Sample T-Test":
                    st.markdown("*Tests if the mean of a column differs from a specific value.*")
                    selected_col = st.selectbox("Select column:", numeric_cols_stat, key="ttest1_col")
                    test_value = st.number_input("Test against value (H₀: μ =):", value=0.0, key="ttest1_val")

                    if st.button("Run One-Sample T-Test", type="primary", key="run_ttest1"):
                        col_data = df[selected_col].dropna()
                        t_stat, p_val = scipy_stats.ttest_1samp(col_data, test_value)

                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("Sample Mean", f"{col_data.mean():.4f}")
                        with c2:
                            st.metric("T-Statistic", f"{t_stat:.4f}")
                        with c3:
                            st.metric("P-value", f"{p_val:.6f}")
                        with c4:
                            st.metric("Result", "Significant ✅" if p_val < 0.05 else "Not Significant ❌")

                        # Effect size (Cohen's d)
                        cohens_d = (col_data.mean() - test_value) / col_data.std()
                        effect_label = "Large" if abs(cohens_d) > 0.8 else "Medium" if abs(cohens_d) > 0.5 else "Small"
                        st.metric("Cohen's d (Effect Size)", f"{cohens_d:.4f}", effect_label)

                        st.markdown("---")
                        if p_val < 0.05:
                            st.success(f"**Conclusion:** The mean of '{selected_col}' ({col_data.mean():.4f}) is significantly different from {test_value} (p = {p_val:.6f}). Effect size is {effect_label.lower()} (d = {cohens_d:.4f}).")
                        else:
                            st.info(f"**Conclusion:** No significant difference between the mean of '{selected_col}' ({col_data.mean():.4f}) and {test_value} (p = {p_val:.6f}). We cannot reject the null hypothesis.")

                elif ttest_type == "Two-Sample T-Test (Independent)":
                    st.markdown("*Tests if the means of two groups are different.*")

                    num_col = st.selectbox("Numeric column (values):", numeric_cols_stat, key="ttest2_num")
                    group_options = cat_cols_stat + [c for c in numeric_cols_stat if df[c].nunique() <= 5]
                    if len(group_options) == 0:
                        st.warning("No categorical or low-cardinality columns available for grouping.")
                    else:
                        group_col = st.selectbox("Group column (2 categories):", group_options, key="ttest2_grp")

                        groups = df[group_col].dropna().unique()[:10]
                        if len(groups) >= 2:
                            c1, c2 = st.columns(2)
                            with c1:
                                group_a = st.selectbox("Group A:", groups, key="ttest2_ga")
                            with c2:
                                remaining = [g for g in groups if g != group_a]
                                group_b = st.selectbox("Group B:", remaining, key="ttest2_gb")

                            equal_var = st.checkbox("Assume equal variances (uncheck for Welch's t-test)", value=False, key="ttest2_eq")

                            if st.button("Run Two-Sample T-Test", type="primary", key="run_ttest2"):
                                data_a = df[df[group_col] == group_a][num_col].dropna()
                                data_b = df[df[group_col] == group_b][num_col].dropna()

                                t_stat, p_val = scipy_stats.ttest_ind(data_a, data_b, equal_var=equal_var)

                                # Levene's test for equal variances
                                lev_stat, lev_p = scipy_stats.levene(data_a, data_b)

                                c1, c2, c3, c4 = st.columns(4)
                                with c1:
                                    st.metric(f"Mean ({group_a})", f"{data_a.mean():.4f}")
                                with c2:
                                    st.metric(f"Mean ({group_b})", f"{data_b.mean():.4f}")
                                with c3:
                                    st.metric("T-Statistic", f"{t_stat:.4f}")
                                with c4:
                                    st.metric("P-value", f"{p_val:.6f}")

                                # Effect size
                                pooled_std = np.sqrt(((len(data_a)-1)*data_a.std()**2 + (len(data_b)-1)*data_b.std()**2) / (len(data_a)+len(data_b)-2))
                                cohens_d = (data_a.mean() - data_b.mean()) / pooled_std if pooled_std > 0 else 0
                                effect_label = "Large" if abs(cohens_d) > 0.8 else "Medium" if abs(cohens_d) > 0.5 else "Small"

                                c1, c2, c3 = st.columns(3)
                                with c1:
                                    st.metric("Cohen's d", f"{cohens_d:.4f}", effect_label)
                                with c2:
                                    st.metric("Levene's Test (p)", f"{lev_p:.6f}")
                                with c3:
                                    st.metric("Equal Variances?", "Yes ✅" if lev_p > 0.05 else "No ❌")

                                if lev_p < 0.05 and equal_var:
                                    st.warning("Levene's test suggests unequal variances. Consider unchecking 'Assume equal variances' for Welch's t-test.")

                                st.markdown("---")
                                mean_diff = data_a.mean() - data_b.mean()
                                if p_val < 0.05:
                                    st.success(f"**Conclusion:** Significant difference found. '{group_a}' (mean={data_a.mean():.4f}) vs '{group_b}' (mean={data_b.mean():.4f}). Difference = {mean_diff:.4f}, p = {p_val:.6f}, effect size = {effect_label.lower()}.")
                                else:
                                    st.info(f"**Conclusion:** No significant difference between '{group_a}' and '{group_b}' (p = {p_val:.6f}).")

                                # Visualization
                                fig = go.Figure()
                                fig.add_trace(go.Box(y=data_a, name=str(group_a), marker_color="#2E8B57"))
                                fig.add_trace(go.Box(y=data_b, name=str(group_b), marker_color="#FF6B6B"))
                                fig.update_layout(title=f"{num_col} by {group_col}", height=400)
                                st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning(f"'{group_col}' needs at least 2 unique values for comparison.")

                elif ttest_type == "Paired T-Test":
                    st.markdown("*Tests if the mean difference between paired observations is zero (e.g., before vs after).*")
                    c1, c2 = st.columns(2)
                    with c1:
                        col_before = st.selectbox("Before / Column 1:", numeric_cols_stat, key="paired_a")
                    with c2:
                        remaining = [c for c in numeric_cols_stat if c != col_before]
                        col_after = st.selectbox("After / Column 2:", remaining, key="paired_b")

                    if st.button("Run Paired T-Test", type="primary", key="run_paired"):
                        paired_df = df[[col_before, col_after]].dropna()
                        t_stat, p_val = scipy_stats.ttest_rel(paired_df[col_before], paired_df[col_after])

                        diff = paired_df[col_before] - paired_df[col_after]
                        cohens_d = diff.mean() / diff.std() if diff.std() > 0 else 0
                        effect_label = "Large" if abs(cohens_d) > 0.8 else "Medium" if abs(cohens_d) > 0.5 else "Small"

                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric(f"Mean ({col_before})", f"{paired_df[col_before].mean():.4f}")
                        with c2:
                            st.metric(f"Mean ({col_after})", f"{paired_df[col_after].mean():.4f}")
                        with c3:
                            st.metric("T-Statistic", f"{t_stat:.4f}")
                        with c4:
                            st.metric("P-value", f"{p_val:.6f}")

                        c1, c2 = st.columns(2)
                        with c1:
                            st.metric("Mean Difference", f"{diff.mean():.4f}")
                        with c2:
                            st.metric("Cohen's d", f"{cohens_d:.4f}", effect_label)

                        if p_val < 0.05:
                            st.success(f"**Significant difference** between '{col_before}' and '{col_after}' (p = {p_val:.6f}). Mean change = {diff.mean():.4f}.")
                        else:
                            st.info(f"**No significant difference** between '{col_before}' and '{col_after}' (p = {p_val:.6f}).")

        # --- ANOVA ---
        with stat_tabs[2]:
            st.markdown("#### ANOVA (Analysis of Variance)")
            st.markdown("*Tests if means differ across 3+ groups. Extension of the t-test.*")

            if len(numeric_cols_stat) == 0 or len(cat_cols_stat) == 0:
                st.info("Need at least 1 numeric column and 1 categorical column.")
            else:
                num_col = st.selectbox("Numeric column (values):", numeric_cols_stat, key="anova_num")
                group_col = st.selectbox("Group column (categories):", cat_cols_stat, key="anova_grp")

                n_groups = df[group_col].nunique()
                if n_groups < 2:
                    st.warning("Need at least 2 groups for ANOVA.")
                elif n_groups > 20:
                    st.warning(f"Too many groups ({n_groups}). ANOVA works best with fewer groups.")
                else:
                    if st.button("Run ANOVA", type="primary", key="run_anova"):
                        groups = [group[num_col].dropna().values for name, group in df.groupby(group_col) if len(group[num_col].dropna()) > 0]

                        if len(groups) >= 2:
                            # One-way ANOVA
                            f_stat, p_val = scipy_stats.f_oneway(*groups)

                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.metric("F-Statistic", f"{f_stat:.4f}")
                            with c2:
                                st.metric("P-value", f"{p_val:.6f}")
                            with c3:
                                st.metric("Result", "Significant ✅" if p_val < 0.05 else "Not Significant ❌")

                            # Effect size (Eta-squared)
                            group_means = df.groupby(group_col)[num_col].mean()
                            grand_mean = df[num_col].mean()
                            ss_between = sum(len(df[df[group_col]==g]) * (group_means[g] - grand_mean)**2 for g in group_means.index)
                            ss_total = ((df[num_col].dropna() - grand_mean)**2).sum()
                            eta_sq = ss_between / ss_total if ss_total > 0 else 0
                            eta_label = "Large" if eta_sq > 0.14 else "Medium" if eta_sq > 0.06 else "Small"

                            st.metric("Eta-squared (Effect Size)", f"{eta_sq:.4f}", eta_label)

                            st.markdown("---")
                            if p_val < 0.05:
                                st.success(f"**At least one group mean is significantly different** (F = {f_stat:.4f}, p = {p_val:.6f}). Effect size: {eta_label} (η² = {eta_sq:.4f}).")

                                # Tukey's HSD post-hoc test
                                st.markdown("##### Post-Hoc: Tukey's HSD")
                                st.markdown("*Which specific groups differ from each other?*")

                                from itertools import combinations
                                group_names = df[group_col].dropna().unique()
                                posthoc_results = []

                                for g1, g2 in combinations(group_names, 2):
                                    d1 = df[df[group_col] == g1][num_col].dropna()
                                    d2 = df[df[group_col] == g2][num_col].dropna()
                                    if len(d1) > 0 and len(d2) > 0:
                                        t_s, t_p = scipy_stats.ttest_ind(d1, d2)
                                        # Bonferroni correction
                                        n_comparisons = len(list(combinations(group_names, 2)))
                                        adjusted_p = min(t_p * n_comparisons, 1.0)
                                        posthoc_results.append({
                                            "Group 1": str(g1),
                                            "Group 2": str(g2),
                                            "Mean 1": round(d1.mean(), 4),
                                            "Mean 2": round(d2.mean(), 4),
                                            "Difference": round(d1.mean() - d2.mean(), 4),
                                            "P-value (adjusted)": round(adjusted_p, 6),
                                            "Significant?": "Yes ✅" if adjusted_p < 0.05 else "No ❌"
                                        })

                                if posthoc_results:
                                    st.dataframe(pd.DataFrame(posthoc_results), use_container_width=True, hide_index=True)
                            else:
                                st.info(f"**No significant difference** found between groups (p = {p_val:.6f}).")

                            # Group means visualization
                            group_stats = df.groupby(group_col)[num_col].agg(['mean', 'std', 'count']).reset_index()
                            fig = px.bar(
                                group_stats, x=group_col, y='mean',
                                error_y='std',
                                title=f"Mean {num_col} by {group_col}",
                                color_discrete_sequence=["#2E8B57"]
                            )
                            fig.update_layout(height=400)
                            st.plotly_chart(fig, use_container_width=True)

                            # Box plot
                            fig = px.box(
                                df, x=group_col, y=num_col,
                                title=f"{num_col} Distribution by {group_col}",
                                color=group_col
                            )
                            fig.update_layout(height=400, showlegend=False)
                            st.plotly_chart(fig, use_container_width=True)

        # --- Chi-Square ---
        with stat_tabs[3]:
            st.markdown("#### Chi-Square Test of Independence")
            st.markdown("*Tests if two categorical variables are related or independent.*")

            if len(cat_cols_stat) < 2:
                st.info("Need at least 2 categorical columns for chi-square test.")
            else:
                c1, c2 = st.columns(2)
                with c1:
                    chi_col1 = st.selectbox("Variable 1:", cat_cols_stat, key="chi_col1")
                with c2:
                    remaining = [c for c in cat_cols_stat if c != chi_col1]
                    chi_col2 = st.selectbox("Variable 2:", remaining, key="chi_col2")

                if df[chi_col1].nunique() > 20 or df[chi_col2].nunique() > 20:
                    st.warning("Too many categories. Chi-square works best with fewer than 20 categories per variable.")
                else:
                    if st.button("Run Chi-Square Test", type="primary", key="run_chi"):
                        contingency = pd.crosstab(df[chi_col1], df[chi_col2])

                        chi2, p_val, dof, expected = scipy_stats.chi2_contingency(contingency)

                        # Cramér's V (effect size)
                        n = contingency.sum().sum()
                        min_dim = min(contingency.shape) - 1
                        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0
                        v_label = "Strong" if cramers_v > 0.5 else "Moderate" if cramers_v > 0.3 else "Weak"

                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("Chi-Square (χ²)", f"{chi2:.4f}")
                        with c2:
                            st.metric("P-value", f"{p_val:.6f}")
                        with c3:
                            st.metric("Degrees of Freedom", f"{dof}")
                        with c4:
                            st.metric("Cramér's V", f"{cramers_v:.4f}", v_label)

                        st.markdown("---")
                        if p_val < 0.05:
                            st.success(f"**Variables ARE related** (χ² = {chi2:.4f}, p = {p_val:.6f}). Association strength: {v_label} (V = {cramers_v:.4f}).")
                        else:
                            st.info(f"**Variables are NOT related** (χ² = {chi2:.4f}, p = {p_val:.6f}). They appear to be independent.")

                        # Contingency table
                        st.markdown("##### Observed Frequencies")
                        st.dataframe(contingency, use_container_width=True)

                        st.markdown("##### Expected Frequencies (if independent)")
                        expected_df = pd.DataFrame(expected, index=contingency.index, columns=contingency.columns).round(2)
                        st.dataframe(expected_df, use_container_width=True)

                        # Heatmap
                        fig = px.imshow(
                            contingency, text_auto=True,
                            title=f"Cross-Tabulation: {chi_col1} vs {chi_col2}",
                            color_continuous_scale="Greens"
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)

        # --- Non-Parametric Tests ---
        with stat_tabs[4]:
            st.markdown("#### Non-Parametric Tests")
            st.markdown("*Use when data is NOT normally distributed. These tests don't assume a specific distribution.*")

            if len(numeric_cols_stat) == 0:
                st.info("No numeric columns available.")
            else:
                np_test = st.radio(
                    "Select test:",
                    ["Mann-Whitney U (2 groups)", "Wilcoxon Signed-Rank (paired)", "Kruskal-Wallis (3+ groups)", "Spearman Correlation"],
                    horizontal=True,
                    key="np_test_type"
                )

                if np_test == "Mann-Whitney U (2 groups)":
                    st.markdown("*Non-parametric alternative to independent t-test.*")
                    num_col = st.selectbox("Numeric column:", numeric_cols_stat, key="mw_num")
                    mw_group_options = cat_cols_stat + [c for c in numeric_cols_stat if df[c].nunique() <= 5]
                    if len(mw_group_options) == 0:
                        st.warning("No categorical or low-cardinality columns available for grouping.")
                    else:
                        group_col = st.selectbox("Group column:", mw_group_options, key="mw_grp")

                        groups = df[group_col].dropna().unique()[:10]
                        if len(groups) >= 2:
                            c1, c2 = st.columns(2)
                            with c1:
                                ga = st.selectbox("Group A:", groups, key="mw_ga")
                            with c2:
                                gb = st.selectbox("Group B:", [g for g in groups if g != ga], key="mw_gb")

                            if st.button("Run Mann-Whitney U", type="primary", key="run_mw"):
                                da = df[df[group_col] == ga][num_col].dropna()
                                db = df[df[group_col] == gb][num_col].dropna()

                                u_stat, p_val = scipy_stats.mannwhitneyu(da, db, alternative='two-sided')

                                # Effect size (rank-biserial correlation)
                                n1, n2 = len(da), len(db)
                                r = 1 - (2 * u_stat) / (n1 * n2)

                                c1, c2, c3, c4 = st.columns(4)
                                with c1:
                                    st.metric("U-Statistic", f"{u_stat:.4f}")
                                with c2:
                                    st.metric("P-value", f"{p_val:.6f}")
                                with c3:
                                    st.metric("Effect Size (r)", f"{r:.4f}")
                                with c4:
                                    st.metric("Result", "Significant ✅" if p_val < 0.05 else "Not Significant ❌")

                                c1, c2 = st.columns(2)
                                with c1:
                                    st.metric(f"Median ({ga})", f"{da.median():.4f}")
                                with c2:
                                    st.metric(f"Median ({gb})", f"{db.median():.4f}")

                                if p_val < 0.05:
                                    st.success(f"**Significant difference** in '{num_col}' between '{ga}' and '{gb}' (p = {p_val:.6f}).")
                                else:
                                    st.info(f"**No significant difference** (p = {p_val:.6f}).")
                        else:
                            st.warning("Need at least 2 groups for Mann-Whitney U test.")

                elif np_test == "Wilcoxon Signed-Rank (paired)":
                    st.markdown("*Non-parametric alternative to paired t-test.*")
                    c1, c2 = st.columns(2)
                    with c1:
                        wa = st.selectbox("Column 1:", numeric_cols_stat, key="wil_a")
                    with c2:
                        wb = st.selectbox("Column 2:", [c for c in numeric_cols_stat if c != wa], key="wil_b")

                    if st.button("Run Wilcoxon", type="primary", key="run_wil"):
                        paired = df[[wa, wb]].dropna()
                        w_stat, p_val = scipy_stats.wilcoxon(paired[wa], paired[wb])

                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("W-Statistic", f"{w_stat:.4f}")
                        with c2:
                            st.metric("P-value", f"{p_val:.6f}")
                        with c3:
                            st.metric("Result", "Significant ✅" if p_val < 0.05 else "Not Significant ❌")

                elif np_test == "Kruskal-Wallis (3+ groups)":
                    st.markdown("*Non-parametric alternative to ANOVA.*")
                    num_col = st.selectbox("Numeric column:", numeric_cols_stat, key="kw_num")
                    group_col = st.selectbox("Group column:", cat_cols_stat, key="kw_grp")

                    if st.button("Run Kruskal-Wallis", type="primary", key="run_kw"):
                        groups = [g[num_col].dropna().values for _, g in df.groupby(group_col) if len(g[num_col].dropna()) > 0]
                        if len(groups) >= 2:
                            h_stat, p_val = scipy_stats.kruskal(*groups)
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.metric("H-Statistic", f"{h_stat:.4f}")
                            with c2:
                                st.metric("P-value", f"{p_val:.6f}")
                            with c3:
                                st.metric("Result", "Significant ✅" if p_val < 0.05 else "Not Significant ❌")

                            if p_val < 0.05:
                                st.success(f"**At least one group differs significantly** (H = {h_stat:.4f}, p = {p_val:.6f}).")
                            else:
                                st.info(f"**No significant difference between groups** (p = {p_val:.6f}).")

                elif np_test == "Spearman Correlation":
                    st.markdown("*Non-parametric correlation — measures monotonic relationships.*")
                    c1, c2 = st.columns(2)
                    with c1:
                        sp_a = st.selectbox("Column A:", numeric_cols_stat, key="sp_a")
                    with c2:
                        sp_b = st.selectbox("Column B:", [c for c in numeric_cols_stat if c != sp_a], key="sp_b")

                    if st.button("Run Spearman", type="primary", key="run_sp"):
                        data = df[[sp_a, sp_b]].dropna()
                        rho, p_val = scipy_stats.spearmanr(data[sp_a], data[sp_b])

                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Spearman's ρ", f"{rho:.4f}")
                        with c2:
                            st.metric("P-value", f"{p_val:.6f}")
                        with c3:
                            strength = "Strong" if abs(rho) > 0.7 else "Moderate" if abs(rho) > 0.4 else "Weak"
                            st.metric("Strength", strength)

                        if p_val < 0.05:
                            direction = "positive" if rho > 0 else "negative"
                            st.success(f"**Significant {direction} monotonic relationship** (ρ = {rho:.4f}, p = {p_val:.6f}).")

        # --- Regression ---
        with stat_tabs[5]:
            st.markdown("#### Regression Analysis")
            st.markdown("*Model the relationship between variables.*")

            if len(numeric_cols_stat) < 2:
                st.info("Need at least 2 numeric columns for regression.")
            else:
                dep_var = st.selectbox("Dependent variable (Y):", numeric_cols_stat, key="reg_y")
                indep_vars = st.multiselect("Independent variable(s) (X):",
                                            [c for c in numeric_cols_stat if c != dep_var], key="reg_x")

                if indep_vars and st.button("Run Regression", type="primary", key="run_reg"):
                    reg_data = df[[dep_var] + indep_vars].dropna()

                    if len(reg_data) < len(indep_vars) + 2:
                        st.error("Not enough data points for regression.")
                    else:
                        from numpy.linalg import lstsq

                        Y = reg_data[dep_var].values
                        X = reg_data[indep_vars].values
                        X_with_intercept = np.column_stack([np.ones(len(X)), X])

                        # OLS
                        try:
                            coeffs, residuals, rank, sv = lstsq(X_with_intercept, Y, rcond=None)

                            # Predictions and R²
                            Y_pred = X_with_intercept @ coeffs
                            ss_res = np.sum((Y - Y_pred) ** 2)
                            ss_tot = np.sum((Y - Y.mean()) ** 2)
                            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                            adj_r_squared = 1 - (1 - r_squared) * (len(Y) - 1) / (len(Y) - len(indep_vars) - 1)

                            # RMSE and MAE
                            rmse = np.sqrt(np.mean((Y - Y_pred) ** 2))
                            mae = np.mean(np.abs(Y - Y_pred))

                            c1, c2, c3, c4 = st.columns(4)
                            with c1:
                                st.metric("R²", f"{r_squared:.4f}")
                            with c2:
                                st.metric("Adjusted R²", f"{adj_r_squared:.4f}")
                            with c3:
                                st.metric("RMSE", f"{rmse:.4f}")
                            with c4:
                                st.metric("MAE", f"{mae:.4f}")

                            # Coefficients table
                            coeff_df = pd.DataFrame({
                                "Variable": ["Intercept"] + indep_vars,
                                "Coefficient": [round(c, 6) for c in coeffs]
                            })
                            st.markdown("##### Coefficients")
                            st.dataframe(coeff_df, use_container_width=True, hide_index=True)

                            # Equation
                            eq_parts = [f"{coeffs[0]:.4f}"]
                            for i, var in enumerate(indep_vars):
                                sign = "+" if coeffs[i+1] >= 0 else ""
                                eq_parts.append(f"{sign} {coeffs[i+1]:.4f} × {var}")
                            equation = f"{dep_var} = {' '.join(eq_parts)}"
                            st.code(equation)

                            # R² interpretation
                            if r_squared > 0.7:
                                st.success(f"R² = {r_squared:.4f} — Model explains {r_squared*100:.1f}% of the variance. Strong fit.")
                            elif r_squared > 0.4:
                                st.warning(f"R² = {r_squared:.4f} — Model explains {r_squared*100:.1f}% of the variance. Moderate fit.")
                            else:
                                st.error(f"R² = {r_squared:.4f} — Model explains only {r_squared*100:.1f}% of the variance. Weak fit. Consider adding more variables.")

                            # Actual vs Predicted plot
                            if len(indep_vars) == 1:
                                fig = px.scatter(
                                    x=reg_data[indep_vars[0]], y=Y,
                                    labels={'x': indep_vars[0], 'y': dep_var},
                                    title=f"Regression: {dep_var} vs {indep_vars[0]}",
                                    color_discrete_sequence=["#2E8B57"],
                                    opacity=0.5
                                )
                                sorted_idx = np.argsort(X[:, 0])
                                fig.add_trace(go.Scatter(
                                    x=X[sorted_idx, 0], y=Y_pred[sorted_idx],
                                    mode='lines', name='Regression Line',
                                    line=dict(color='#FF6B6B', width=2)
                                ))
                                fig.update_layout(height=400)
                                st.plotly_chart(fig, use_container_width=True)

                            # Residuals plot
                            residuals_arr = Y - Y_pred
                            fig_res = px.scatter(
                                x=Y_pred, y=residuals_arr,
                                labels={'x': 'Predicted', 'y': 'Residuals'},
                                title="Residuals vs Predicted",
                                color_discrete_sequence=["#2E8B57"],
                                opacity=0.5
                            )
                            fig_res.add_hline(y=0, line_dash="dash", line_color="red")
                            fig_res.update_layout(height=350)
                            st.plotly_chart(fig_res, use_container_width=True)

                        except Exception as e:
                            st.error(f"Regression failed: {str(e)}")

        # --- Confidence Intervals ---
        with stat_tabs[6]:
            st.markdown("#### Confidence Intervals")
            st.markdown("*Estimate the range where the true population parameter likely falls.*")

            if len(numeric_cols_stat) == 0:
                st.info("No numeric columns available.")
            else:
                selected_col = st.selectbox("Select column:", numeric_cols_stat, key="ci_col")
                confidence = st.select_slider("Confidence level:", [0.90, 0.95, 0.99], value=0.95, key="ci_level")

                col_data = df[selected_col].dropna()

                if len(col_data) > 0:
                    mean = col_data.mean()
                    se = scipy_stats.sem(col_data)
                    ci = scipy_stats.t.interval(confidence, len(col_data)-1, loc=mean, scale=se)

                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Sample Mean", f"{mean:.4f}")
                    with c2:
                        st.metric("Std Error", f"{se:.6f}")
                    with c3:
                        st.metric(f"Lower Bound ({confidence*100:.0f}%)", f"{ci[0]:.4f}")
                    with c4:
                        st.metric(f"Upper Bound ({confidence*100:.0f}%)", f"{ci[1]:.4f}")

                    margin = ci[1] - mean
                    st.markdown(f"**Interpretation:** We are **{confidence*100:.0f}% confident** that the true population mean of '{selected_col}' lies between **{ci[0]:.4f}** and **{ci[1]:.4f}** (margin of error: ±{margin:.4f}).")

                    # Visual
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(x=col_data, nbinsx=30, marker_color="#2E8B57", opacity=0.6, name="Data"))
                    fig.add_vline(x=mean, line_color="blue", line_dash="solid", annotation_text="Mean")
                    fig.add_vline(x=ci[0], line_color="red", line_dash="dash", annotation_text=f"Lower CI")
                    fig.add_vline(x=ci[1], line_color="red", line_dash="dash", annotation_text=f"Upper CI")
                    fig.add_vrect(x0=ci[0], x1=ci[1], fillcolor="red", opacity=0.08)
                    fig.update_layout(title=f"{confidence*100:.0f}% Confidence Interval for {selected_col}", height=400)
                    st.plotly_chart(fig, use_container_width=True)

                    # All three CI levels
                    st.markdown("##### Comparison of CI Levels")
                    ci_data = []
                    for level in [0.90, 0.95, 0.99]:
                        ci_l = scipy_stats.t.interval(level, len(col_data)-1, loc=mean, scale=se)
                        ci_data.append({
                            "Level": f"{level*100:.0f}%",
                            "Lower": round(ci_l[0], 4),
                            "Upper": round(ci_l[1], 4),
                            "Width": round(ci_l[1] - ci_l[0], 4),
                            "Margin": round(ci_l[1] - mean, 4)
                        })
                    st.dataframe(pd.DataFrame(ci_data), use_container_width=True, hide_index=True)

        # --- Auto-Test ---
        with stat_tabs[7]:
            st.markdown("#### Auto-Test — AI Picks the Right Test")
            st.markdown("*Tell the AI what you want to compare, and it will select and run the appropriate statistical test.*")

            auto_question = st.text_area(
                "What do you want to test? Describe in plain English:",
                placeholder="Examples:\n- Is there a difference in salary between men and women?\n- Does region affect sales performance?\n- Is age related to income?\n- Has revenue changed from Q1 to Q2?",
                key="auto_test_q"
            )

            if auto_question and st.button("🤖 Run Auto-Test", type="primary", key="run_auto"):
                with st.spinner("AI selecting and running the right test..."):
                    prompt = f"""You are a statistician. Based on the user's question and dataset, recommend the BEST statistical test.

Dataset info:
- Columns: {list(df.columns)}
- Types: {df.dtypes.to_dict()}
- Numeric columns: {numeric_cols_stat}
- Categorical columns: {cat_cols_stat}
- Sample size: {len(df)}
- Sample data: {df.head(3).to_dict()}

User's question: {auto_question}

Respond with:
1. Which test to use and why (e.g., "Two-sample t-test because you're comparing means of a numeric variable across 2 groups")
2. The null hypothesis (H₀) and alternative hypothesis (H₁)
3. Which columns to use
4. Assumptions to check
5. What the results would mean in business terms
6. If the data violates assumptions, what alternative test to use instead

Be specific about column names from the dataset."""
                    response = get_ai_explanation(prompt)
                    st.markdown(response)

# ==========================================================
    # TAB 6: Visualizations (Matplotlib + Seaborn)
    # ==========================================================
    with tab6:
        st.markdown("### 📈 Visualizations")
        st.markdown("Auto-generated charts using Matplotlib & Seaborn. Publication-ready plots.")

        viz_tabs = st.tabs([
            "📊 Univariate",
            "🔗 Bivariate",
            "🗺️ Multivariate",
            "📉 Distribution Gallery",
            "🎨 Correlation Plots",
            "📋 Categorical Plots",
            "⚡ Auto-Visualize All"
        ])

        numeric_cols_viz = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols_viz = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # Set seaborn style
        sns.set_style("whitegrid")
        sns.set_palette("Set2")

        # --- Univariate ---
        with viz_tabs[0]:
            st.markdown("#### Univariate Analysis")
            st.markdown("*Explore one variable at a time.*")

            col_type = st.radio("Column type:", ["Numeric", "Categorical"], horizontal=True, key="uni_type")

            if col_type == "Numeric":
                if len(numeric_cols_viz) == 0:
                    st.info("No numeric columns available.")
                else:
                    selected_col = st.selectbox("Select column:", numeric_cols_viz, key="uni_num_col")
                    col_data = df[selected_col].dropna()

                    chart_type = st.multiselect(
                        "Select chart types:",
                        ["Histogram", "KDE Plot", "Box Plot", "Violin Plot", "Strip Plot", "ECDF"],
                        default=["Histogram", "Box Plot"],
                        key="uni_charts"
                    )

                    # Color picker
                    color = st.color_picker("Chart color:", "#2E8B57", key="uni_color")

                    bins = st.slider("Histogram bins:", 10, 100, 30, key="uni_bins")

                    if len(chart_type) > 0:
                        cols_per_row = min(len(chart_type), 3)
                        cols = st.columns(cols_per_row)

                        for i, ct in enumerate(chart_type):
                            with cols[i % cols_per_row]:
                                fig, ax = plt.subplots(figsize=(8, 5))

                                if ct == "Histogram":
                                    ax.hist(col_data, bins=bins, color=color, edgecolor='white', alpha=0.8)
                                    ax.axvline(col_data.mean(), color='red', linestyle='--', label=f'Mean: {col_data.mean():.2f}')
                                    ax.axvline(col_data.median(), color='orange', linestyle=':', label=f'Median: {col_data.median():.2f}')
                                    ax.legend(fontsize=9)
                                    ax.set_title(f"Histogram — {selected_col}", fontsize=13, fontweight='bold')

                                elif ct == "KDE Plot":
                                    sns.kdeplot(data=col_data, fill=True, color=color, alpha=0.5, ax=ax)
                                    ax.axvline(col_data.mean(), color='red', linestyle='--', label=f'Mean: {col_data.mean():.2f}')
                                    ax.axvline(col_data.median(), color='orange', linestyle=':', label=f'Median: {col_data.median():.2f}')
                                    ax.legend(fontsize=9)
                                    ax.set_title(f"KDE Plot — {selected_col}", fontsize=13, fontweight='bold')

                                elif ct == "Box Plot":
                                    bp = ax.boxplot(col_data, vert=True, patch_artist=True,
                                                    boxprops=dict(facecolor=color, alpha=0.7),
                                                    medianprops=dict(color='red', linewidth=2),
                                                    flierprops=dict(marker='o', markerfacecolor='red', markersize=6))
                                    ax.set_title(f"Box Plot — {selected_col}", fontsize=13, fontweight='bold')
                                    ax.set_ylabel(selected_col)

                                elif ct == "Violin Plot":
                                    parts = ax.violinplot(col_data, showmeans=True, showmedians=True)
                                    for pc in parts['bodies']:
                                        pc.set_facecolor(color)
                                        pc.set_alpha(0.6)
                                    ax.set_title(f"Violin Plot — {selected_col}", fontsize=13, fontweight='bold')

                                elif ct == "Strip Plot":
                                    sns.stripplot(y=col_data, color=color, alpha=0.4, jitter=True, ax=ax)
                                    ax.set_title(f"Strip Plot — {selected_col}", fontsize=13, fontweight='bold')

                                elif ct == "ECDF":
                                    sorted_data = np.sort(col_data)
                                    ecdf = np.arange(1, len(sorted_data)+1) / len(sorted_data)
                                    ax.step(sorted_data, ecdf, color=color, linewidth=2)
                                    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50th percentile')
                                    ax.legend(fontsize=9)
                                    ax.set_xlabel(selected_col)
                                    ax.set_ylabel("Cumulative Probability")
                                    ax.set_title(f"ECDF — {selected_col}", fontsize=13, fontweight='bold')

                                ax.set_xlabel(selected_col if ct not in ["Box Plot", "Violin Plot", "Strip Plot"] else "")
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close()

            else:  # Categorical
                if len(cat_cols_viz) == 0:
                    st.info("No categorical columns available.")
                else:
                    selected_col = st.selectbox("Select column:", cat_cols_viz, key="uni_cat_col")

                    chart_type = st.multiselect(
                        "Select chart types:",
                        ["Bar Chart", "Horizontal Bar", "Pie Chart", "Donut Chart"],
                        default=["Bar Chart", "Pie Chart"],
                        key="uni_cat_charts"
                    )

                    vc = df[selected_col].value_counts()

                    if len(chart_type) > 0:
                        cols_per_row = min(len(chart_type), 2)
                        cols = st.columns(cols_per_row)

                        for i, ct in enumerate(chart_type):
                            with cols[i % cols_per_row]:
                                fig, ax = plt.subplots(figsize=(8, 5))

                                if ct == "Bar Chart":
                                    colors = sns.color_palette("Set2", len(vc))
                                    ax.bar(vc.index.astype(str), vc.values, color=colors, edgecolor='white')
                                    for j, v in enumerate(vc.values):
                                        ax.text(j, v + max(vc.values)*0.02, str(v), ha='center', fontsize=10, fontweight='bold')
                                    ax.set_title(f"Bar Chart — {selected_col}", fontsize=13, fontweight='bold')
                                    plt.xticks(rotation=45, ha='right')

                                elif ct == "Horizontal Bar":
                                    colors = sns.color_palette("Set2", len(vc))
                                    ax.barh(vc.index.astype(str), vc.values, color=colors, edgecolor='white')
                                    for j, v in enumerate(vc.values):
                                        ax.text(v + max(vc.values)*0.02, j, str(v), va='center', fontsize=10, fontweight='bold')
                                    ax.set_title(f"Horizontal Bar — {selected_col}", fontsize=13, fontweight='bold')

                                elif ct == "Pie Chart":
                                    colors = sns.color_palette("Set2", len(vc))
                                    ax.pie(vc.values, labels=vc.index.astype(str), autopct='%1.1f%%',
                                           colors=colors, startangle=90, textprops={'fontsize': 10})
                                    ax.set_title(f"Pie Chart — {selected_col}", fontsize=13, fontweight='bold')

                                elif ct == "Donut Chart":
                                    colors = sns.color_palette("Set2", len(vc))
                                    wedges, texts, autotexts = ax.pie(vc.values, labels=vc.index.astype(str),
                                                                      autopct='%1.1f%%', colors=colors,
                                                                      startangle=90, pctdistance=0.85,
                                                                      textprops={'fontsize': 10})
                                    centre_circle = plt.Circle((0, 0), 0.60, fc='white')
                                    ax.add_artist(centre_circle)
                                    ax.set_title(f"Donut Chart — {selected_col}", fontsize=13, fontweight='bold')

                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close()

        # --- Bivariate ---
        with viz_tabs[1]:
            st.markdown("#### Bivariate Analysis")
            st.markdown("*Explore relationships between two variables.*")

            c1, c2 = st.columns(2)
            with c1:
                col_x = st.selectbox("X variable:", df.columns, key="biv_viz_x")
            with c2:
                col_y = st.selectbox("Y variable:", [c for c in df.columns if c != col_x], key="biv_viz_y")

            x_numeric = pd.api.types.is_numeric_dtype(df[col_x])
            y_numeric = pd.api.types.is_numeric_dtype(df[col_y])

            if x_numeric and y_numeric:
                chart_options = ["Scatter Plot", "Regression Plot", "Hexbin Plot", "Joint Plot", "Residual Plot"]
            elif x_numeric or y_numeric:
                chart_options = ["Box Plot by Group", "Violin by Group", "Swarm Plot", "Bar Plot (Mean)"]
            else:
                chart_options = ["Grouped Bar", "Heatmap (Crosstab)", "Stacked Bar"]

            chart_type = st.multiselect("Select chart types:", chart_options,
                                        default=[chart_options[0]], key="biv_viz_charts")

            if len(chart_type) > 0:
                cols_per_row = min(len(chart_type), 2)
                cols = st.columns(cols_per_row)

                for i, ct in enumerate(chart_type):
                    with cols[i % cols_per_row]:
                        fig, ax = plt.subplots(figsize=(8, 5))

                        try:
                            if ct == "Scatter Plot":
                                ax.scatter(df[col_x], df[col_y], alpha=0.5, color='#2E8B57', edgecolor='white', s=40)
                                ax.set_xlabel(col_x, fontsize=11)
                                ax.set_ylabel(col_y, fontsize=11)
                                ax.set_title(f"Scatter: {col_x} vs {col_y}", fontsize=13, fontweight='bold')

                            elif ct == "Regression Plot":
                                sns.regplot(x=col_x, y=col_y, data=df, ax=ax,
                                           scatter_kws={'alpha': 0.4, 'color': '#2E8B57'},
                                           line_kws={'color': 'red', 'linewidth': 2})
                                ax.set_title(f"Regression: {col_x} vs {col_y}", fontsize=13, fontweight='bold')

                            elif ct == "Hexbin Plot":
                                hb = ax.hexbin(df[col_x].dropna(), df[col_y].dropna(), gridsize=20, cmap='YlGn', mincnt=1)
                                plt.colorbar(hb, ax=ax, label='Count')
                                ax.set_xlabel(col_x)
                                ax.set_ylabel(col_y)
                                ax.set_title(f"Hexbin: {col_x} vs {col_y}", fontsize=13, fontweight='bold')

                            elif ct == "Joint Plot":
                                plt.close()
                                g = sns.jointplot(x=col_x, y=col_y, data=df, kind='scatter',
                                                  color='#2E8B57', alpha=0.5)
                                g.fig.suptitle(f"Joint: {col_x} vs {col_y}", y=1.02, fontsize=13, fontweight='bold')
                                st.pyplot(g.fig)
                                plt.close()
                                continue

                            elif ct == "Residual Plot":
                                sns.residplot(x=col_x, y=col_y, data=df, ax=ax,
                                             scatter_kws={'alpha': 0.4, 'color': '#2E8B57'})
                                ax.set_title(f"Residuals: {col_x} vs {col_y}", fontsize=13, fontweight='bold')

                            elif ct == "Box Plot by Group":
                                cat_col = col_x if not x_numeric else col_y
                                num_col = col_y if not x_numeric else col_x
                                if df[cat_col].nunique() <= 15:
                                    sns.boxplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2")
                                    ax.set_title(f"Box: {num_col} by {cat_col}", fontsize=13, fontweight='bold')
                                    plt.xticks(rotation=45, ha='right')

                            elif ct == "Violin by Group":
                                cat_col = col_x if not x_numeric else col_y
                                num_col = col_y if not x_numeric else col_x
                                if df[cat_col].nunique() <= 15:
                                    sns.violinplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2", inner="box")
                                    ax.set_title(f"Violin: {num_col} by {cat_col}", fontsize=13, fontweight='bold')
                                    plt.xticks(rotation=45, ha='right')

                            elif ct == "Swarm Plot":
                                cat_col = col_x if not x_numeric else col_y
                                num_col = col_y if not x_numeric else col_x
                                if df[cat_col].nunique() <= 10 and len(df) <= 500:
                                    sns.swarmplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2", size=4)
                                    ax.set_title(f"Swarm: {num_col} by {cat_col}", fontsize=13, fontweight='bold')
                                    plt.xticks(rotation=45, ha='right')
                                else:
                                    st.info("Swarm plot works best with ≤500 rows and ≤10 categories.")

                            elif ct == "Bar Plot (Mean)":
                                cat_col = col_x if not x_numeric else col_y
                                num_col = col_y if not x_numeric else col_x
                                if df[cat_col].nunique() <= 15:
                                    sns.barplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2", ci=95, estimator=np.mean)
                                    ax.set_title(f"Mean {num_col} by {cat_col} (95% CI)", fontsize=13, fontweight='bold')
                                    plt.xticks(rotation=45, ha='right')

                            elif ct == "Grouped Bar":
                                cross = pd.crosstab(df[col_x], df[col_y])
                                cross.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='white')
                                ax.set_title(f"Grouped Bar: {col_x} vs {col_y}", fontsize=13, fontweight='bold')
                                plt.xticks(rotation=45, ha='right')
                                ax.legend(title=col_y, fontsize=8)

                            elif ct == "Heatmap (Crosstab)":
                                cross = pd.crosstab(df[col_x], df[col_y])
                                sns.heatmap(cross, annot=True, fmt='d', cmap='YlGn', ax=ax)
                                ax.set_title(f"Heatmap: {col_x} vs {col_y}", fontsize=13, fontweight='bold')

                            elif ct == "Stacked Bar":
                                cross = pd.crosstab(df[col_x], df[col_y])
                                cross.plot(kind='bar', stacked=True, ax=ax, colormap='Set2', edgecolor='white')
                                ax.set_title(f"Stacked: {col_x} vs {col_y}", fontsize=13, fontweight='bold')
                                plt.xticks(rotation=45, ha='right')
                                ax.legend(title=col_y, fontsize=8)

                            plt.tight_layout()
                            st.pyplot(fig)
                        except Exception as e:
                            st.warning(f"Chart failed: {str(e)}")
                        finally:
                            plt.close()

        # --- Multivariate ---
        with viz_tabs[2]:
            st.markdown("#### Multivariate Analysis")
            st.markdown("*Visualize 3+ variables simultaneously.*")

            if len(numeric_cols_viz) < 2:
                st.info("Need at least 2 numeric columns.")
            else:
                multi_chart = st.selectbox(
                    "Chart type:",
                    ["Pair Plot", "Scatter with Color", "Scatter with Size", "Parallel Coordinates", "3D Scatter"],
                    key="multi_chart"
                )

                if multi_chart == "Pair Plot":
                    pair_cols = st.multiselect("Select columns (2-5):", numeric_cols_viz,
                                              default=numeric_cols_viz[:min(4, len(numeric_cols_viz))], key="pair_cols")
                    hue_col = st.selectbox("Color by (optional):", ["None"] + cat_cols_viz, key="pair_hue")

                    if len(pair_cols) >= 2 and st.button("Generate Pair Plot", type="primary", key="gen_pair"):
                        with st.spinner("Generating pair plot..."):
                            hue = hue_col if hue_col != "None" else None
                            g = sns.pairplot(df[pair_cols + ([hue_col] if hue else [])].dropna(),
                                           hue=hue, palette="Set2", diag_kind="kde",
                                           plot_kws={'alpha': 0.5, 's': 30})
                            g.fig.suptitle("Pair Plot", y=1.02, fontsize=14, fontweight='bold')
                            st.pyplot(g.fig)
                            plt.close()

                elif multi_chart == "Scatter with Color":
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        sx = st.selectbox("X:", numeric_cols_viz, key="sc_x")
                    with c2:
                        sy = st.selectbox("Y:", [c for c in numeric_cols_viz if c != sx], key="sc_y")
                    with c3:
                        sc = st.selectbox("Color:", cat_cols_viz + numeric_cols_viz, key="sc_c")

                    fig, ax = plt.subplots(figsize=(10, 6))
                    if sc in cat_cols_viz:
                        for j, cat in enumerate(df[sc].dropna().unique()):
                            mask = df[sc] == cat
                            ax.scatter(df.loc[mask, sx], df.loc[mask, sy], label=str(cat), alpha=0.6, s=40)
                        ax.legend(title=sc, fontsize=8)
                    else:
                        scatter = ax.scatter(df[sx], df[sy], c=df[sc], cmap='YlGn', alpha=0.6, s=40, edgecolor='white')
                        plt.colorbar(scatter, ax=ax, label=sc)
                    ax.set_xlabel(sx, fontsize=11)
                    ax.set_ylabel(sy, fontsize=11)
                    ax.set_title(f"{sx} vs {sy} (colored by {sc})", fontsize=13, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                elif multi_chart == "Scatter with Size":
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        sx = st.selectbox("X:", numeric_cols_viz, key="ss_x")
                    with c2:
                        sy = st.selectbox("Y:", [c for c in numeric_cols_viz if c != sx], key="ss_y")
                    with c3:
                        ss = st.selectbox("Size:", [c for c in numeric_cols_viz if c != sx and c != sy], key="ss_s")

                    plot_df = df[[sx, sy, ss]].dropna()
                    sizes = (plot_df[ss] - plot_df[ss].min()) / (plot_df[ss].max() - plot_df[ss].min()) * 200 + 20

                    fig, ax = plt.subplots(figsize=(10, 6))
                    scatter = ax.scatter(plot_df[sx], plot_df[sy], s=sizes, alpha=0.5, color='#2E8B57', edgecolor='white')
                    ax.set_xlabel(sx, fontsize=11)
                    ax.set_ylabel(sy, fontsize=11)
                    ax.set_title(f"{sx} vs {sy} (size = {ss})", fontsize=13, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                elif multi_chart == "Parallel Coordinates":
                    par_cols = st.multiselect("Select numeric columns:", numeric_cols_viz,
                                             default=numeric_cols_viz[:min(5, len(numeric_cols_viz))], key="par_cols")
                    par_hue = st.selectbox("Group by:", cat_cols_viz, key="par_hue") if len(cat_cols_viz) > 0 else None

                    if len(par_cols) >= 2 and par_hue:
                        from pandas.plotting import parallel_coordinates
                        plot_df = df[par_cols + [par_hue]].dropna()
                        # Normalize for better visualization
                        for col in par_cols:
                            col_min, col_max = plot_df[col].min(), plot_df[col].max()
                            if col_max != col_min:
                                plot_df[col] = (plot_df[col] - col_min) / (col_max - col_min)

                        fig, ax = plt.subplots(figsize=(12, 6))
                        parallel_coordinates(plot_df, par_hue, ax=ax, colormap='Set2', alpha=0.3)
                        ax.set_title("Parallel Coordinates (Normalized)", fontsize=13, fontweight='bold')
                        ax.legend(fontsize=8, loc='upper right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                elif multi_chart == "3D Scatter":
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        s3x = st.selectbox("X:", numeric_cols_viz, key="s3_x")
                    with c2:
                        s3y = st.selectbox("Y:", [c for c in numeric_cols_viz if c != s3x], key="s3_y")
                    with c3:
                        s3z = st.selectbox("Z:", [c for c in numeric_cols_viz if c != s3x and c != s3y], key="s3_z")

                    color_col = st.selectbox("Color by:", ["None"] + cat_cols_viz, key="s3_color")

                    fig_3d = px.scatter_3d(df, x=s3x, y=s3y, z=s3z,
                                          color=color_col if color_col != "None" else None,
                                          opacity=0.6, title=f"3D: {s3x} vs {s3y} vs {s3z}")
                    fig_3d.update_layout(height=600)
                    st.plotly_chart(fig_3d, use_container_width=True)

        # --- Distribution Gallery ---
        with viz_tabs[3]:
            st.markdown("#### Distribution Gallery")
            st.markdown("*All numeric distributions at a glance.*")

            if len(numeric_cols_viz) == 0:
                st.info("No numeric columns available.")
            else:
                plot_type = st.radio("Plot type:", ["Histogram + KDE", "Box Plots", "Violin Plots"], horizontal=True, key="dist_gal_type")

                cols_per_row = st.slider("Charts per row:", 1, 4, 3, key="dist_gal_cols")

                for i in range(0, len(numeric_cols_viz), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col_name in enumerate(numeric_cols_viz[i:i+cols_per_row]):
                        with cols[j]:
                            fig, ax = plt.subplots(figsize=(6, 4))
                            col_data = df[col_name].dropna()

                            if plot_type == "Histogram + KDE":
                                sns.histplot(col_data, kde=True, color='#2E8B57', alpha=0.6, ax=ax, bins=25)
                                ax.axvline(col_data.mean(), color='red', linestyle='--', linewidth=1, label=f'μ={col_data.mean():.1f}')
                                ax.legend(fontsize=8)
                            elif plot_type == "Box Plots":
                                sns.boxplot(y=col_data, color='#2E8B57', ax=ax)
                            elif plot_type == "Violin Plots":
                                sns.violinplot(y=col_data, color='#2E8B57', ax=ax, inner="box")

                            ax.set_title(col_name, fontsize=11, fontweight='bold')
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close()

        # --- Correlation Plots ---
        with viz_tabs[4]:
            st.markdown("#### Correlation Plots")

            if len(numeric_cols_viz) < 2:
                st.info("Need at least 2 numeric columns.")
            else:
                corr_plot_type = st.radio("Plot type:",
                    ["Heatmap (Annotated)", "Heatmap (Clustered)", "Correlation Bar Chart"],
                    horizontal=True, key="corr_plot_type")

                corr_cols = st.multiselect("Select columns:", numeric_cols_viz,
                                          default=numeric_cols_viz[:min(10, len(numeric_cols_viz))],
                                          key="corr_plot_cols")

                if len(corr_cols) >= 2:
                    corr_matrix = df[corr_cols].corr()

                    if corr_plot_type == "Heatmap (Annotated)":
                        fig, ax = plt.subplots(figsize=(max(8, len(corr_cols)*1.2), max(6, len(corr_cols)*1)))
                        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
                        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                                   center=0, mask=mask, square=True, ax=ax,
                                   linewidths=0.5, vmin=-1, vmax=1,
                                   cbar_kws={'shrink': 0.8})
                        ax.set_title("Correlation Heatmap (Lower Triangle)", fontsize=13, fontweight='bold')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                    elif corr_plot_type == "Heatmap (Clustered)":
                        g = sns.clustermap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                                          center=0, linewidths=0.5, figsize=(max(8, len(corr_cols)*1.2), max(6, len(corr_cols)*1)),
                                          vmin=-1, vmax=1)
                        g.fig.suptitle("Clustered Correlation Heatmap", y=1.02, fontsize=13, fontweight='bold')
                        st.pyplot(g.fig)
                        plt.close()

                    elif corr_plot_type == "Correlation Bar Chart":
                        target = st.selectbox("Show correlations with:", corr_cols, key="corr_target")
                        corr_values = corr_matrix[target].drop(target).sort_values()

                        fig, ax = plt.subplots(figsize=(10, max(4, len(corr_values)*0.4)))
                        colors = ['#FF6B6B' if v < 0 else '#2E8B57' for v in corr_values]
                        ax.barh(corr_values.index, corr_values.values, color=colors, edgecolor='white')
                        ax.axvline(x=0, color='gray', linewidth=0.8)
                        ax.set_xlabel("Correlation Coefficient")
                        ax.set_title(f"Correlations with {target}", fontsize=13, fontweight='bold')
                        for i, v in enumerate(corr_values.values):
                            ax.text(v + 0.02 if v >= 0 else v - 0.08, i, f'{v:.2f}', va='center', fontsize=9)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

        # --- Categorical Plots ---
        with viz_tabs[5]:
            st.markdown("#### Categorical Analysis Plots")

            if len(cat_cols_viz) == 0:
                st.info("No categorical columns available.")
            else:
                cat_col = st.selectbox("Categorical column:", cat_cols_viz, key="cat_plot_col")

                if len(numeric_cols_viz) > 0:
                    num_col = st.selectbox("Numeric column:", numeric_cols_viz, key="cat_plot_num")

                    cat_chart = st.multiselect("Chart types:",
                        ["Box by Group", "Violin by Group", "Bar (Mean + CI)", "Count Plot", "Swarm Plot"],
                        default=["Box by Group", "Bar (Mean + CI)"],
                        key="cat_plot_charts")

                    if df[cat_col].nunique() <= 15:
                        cols_per_row = min(len(cat_chart), 2)
                        cols = st.columns(max(1, cols_per_row))

                        for i, ct in enumerate(cat_chart):
                            with cols[i % max(1, cols_per_row)]:
                                fig, ax = plt.subplots(figsize=(8, 5))

                                try:
                                    if ct == "Box by Group":
                                        sns.boxplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2")
                                    elif ct == "Violin by Group":
                                        sns.violinplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2", inner="box")
                                    elif ct == "Bar (Mean + CI)":
                                        sns.barplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2", ci=95)
                                    elif ct == "Count Plot":
                                        sns.countplot(x=cat_col, data=df, ax=ax, palette="Set2",
                                                     order=df[cat_col].value_counts().index)
                                    elif ct == "Swarm Plot":
                                        if len(df) <= 500:
                                            sns.swarmplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2", size=3)
                                        else:
                                            sns.stripplot(x=cat_col, y=num_col, data=df, ax=ax, palette="Set2",
                                                         alpha=0.4, jitter=True, size=3)

                                    ax.set_title(f"{ct}: {num_col} by {cat_col}", fontsize=12, fontweight='bold')
                                    plt.xticks(rotation=45, ha='right')
                                    plt.tight_layout()
                                    st.pyplot(fig)
                                except Exception as e:
                                    st.warning(f"Chart failed: {str(e)}")
                                finally:
                                    plt.close()
                    else:
                        st.warning(f"Too many categories ({df[cat_col].nunique()}). Select a column with ≤15 categories.")

        # --- Auto-Visualize All ---
        with viz_tabs[6]:
            st.markdown("#### Auto-Visualize All Columns")
            st.markdown("*One-click: generates the best chart for every column in your dataset.*")

            if st.button("Generate All Visualizations", type="primary", key="auto_viz"):
                with st.spinner("Generating charts for all columns..."):

                    # Numeric columns
                    if len(numeric_cols_viz) > 0:
                        st.markdown("##### Numeric Columns — Histogram + KDE")
                        cols_per_row = 3
                        for i in range(0, len(numeric_cols_viz), cols_per_row):
                            cols = st.columns(cols_per_row)
                            for j, col_name in enumerate(numeric_cols_viz[i:i+cols_per_row]):
                                with cols[j]:
                                    fig, ax = plt.subplots(figsize=(6, 4))
                                    col_data = df[col_name].dropna()
                                    sns.histplot(col_data, kde=True, color='#2E8B57', alpha=0.6, ax=ax, bins=25)
                                    ax.axvline(col_data.mean(), color='red', linestyle='--', linewidth=1)
                                    ax.set_title(f"{col_name}\nμ={col_data.mean():.1f}, σ={col_data.std():.1f}", fontsize=10)
                                    plt.tight_layout()
                                    st.pyplot(fig)
                                    plt.close()

                    # Categorical columns
                    if len(cat_cols_viz) > 0:
                        st.markdown("##### Categorical Columns — Bar Charts")
                        cols_per_row = 3
                        for i in range(0, len(cat_cols_viz), cols_per_row):
                            cols = st.columns(cols_per_row)
                            for j, col_name in enumerate(cat_cols_viz[i:i+cols_per_row]):
                                with cols[j]:
                                    fig, ax = plt.subplots(figsize=(6, 4))
                                    vc = df[col_name].value_counts().head(10)
                                    sns.barplot(x=vc.values, y=vc.index.astype(str), palette="Set2", ax=ax)
                                    ax.set_title(f"{col_name} ({df[col_name].nunique()} unique)", fontsize=10)
                                    plt.tight_layout()
                                    st.pyplot(fig)
                                    plt.close()

                    # Correlation heatmap
                    if len(numeric_cols_viz) >= 2:
                        st.markdown("##### Correlation Heatmap")
                        fig, ax = plt.subplots(figsize=(max(8, len(numeric_cols_viz)*1), max(6, len(numeric_cols_viz)*0.8)))
                        corr = df[numeric_cols_viz].corr()
                        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
                        sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                                   mask=mask, square=True, ax=ax, linewidths=0.5)
                        ax.set_title("Correlation Matrix", fontsize=13, fontweight='bold')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()

                    st.success(f"Generated {len(numeric_cols_viz) + len(cat_cols_viz) + 1} charts!")

# ==========================================================
    # TAB 7: PDF Report Generation
    # ==========================================================
    with tab7:
        st.markdown("### 📄 Generate PDF Report")
        st.markdown("Create a professional, downloadable analytics report with all findings.")

        st.markdown("---")

        # Report options
        st.markdown("#### Report Settings")

        c1, c2 = st.columns(2)
        with c1:
            report_title = st.text_input("Report title:", value=f"Analytics Report - {st.session_state.file_name}", key="report_title")
        with c2:
            company_name = st.text_input("Company / Author name (optional):", value="", key="company_name")

        include_ai = st.checkbox("Include AI-generated executive summary", value=True, key="include_ai_summary")

        st.markdown("---")

        # Report preview
        st.markdown("#### Report Contents")

        numeric_cols_rpt = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols_rpt = df.select_dtypes(include=['object', 'category']).columns.tolist()
        total_nulls_rpt = df.isnull().sum().sum()

        contents = [
            f"Cover page with dataset info",
            f"Executive summary {'(AI-generated)' if include_ai else '(auto-generated)'}",
            f"Dataset overview ({len(df):,} rows, {len(df.columns)} columns)",
            f"Column details table",
            f"Missing value analysis ({total_nulls_rpt:,} missing values)",
            f"Descriptive statistics for {len(numeric_cols_rpt)} numeric columns",
            f"Categorical summary for {len(cat_cols_rpt)} categorical columns",
            f"Correlation analysis with notable pairs",
            f"Distribution charts (histogram + box plot) for top columns",
            f"Correlation heatmap",
            f"Categorical distribution charts",
            f"Outlier analysis (IQR method)",
            f"Data-driven recommendations"
        ]

        for item in contents:
            st.markdown(f"✅ {item}")

        st.markdown("---")

        # Generate button
        if st.button("📄 Generate PDF Report", type="primary", use_container_width=True, key="gen_pdf"):
            with st.spinner("Generating your report... This may take 30-60 seconds."):
                # Get AI summary if requested
                ai_summary = ""
                if include_ai:
                    col_types = detect_column_types(df)
                    null_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)

                    prompt = f"""Write a professional executive summary for a data analytics report. Be concise (150 words max).

Dataset: {st.session_state.file_name}
Shape: {df.shape[0]} rows, {df.shape[1]} columns
Numeric columns: {len(col_types['numeric'])}
Categorical columns: {len(col_types['categorical'])}
Missing values: {null_pct:.2f}%
Duplicates: {df.duplicated().sum()}
Columns: {list(df.columns)[:15]}

Key stats:
{df.describe().to_string()[:500]}

Write in professional report style. Include: overview, data quality, key patterns, and 2-3 actionable recommendations."""

                    ai_summary = get_ai_explanation(prompt)

                try:
                    # Generate PDF
                    pdf_bytes = bytes(generate_pdf_report(
                        df=df,
                        file_name=st.session_state.file_name,
                        ai_summary=ai_summary
                    ))

                    st.success("Report generated successfully!")

                    # Download button
                    st.download_button(
                        label="⬇️ Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"DataInsight_Report_{st.session_state.file_name.split('.')[0]}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

                    st.markdown("---")
                    st.markdown("#### Report Preview")
                    st.info("Click the download button above to save the PDF. The report includes all charts, statistics, and recommendations.")

                except Exception as e:
                    st.error(f"Report generation failed: {str(e)}")
                    st.markdown(f"```\n{str(e)}\n```")

    # ==========================================================
    # TAB 8: AI Insights
    # ==========================================================
    with tab8:
        st.markdown("### 🤖 AI-Powered Insights")
        st.markdown("Get AI explanations for your data. The AI acts as a senior data analyst.")

        insight_type = st.selectbox(
            "What would you like the AI to analyze?",
            [
                "Overall Data Summary",
                "Data Quality Assessment",
                "Key Statistics Interpretation",
                "Column Deep Dive",
                "Business Recommendations",
                "Custom Question"
            ]
        )

        if insight_type == "Column Deep Dive":
            selected_col = st.selectbox("Select column:", df.columns, key="ai_col")

        if st.button("Generate AI Insight", type="primary", use_container_width=True):
            with st.spinner("AI is analyzing your data..."):

                if insight_type == "Overall Data Summary":
                    col_types = detect_column_types(df)
                    null_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)
                    prompt = f"""Analyze this dataset and provide a comprehensive summary:
- Shape: {df.shape[0]} rows, {df.shape[1]} columns
- Column types: {len(col_types['numeric'])} numeric, {len(col_types['categorical'])} categorical, {len(col_types['datetime'])} datetime
- Missing values: {null_pct:.2f}% overall
- Duplicates: {df.duplicated().sum()}
- Columns: {list(df.columns)[:20]}
- Sample data (first 3 rows): {df.head(3).to_dict()}

Provide: 1) What this dataset likely represents, 2) Data quality assessment, 3) Key observations, 4) Suggested next steps for analysis."""

                elif insight_type == "Data Quality Assessment":
                    null_info = df.isnull().sum().to_dict()
                    null_cols = {k: v for k, v in null_info.items() if v > 0}
                    prompt = f"""Assess the data quality of this dataset:
- Total rows: {len(df)}, Total columns: {len(df.columns)}
- Columns with missing values: {null_cols}
- Duplicate rows: {df.duplicated().sum()}
- Column types: {df.dtypes.to_dict()}

Provide: 1) Overall quality score (1-10), 2) Critical issues, 3) Recommended cleaning steps in order of priority, 4) Potential impact on analysis if issues aren't fixed."""

                elif insight_type == "Key Statistics Interpretation":
                    stats = get_summary_statistics(df)
                    if len(stats) > 0:
                        prompt = f"""Interpret these statistics for a business audience:
{stats.to_string()}

For each column explain: 1) What the mean and median tell us, 2) Whether the distribution is skewed and what that means, 3) If the kurtosis suggests outliers, 4) Any red flags or interesting patterns. Use plain English."""
                    else:
                        prompt = "No numeric columns found. Explain what types of analysis can still be done with categorical data."

                elif insight_type == "Column Deep Dive":
                    col_data = df[selected_col].dropna()
                    if pd.api.types.is_numeric_dtype(col_data):
                        prompt = f"""Deep dive analysis of the column '{selected_col}':
- Type: Numeric
- Count: {len(col_data)}, Missing: {df[selected_col].isnull().sum()}
- Mean: {col_data.mean():.4f}, Median: {col_data.median():.4f}
- Std: {col_data.std():.4f}, Variance: {col_data.var():.4f}
- Min: {col_data.min()}, Max: {col_data.max()}, Range: {col_data.max() - col_data.min()}
- Skewness: {col_data.skew():.4f}, Kurtosis: {col_data.kurtosis():.4f}
- Q1: {col_data.quantile(0.25):.4f}, Q3: {col_data.quantile(0.75):.4f}

Explain: 1) Distribution shape and what it means, 2) Whether outliers are likely present, 3) What this column tells us about the data, 4) Recommended transformations if any."""
                    else:
                        vc = col_data.value_counts().head(10)
                        prompt = f"""Deep dive analysis of the column '{selected_col}':
- Type: Categorical
- Unique values: {col_data.nunique()}
- Top values: {vc.to_dict()}
- Missing: {df[selected_col].isnull().sum()}

Explain: 1) Distribution of categories, 2) Dominant vs rare categories, 3) Potential grouping or encoding suggestions, 4) What this tells us about the data."""

                elif insight_type == "Business Recommendations":
                    prompt = f"""Based on this dataset with {df.shape[0]} rows and {df.shape[1]} columns:
Columns: {list(df.columns)}
Sample data: {df.head(3).to_dict()}

Provide: 1) Top 3 business questions this data can answer, 2) Recommended analyses to run, 3) Potential actionable insights, 4) What additional data would complement this dataset."""

                elif insight_type == "Custom Question":
                    custom_q = st.text_area("Ask anything about your data:")
                    if custom_q:
                        prompt = f"""The user asks about their dataset ({df.shape[0]} rows, {df.shape[1]} columns).
Columns: {list(df.columns)}
Types: {df.dtypes.to_dict()}
Sample: {df.head(3).to_dict()}

Question: {custom_q}

Answer as a senior data analyst. Be specific and reference the actual data."""
                    else:
                        st.info("Type your question above and click Generate.")
                        st.stop()

                response = get_ai_explanation(prompt)
                st.markdown('<div class="insight-box">', unsafe_allow_html=True)
                st.markdown(response)
                st.markdown('</div>', unsafe_allow_html=True)
