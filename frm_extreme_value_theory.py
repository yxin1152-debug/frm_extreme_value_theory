import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import genextreme, genpareto
import io

# --- 页面配置 ---
st.set_page_config(page_title="FRM EVT Model", layout="wide")

# --- 样式设计 (高级感渐变标题) ---
st.markdown("""
    <style>
    .header-box {
        background: linear-gradient(90deg, #1e3a8a, #3b82f6);
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 25px;
    }
    .header-title {
        color: white;
        font-family: 'Arial Black', sans-serif;
        font-size: 32px;
        margin: 0;
    }
    .header-subtitle {
        color: #e0e7ff;
        font-size: 14px;
        letter-spacing: 2px;
        margin-top: 5px;
    }
    </style>
    <div class="header-box">
        <p class="header-title">FRM-市场风险(Market Risk)-极值理论(EVT)模型</p>
        <p class="header-subtitle">DEVELOPER: YANG_XIN_PM</p>
    </div>
    """, unsafe_allow_html=True)


# --- 辅助函数：生成模板 ---
def generate_template(model_type):
    if model_type == "BMM":
        df = pd.DataFrame(
            {'Date': pd.date_range(start='2023-01-01', periods=100), 'Loss': np.random.randn(100).cumsum()})
    else:
        df = pd.DataFrame({'Date': pd.date_range(start='2023-01-01', periods=100),
                           'Daily_Return_Loss': np.random.uniform(0, 0.1, 100)})

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Template')
    return output.getvalue()


# --- 侧边栏：参数输入 ---
st.sidebar.header("🛠️ 模型参数配置")
model_choice = st.sidebar.radio("选择模型类型", ["分块最大值法 (BMM)", "阈值模型 (POT)"])

if model_choice == "分块最大值法 (BMM)":
    block_size = st.sidebar.number_input("分块大小 (Block Size, e.g. 21天)", min_value=5, value=21)
    confidence_level = st.sidebar.slider("VaR 置信水平", 0.90, 0.999, 0.99)
else:
    threshold_percentile = st.sidebar.slider("分位数阈值 (Threshold %)", 0.80, 0.99, 0.95)
    confidence_level = st.sidebar.slider("VaR 置信水平", 0.90, 0.999, 0.99)

# --- 主界面：数据导入与模板下载 ---
col1, col2 = st.columns(2)
with col1:
    st.subheader("📥 数据导入")
    uploaded_file = st.file_uploader("支持 .xls, .xlsx, .csv 格式", type=["csv", "xls", "xlsx"])

with col2:
    st.subheader("📄 标准模板下载")
    template_data = generate_template("BMM" if "BMM" in model_choice else "POT")
    st.download_button(
        label=f"下载 {model_choice} 模板",
        data=template_data,
        file_name=f"{model_choice}_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

# --- 核心计算逻辑 ---
if uploaded_file:
    # 读取数据
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    data_col = df.columns[1]  # 假设第二列是数值
    data_series = df[data_col].dropna()

    if "BMM" in model_choice:
        # BMM 实现 (Generalized Extreme Value Distribution)
        blocks = [data_series[i:i + block_size].max() for i in range(0, len(data_series), block_size)]
        shape, loc, scale = genextreme.fit(blocks)

        # 计算 VaR
        p = 1 - confidence_level
        # GEV VaR Formula: $$VaR = \mu - \frac{\sigma}{\xi}[1 - (-\ln(1-p))^{-\xi}]$$
        # 此处简化直接使用ppf
        var_evt = genextreme.ppf(confidence_level, shape, loc, scale)

        st.success("✅ GEV 模型拟合完成")

        # 动态图表
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=blocks, name='Block Maxima', marker_color='#3b82f6', opacity=0.75))
        st.plotly_chart(fig, use_container_width=True)

    else:
        # POT 实现 (Generalized Pareto Distribution)
        threshold = data_series.quantile(threshold_percentile)
        excess = data_series[data_series > threshold] - threshold
        shape, loc, scale = genpareto.fit(excess)

        # POT VaR Formula: $$VaR = u + \frac{\beta}{\xi} [ (\frac{n}{N_u}(1-cl))^{-\xi} - 1 ]$$
        n = len(data_series)
        nu = len(excess)
        var_evt = threshold + (scale / shape) * (pow((n / nu) * (1 - confidence_level), -shape) - 1)

        st.success(f"✅ GPD 模型拟合完成 (阈值: {threshold:.4f})")

        # 动态图表
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=data_series, mode='lines', name='原始损益', line=dict(color='#94a3b8')))
        fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Threshold")
        st.plotly_chart(fig, use_container_width=True)

    # --- 输出指标展示 ---
    st.divider()
    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("计算所得 VaR", f"{var_evt:.4f}")
    res_col2.metric("形状参数 (Shape - ξ)", f"{shape:.4f}")
    res_col3.metric("尺度参数 (Scale - β/σ)", f"{scale:.4f}")

    # --- 结果导出 ---
    results_df = pd.DataFrame({
        '指标名称': ['模型类型', '置信水平', 'EVT_VaR', 'Shape_Parameter', 'Scale_Parameter'],
        '计算数值': [model_choice, confidence_level, var_evt, shape, scale]
    })

    st.subheader("📤 导出计算结果")
    export_format = st.selectbox("选择导出格式", [".xlsx", ".csv"])

    if export_format == ".xlsx":
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
            results_df.to_excel(writer, index=False)
        st.download_button("确认下载 .xlsx", data=buffer.getvalue(), file_name="EVT_Results.xlsx")
    else:
        st.download_button("确认下载 .csv", data=results_df.to_csv(index=False), file_name="EVT_Results.csv")

else:
    st.info("💡 请在上方上传数据文件开始分析。如果您没有数据，可以先下载左侧的模板。")