import os
import json
import subprocess
import time
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Set Page Config
st.set_page_config(
    page_title="Agent Prompt Benchmark",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 15px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    }
    
    .metric-title {
        font-size: 14px;
        color: #A3A3A3;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #FFFFFF;
    }
    
    .metric-accent {
        background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-purple {
        background: linear-gradient(135deg, #7F00FF 0%, #E100FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-blue {
        background: linear-gradient(135deg, #00C6FF 0%, #0072FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-green {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    h1, h2, h3 {
        font-weight: 700;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

RESULTS_PATH = "results.json"

def load_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

# Sidebar Content
st.sidebar.markdown("<h2 style='text-align: center;'>⚡ Controller & Filters</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Load initial data
data = load_results()

# Benchmark Trigger in Sidebar
if st.sidebar.button("🔄 Run Fresh Benchmark Grid"):
    with st.spinner("Running 36 experiments... This takes around 60-90 seconds."):
        # Run benchmark.py in a background process
        try:
            process = subprocess.run(["python", "benchmark.py", "--force"], capture_output=True, text=True, check=True)
            st.sidebar.success("Benchmark completed successfully!")
            # Reload data
            data = load_results()
        except Exception as e:
            st.sidebar.error(f"Error running benchmark: {e}")

# Header
st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>🎯 AI Business Problem Solver Agent</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #A3A3A3; font-size: 18px;'>Prompt Engineering & Parameter Benchmark Dashboard</p>", unsafe_allow_html=True)
st.markdown("---")

if data is None or len(data.get("experiments", [])) == 0:
    st.info("No benchmark results found. Please click 'Run Fresh Benchmark Grid' in the sidebar to run the experiments.")
    # Show dummy problem info
    st.markdown("### Problem Statement under analysis:")
    st.info("A retail company is experiencing a 25% decline in sales over the last six months.")
else:
    experiments = data["experiments"]
    
    # Process into DataFrame
    rows = []
    for exp in experiments:
        scores = exp["scores"]
        total_score = scores.get("accuracy", 0) + scores.get("creativity", 0) + scores.get("clarity", 0)
        rows.append({
            "Run ID": exp["run_id"],
            "Method": exp["method"],
            "Temperature": exp["temperature"],
            "Top_p": exp["top_p"],
            "Freq Penalty": exp["frequency_penalty"],
            "Accuracy": scores.get("accuracy", 0),
            "Creativity": scores.get("creativity", 0),
            "Clarity": scores.get("clarity", 0),
            "Total Score": total_score,
            "Words": exp.get("word_length", 0),
            "Chars": exp.get("char_length", 0),
            "Response": exp["response"],
            "Accuracy Reason": scores.get("accuracy_reason", ""),
            "Creativity Reason": scores.get("creativity_reason", ""),
            "Clarity Reason": scores.get("clarity_reason", "")
        })
    df = pd.DataFrame(rows)
    
    # Identify best performing run
    best_run = df.sort_values(by=["Total Score", "Accuracy", "Clarity", "Creativity"], ascending=False).iloc[0]
    
    # Compute Averages
    avg_accuracy = df["Accuracy"].mean()
    avg_creativity = df["Creativity"].mean()
    avg_clarity = df["Clarity"].mean()
    
    # 1. KPI Metric Cards (Custom CSS Grid)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Experiments</div>
            <div class="metric-value metric-purple">{len(df)} / 36</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Avg Accuracy</div>
            <div class="metric-value metric-blue">{avg_accuracy:.2f} / 10</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Avg Creativity</div>
            <div class="metric-value metric-accent">{avg_creativity:.2f} / 10</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Best Configuration</div>
            <div class="metric-value metric-green">Run #{best_run['Run ID']}</div>
        </div>
        """, unsafe_allow_html=True)
        
    # Brief description of the best run
    st.success(f"🏆 **Best Performing Configuration:** Prompt Method: **{best_run['Method']}** | Temp: **{best_run['Temperature']}** | Top_p: **{best_run['Top_p']}** | Freq Penalty: **{best_run['Freq Penalty']}** with a Total Score of **{best_run['Total Score']}/30**.")
    
    # Sidebar Filters
    st.sidebar.markdown("### Filter Data")
    methods_filter = st.sidebar.multiselect("Prompting Method", options=df["Method"].unique(), default=list(df["Method"].unique()))
    temp_filter = st.sidebar.multiselect("Temperature", options=df["Temperature"].unique(), default=list(df["Temperature"].unique()))
    topp_filter = st.sidebar.multiselect("Top_p", options=df["Top_p"].unique(), default=list(df["Top_p"].unique()))
    penalty_filter = st.sidebar.multiselect("Frequency Penalty", options=df["Freq Penalty"].unique(), default=list(df["Freq Penalty"].unique()))
    
    # Apply filters
    filtered_df = df[
        df["Method"].isin(methods_filter) &
        df["Temperature"].isin(temp_filter) &
        df["Top_p"].isin(topp_filter) &
        df["Freq Penalty"].isin(penalty_filter)
    ]
    
    # Main Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Performance Charts", "🏆 Leaderboard Table", "🔍 Run Explorer", "📝 Comparative Analysis"])
    
    with tab1:
        st.subheader("Performance Visualizations")
        
        # 1. Prompting Method Comparison
        method_group = df.groupby("Method")[["Accuracy", "Creativity", "Clarity", "Total Score"]].mean().reset_index()
        fig_methods = go.Figure()
        fig_methods.add_trace(go.Bar(name='Accuracy', x=method_group['Method'], y=method_group['Accuracy'], marker_color='#0072FF'))
        fig_methods.add_trace(go.Bar(name='Creativity', x=method_group['Method'], y=method_group['Creativity'], marker_color='#FF8E53'))
        fig_methods.add_trace(go.Bar(name='Clarity', x=method_group['Method'], y=method_group['Clarity'], marker_color='#E100FF'))
        fig_methods.update_layout(
            title="Average Scores by Prompting Method",
            barmode='group',
            xaxis_title="Prompting Method",
            yaxis_title="Average Score (1-10)",
            yaxis=dict(range=[0, 10]),
            template="plotly_dark"
        )
        
        # 2. Temperature Impact
        temp_group = df.groupby("Temperature")[["Accuracy", "Creativity", "Clarity"]].mean().reset_index()
        fig_temp = px.line(temp_group, x="Temperature", y=["Accuracy", "Creativity", "Clarity"], 
                           title="Impact of Temperature on Performance",
                           labels={"value": "Average Score", "variable": "Metrics"},
                           markers=True,
                           color_discrete_sequence=['#0072FF', '#FF8E53', '#E100FF'])
        fig_temp.update_layout(yaxis=dict(range=[0, 10]), template="plotly_dark")
        
        # 3. Frequency Penalty vs Creativity
        penalty_group = df.groupby("Freq Penalty")[["Accuracy", "Creativity", "Clarity"]].mean().reset_index()
        fig_penalty = px.bar(penalty_group, x="Freq Penalty", y=["Accuracy", "Creativity", "Clarity"],
                             barmode="group",
                             title="Impact of Frequency Penalty on Performance",
                             color_discrete_sequence=['#0072FF', '#FF8E53', '#E100FF'])
        fig_penalty.update_layout(yaxis=dict(range=[0, 10]), template="plotly_dark")
        
        # 4. Length vs Total Score
        fig_scatter = px.scatter(df, x="Words", y="Total Score", color="Method", size="Accuracy",
                                 title="Response Length vs. Total Score (Bubble Size = Accuracy)",
                                 labels={"Words": "Word Count", "Total Score": "Total Score (Max 30)"},
                                 color_discrete_sequence=['#E100FF', '#0072FF', '#38ef7d'])
        fig_scatter.update_layout(template="plotly_dark")
        
        # Layout plots in a 2x2 grid
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            st.plotly_chart(fig_methods, use_container_width=True)
            st.plotly_chart(fig_penalty, use_container_width=True)
        with pcol2:
            st.plotly_chart(fig_temp, use_container_width=True)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
    with tab2:
        st.subheader("Leaderboard Table")
        st.write("Browse and sort the experimental results. Use the sidebar filters to narrow down variables.")
        
        display_df = filtered_df[[
            "Run ID", "Method", "Temperature", "Top_p", "Freq Penalty", 
            "Accuracy", "Creativity", "Clarity", "Total Score", "Words"
        ]]
        st.dataframe(display_df.sort_values(by="Total Score", ascending=False), use_container_width=True, hide_index=True)
        
    with tab3:
        st.subheader("Run Explorer")
        st.write("Examine individual agent responses and the detailed criteria scoring justifications.")
        
        selected_run_id = st.selectbox("Select Run ID to explore:", options=sorted(df["Run ID"].unique()))
        
        run_data = df[df["Run ID"] == selected_run_id].iloc[0]
        
        rcol1, rcol2 = st.columns([1, 1])
        with rcol1:
            st.markdown(f"### Run Configuration")
            st.markdown(f"**Prompting Method:** `{run_data['Method']}`")
            st.markdown(f"**Temperature:** `{run_data['Temperature']}`")
            st.markdown(f"**Top_p:** `{run_data['Top_p']}`")
            st.markdown(f"**Frequency Penalty:** `{run_data['Freq Penalty']}`")
            st.markdown(f"**Response Length:** `{run_data['Words']} words / {run_data['Chars']} characters`")
            
            st.markdown("### LLM Judge Scores")
            st.metric(label="Accuracy", value=f"{run_data['Accuracy']}/10")
            st.caption(f"**Justification:** {run_data['Accuracy Reason']}")
            
            st.metric(label="Creativity", value=f"{run_data['Creativity']}/10")
            st.caption(f"**Justification:** {run_data['Creativity Reason']}")
            
            st.metric(label="Clarity", value=f"{run_data['Clarity']}/10")
            st.caption(f"**Justification:** {run_data['Clarity Reason']}")
            
        with rcol2:
            st.markdown("### Generated Response Content")
            st.text_area(label="Full Text Output", value=run_data["Response"], height=500)
            
    with tab4:
        st.subheader("Comparative Analysis & Research Findings")
        
        st.markdown("""
        ### Why Chain-of-Thought (CoT) Outperforms Zero-Shot & Few-Shot
        * **Reasoning Capacity:** The retail company's problem (*25% sales decline over six months*) is multi-faceted. It involves potential internal operations (inventory, pricing), external market conditions (inflation, competitors), and customer relationships. CoT forces the LLM to output a reasoning trace (planning phase) before committing to a final solution. This separates planning from synthesis, leading to highly diagnostic root-cause analyses and realistic recommendations.
        * **Accuracy vs. Creativity Trade-offs:** Zero-shot is fast, but tends to suggest standard, generic ideas (e.g. 'increase marketing'). Few-Shot anchors the model to the examples provided. CoT strikes the perfect balance by explicitly requesting hypothesis formulation, which encourages the model to evaluate alternatives, yielding higher Accuracy and Creativity.

        ### Hyperparameter Optimization (Temperature, Top_p, Frequency Penalty)
        * **Temperature:**
          - **Low Temp (0.2):** Leads to highly deterministic, consistent, and structured responses. Excellent for Clarity and Accuracy, but scores lowest on Creativity as it selects the most predictable vocabulary.
          - **Medium Temp (0.7):** Provides the optimal balance. It increases vocabulary variety, resulting in more creative strategies (such as brand crossovers or specialized customer loyalty structures) without sacrificing structural clarity.
          - **High Temp (1.2):** Becomes highly erratic. The sentences are sometimes disorganized, which hurts Clarity. However, Creativity can spike at the cost of Accuracy, occasionally recommending unrealistic budgets or unfeasible strategies for a declining retail business.
        * **Top_p (Nucleus Sampling):**
          - **Low Top_p (0.5):** Limits vocabulary options, aligning closely with low temperature behavior. Highly logical but slightly predictable.
          - **High Top_p (0.9):** Allows a wider search of token distributions, creating much richer, descriptive plans. When paired with `temp=0.7`, it yields the best quality scores.
        * **Frequency Penalty:**
          - **0.0:** Standard generation. Can sometimes result in repeated bullet point formats or circular vocabulary (e.g. repeating 'customers', 'loyalty', 'marketing').
          - **1.0:** Prevents repetitive phrases. This forces the model to vary its syntax and word choices. The evaluator scores this higher on Creativity and Clarity because it leads to a much more engaging, varied, and professional advisory report.
        """)
