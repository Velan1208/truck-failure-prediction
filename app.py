import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Component X maintenance", layout="wide")

@st.cache_data
def load():
    return pd.read_csv("trucks.csv"), pd.read_csv("history.csv")

trucks, history = load()

# rows = actual class, columns = predicted class
BASE = np.array([[0, 7, 8, 9, 10],
                 [200, 0, 7, 8, 9],
                 [300, 200, 0, 7, 8],
                 [400, 300, 200, 0, 7],
                 [500, 400, 300, 200, 0]])

st.sidebar.header("Cost settings")
alarm = st.sidebar.slider("False or early alarm cost (x)", 0.25, 5.0, 1.0, 0.25)
missed = st.sidebar.slider("Missed or late failure cost (x)", 0.25, 5.0, 1.0, 0.25)
COST = np.triu(BASE) * alarm + np.tril(BASE) * missed

proba = trucks[[f"p{k}" for k in range(5)]].to_numpy()
trucks["predicted"] = (proba @ COST).argmin(axis=1)
trucks["failure_risk"] = 1 - proba[:, 0]
trucks["cost_of_waiting"] = proba @ COST[:, 0]

st.title("Component X maintenance planner")
st.caption("Anonymised Scania validation data. Risk estimates, not a guaranteed time to failure.")

actual = trucks.actual.to_numpy()
model_cost = COST[actual, trucks.predicted].sum()
never_cost = COST[actual, 0].sum()

a, b, c = st.columns(3)
a.metric("Trucks flagged", int((trucks.predicted > 0).sum()), f"of {len(trucks)}", delta_color="off")
b.metric("Model cost", f"{model_cost:,.0f}")
c.metric("Cost if never flagging", f"{never_cost:,.0f}")

st.subheader("Priority list")
only = st.checkbox("Show flagged trucks only", value=True)
table = trucks[trucks.predicted > 0] if only else trucks
table = table.sort_values("cost_of_waiting", ascending=False)
st.dataframe(
    table[["vehicle_id", "predicted", "failure_risk", "cost_of_waiting"]],
    hide_index=True, width="stretch",
    column_config={"failure_risk": st.column_config.NumberColumn(format="%.3f"),
                   "cost_of_waiting": st.column_config.NumberColumn(format="%.1f")})

st.subheader("Truck detail")
order = trucks.sort_values("cost_of_waiting", ascending=False).vehicle_id
vid = st.selectbox("Vehicle", order)
row = trucks[trucks.vehicle_id == vid].iloc[0]

left, right = st.columns(2)
with left:
    st.write("Probability of each class")
    st.bar_chart(pd.DataFrame(
        {"probability": [row[f"p{k}"] for k in range(5)]},
        index=["0: >48", "1: 48-24", "2: 24-12", "3: 12-6", "4: 6-0"]))
with right:
    h = history[history.vehicle_id == vid].set_index("time_step")
    sensor = st.selectbox("Reading", [c for c in h.columns if c != "vehicle_id"])
    st.line_chart(h[[sensor]])

st.subheader("Cost comparison")
costs = {"model": model_cost}
for k in range(5):
    costs[f"always {k}"] = COST[actual, k].sum()
st.bar_chart(pd.Series(costs, name="total cost"))
 
