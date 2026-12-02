import math
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mechanics import Arm, METRICS, dynamics, simulate, summary, verification

st.set_page_config(page_title="Robot Mechanics Lab", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1440px; padding-top: 2.8rem;}
[data-testid="stMetric"] {border:1px solid #2a415b; border-radius:12px; background:#111e2e; padding:14px;}
h1 {letter-spacing:-.045em}
</style>""", unsafe_allow_html=True)


def csv(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def download(frame, name):
    st.download_button("CSV 다운로드", csv(frame), name+".csv", "text/csv", key=name, on_click="ignore")


def plot_settings(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=25,r=24,t=15,b=24),
                      paper_bgcolor="#111e2e", plot_bgcolor="#0b1220",
                      font_color="#d2e4ff")
    return fig


def pose_chart(df, selected, arm):
    reach = 1.12*(arm.l1+arm.l2)
    def traces(r):
        x, y = r.joint1_x_m, r.joint1_y_m
        p, h = r.joint2_x_m, r.joint2_y_m
        return [go.Scatter(x=[0,x], y=[0,y], mode="lines+markers", name="링크 1",
                           line=dict(color="#2dd4bf",width=8), marker=dict(size=11)),
                go.Scatter(x=[x,p], y=[y,h], mode="lines+markers", name="링크 2",
                           line=dict(color="#60a5fa",width=8), marker=dict(size=11)),
                go.Scatter(x=[x/2,(x+p)/2], y=[y/2,(y+h)/2], mode="markers", name="링크 무게중심",
                           marker=dict(color="#fbbf24",size=9,symbol="diamond")),
                go.Scatter(x=[p],y=[h],mode="markers",name="운반 물체",visible=arm.load>0,
                           marker=dict(color="#f472b6",size=13))]
    ids = np.unique(np.linspace(0,len(df)-1,101,dtype=int))
    fig = go.Figure(data=traces(df.iloc[selected]), frames=[
        go.Frame(name=str(i),data=traces(df.iloc[i]),traces=[0,1,2,3]) for i in ids])
    fig.add_trace(go.Scatter(x=df.joint2_x_m,y=df.joint2_y_m,mode="lines",name="말단 궤적",
                             line=dict(dash="dot",color="#9baac0")))
    fig.update_xaxes(title="x (m)", range=[-reach,reach], constrain="domain")
    fig.update_yaxes(title="높이 y (m)", range=[-reach,reach], scaleanchor="x")
    fig.update_layout(legend=dict(orientation="h",y=1.12), updatemenus=[
        dict(type="buttons",direction="right",x=0,y=0,xanchor="left",yanchor="top",buttons=[
            dict(label="▶ 처음부터 재생",method="animate",args=[[str(i) for i in ids],{
                "mode":"immediate","frame":{"duration":max(1,round(df.t_s.iloc[-1]*1000/(len(ids)-1))),
                "redraw":False},"transition":{"duration":0}}]),
            dict(label="Ⅱ 정지",method="animate",args=[[None],{"mode":"immediate",
                "frame":{"duration":0,"redraw":False},"transition":{"duration":0}}])])])
    plot_settings(fig,470)
    fig.update_layout(margin_b=76)
    return fig


def equations(p, df, i):
    r = df.iloc[i]
    q = np.array([r.q1_rad,r.q2_rad])
    w = np.array([r.omega1_rad_s,r.omega2_rad_s])
    a = np.array([r.alpha1_rad_s2,r.alpha2_rad_s2])
    d = dynamics(p,q,w,a)
    f = lambda x: f"{x:.6g}"
    st.caption(f"t = {r.t_s:.3f} s · 각도 q = ({f(q[0])}, {f(q[1])}) rad · "
               f"각속도 ω = ({f(w[0])}, {f(w[1])}) rad/s · 각가속도 α = ({f(a[0])}, {f(a[1])}) rad/s²")
    st.caption("q₁은 수평축 기준, q₂는 링크 1에 대한 상대각입니다. m은 질량, L은 길이, "
               "r은 관절에서 링크 무게중심까지의 거리, h는 기준 높이, g는 중력가속도입니다.")
    st.latex(r"r_i=L_i/2,\quad I_i=m_iL_i^2/12,\quad D=L_1(m_2r_2+m_pL_2)")
    for j,(m,l) in enumerate([(p.m1,p.l1),(p.m2,p.l2)],1):
        st.write(f"링크 {j} · r = {l:g}/2 = {l/2:g} m · I = {m:g} × {l:g}² / 12 = {f(d[f'I{j}'])} kg·m²")
    st.write(f"D = {p.l1:g} × ({p.m2:g} × {p.l2/2:g} + {p.load:g} × {p.l2:g}) = {f(d['D'])} kg·m²")
    st.latex(r"M_{22}=I_2+m_2r_2^2+m_pL_2^2,\quad M_{12}=M_{22}+D\cos q_2")
    st.latex(r"M_{11}=I_1+m_1r_1^2+(m_2+m_p)L_1^2+M_{22}+2D\cos q_2")
    st.write(f"M₂₂ = {f(d['I2'])} + {p.m2:g} × {p.l2/2:g}² + {p.load:g} × {p.l2:g}² = {f(d['M22'])}")
    st.write(f"M₁₂ = {f(d['M22'])} + {f(d['D'])} × cos({f(q[1])}) = {f(d['M12'])}")
    st.write(f"M₁₁ = {f(d['I1'])} + {p.m1:g} × {p.l1/2:g}² + ({p.m2:g} + {p.load:g}) × {p.l1:g}² + "
             f"{f(d['M22'])} + 2 × {f(d['D'])} × cos({f(q[1])}) = {f(d['M11'])} kg·m²")
    st.latex(r"\tau=M\alpha+C+G+B\omega,\quad C=D\sin q_2\,[-(2\omega_1\omega_2+\omega_2^2),\ \omega_1^2]^T")
    st.latex(r"G_2=g(m_2r_2+m_pL_2)\cos(q_1+q_2),\quad G_1=g[m_1r_1+(m_2+m_p)L_1]\cos q_1+G_2")
    st.write(f"G₂ = {p.g:g} × ({p.m2:g} × {p.l2/2:g} + {p.load:g} × {p.l2:g}) × cos({f(q.sum())}) = {f(d['gravity'][1])} N·m")
    st.write(f"G₁ = {p.g:g} × [{p.m1:g} × {p.l1/2:g} + ({p.m2:g} + {p.load:g}) × {p.l1:g}] × cos({f(q[0])}) + {f(d['gravity'][1])} = {f(d['gravity'][0])} N·m")
    st.write(f"C₁ = −{f(d['D'])} × sin({f(q[1])}) × [2 × ({f(w[0])}) × ({f(w[1])}) + ({f(w[1])})²] = {f(d['nonlinear'][0])} N·m")
    st.write(f"C₂ = {f(d['D'])} × sin({f(q[1])}) × ({f(w[0])})² = {f(d['nonlinear'][1])} N·m")
    st.caption("Mα는 각가속도에 필요한 돌림힘, C는 링크 사이 운동의 영향, G는 중력에 대응하는 돌림힘입니다. Bω는 관절 마찰을 이기는 돌림힘입니다.")
    for j,(mleft,mright,b) in enumerate([(d["M11"],d["M12"],p.b1),(d["M12"],d["M22"],p.b2)]):
        st.write(f"τ{j+1} = [{f(mleft)} × ({f(a[0])}) + {f(mright)} × ({f(a[1])})] + "
                 f"({f(d['nonlinear'][j])}) + ({f(d['gravity'][j])}) + {b:g} × ({f(w[j])}) = {f(d['torque'][j])} N·m")
    st.latex(r"K=\tfrac12(M_{11}\omega_1^2+2M_{12}\omega_1\omega_2+M_{22}\omega_2^2),\quad U=g(m_1h_1+m_2h_2+m_ph_p),\quad E=K+U")
    st.latex(r"h_1=r_1\sin q_1,\quad h_2=L_1\sin q_1+r_2\sin(q_1+q_2),\quad h_p=L_1\sin q_1+L_2\sin(q_1+q_2)")
    st.write(f"h₁ = {p.l1/2:g} × sin({f(q[0])}) = {f(d['h1'])} m")
    for name, length, h in [("h₂",p.l2/2,d["h2"]),("hₚ",p.l2,d["hp"])]:
        st.write(f"{name} = {p.l1:g} × sin({f(q[0])}) + {length:g} × sin({f(q.sum())}) = {f(h)} m")
    st.write(f"K = ½ × [{f(d['M11'])} × ({f(w[0])})² + 2 × {f(d['M12'])} × ({f(w[0])}) × ({f(w[1])}) + "
             f"{f(d['M22'])} × ({f(w[1])})²] = {f(r.K_J)} J")
    st.write(f"U = {p.g:g} × [{p.m1:g} × ({f(d['h1'])}) + {p.m2:g} × ({f(d['h2'])}) + "
             f"{p.load:g} × ({f(d['hp'])})] = {f(r.U_J)} J")
    st.write(f"E = ({f(r.K_J)}) + ({f(r.U_J)}) = {f(r.E_J)} J")
    st.latex(r"P_i=\tau_i\omega_i,\ P_{\rm net}=P_1+P_2,\ P_+=\sum_i\max(P_i,0),\ P_-=\sum_i\max(-P_i,0),\ P_f=\sum_i b_i\omega_i^2")
    for j in range(2):
        st.write(f"P{j+1} = ({f(d['torque'][j])}) × ({f(w[j])}) = {f(r[f'P{j+1}_W'])} W")
    st.write(f"P 순 = ({f(r.P1_W)}) + ({f(r.P2_W)}) = {f(r.P_net_W)} W")
    for name,sign,val in [("P 양",1,r.P_positive_W),("P 제동",-1,r.P_braking_W)]:
        st.write(f"{name} = max({f(sign*r.P1_W)}, 0) + max({f(sign*r.P2_W)}, 0) = {f(val)} W")
    st.write(f"P 마찰 = {p.b1:g} × ({f(w[0])})² + {p.b2:g} × ({f(w[1])})² = {f(r.P_friction_W)} W")
    st.latex(r"W(t_i)=\sum_{k=1}^{i}\frac{P_{k-1}+P_k}{2}\Delta t,\quad P_{\rm elec,est}=P_+/\eta,\quad E_{\rm elec,est}=W_+/\eta")
    st.caption("W는 각 일률 곡선 아래의 누적 면적입니다. η는 가정한 모터 구동 효율입니다. 제동 일은 흡수한 기계적 일의 크기입니다.")
    if i:
        prev = df.iloc[i-1]
        dt = r.t_s-prev.t_s
        for label,pcol,wcol in [("모터 순일","P_net_W","W_net_J"),("모터 양의 일","P_positive_W","W_positive_J"),
                                ("제동 일","P_braking_W","W_braking_J"),("마찰 손실","P_friction_W","W_friction_J")]:
            st.write(f"{label} = ({f(prev[wcol])}) + [({f(prev[pcol])}) + ({f(r[pcol])})] × {f(dt)} / 2 = {f(r[wcol])} J")
    else:
        st.write("시작점에서 누적한 시간 구간이 0이므로 순일, 양의 일, 제동 일, 마찰 손실은 모두 0 J입니다.")
    st.write(f"추정 전기 일률 = {f(r.P_positive_W)} / {p.eta:g} = {f(r.P_elec_est_W)} W")
    st.write(f"추정 전기에너지 = {f(r.W_positive_J)} / {p.eta:g} = {f(r.E_elec_est_J)} J")


st.title("Robot Mechanics Lab")
st.caption("2관절 로봇팔의 움직임과 에너지 · 궤적 설계 / 변인 통제 / 모델 검증")
with st.sidebar:
    st.header("실험 장치 설정")
    with st.expander("링크와 운반 물체", expanded=True):
        l1 = st.slider("링크 1 길이 (m)",.2,1.5,.65,.05)
        l2 = st.slider("링크 2 길이 (m)",.2,1.5,.48,.01)
        m1 = st.slider("링크 1 질량 (kg)",.1,5.,1.4,.1)
        m2 = st.slider("링크 2 질량 (kg)",.1,5.,.9,.1)
        load = st.slider("운반 물체 질량 (kg)",0.,5.,.7,.1)
    with st.expander("마찰과 구동 효율"):
        b1 = st.slider("관절 1 점성 마찰 (N·m·s/rad)",0.,2.,.12,.01)
        b2 = st.slider("관절 2 점성 마찰 (N·m·s/rad)",0.,2.,.12,.01)
        eta = st.slider("가정한 모터 효율",.1,1.,.8,.01)
    with st.expander("관절 각도와 속도", expanded=True):
        start = (st.slider("관절 1 시작각 (°)",-180,180,10), st.slider("관절 2 시작각 (°)",-180,180,-35))
        end = (st.slider("관절 1 끝각 (°)",-180,180,75), st.slider("관절 2 끝각 (°)",-180,180,40))
        speed = st.slider("각속도 배율",.25,3.,1.,.05)
        base_duration = st.slider("1배속 이동 시간 (s)",.5,12.,3.,.1)
        bend = st.slider("관절 2 중간 경유 보정각 (°)",-90,90,0)
        st.caption("배율이 2이면 이동 시간은 절반이고 같은 자세에서 각속도는 2배가 됩니다.")
    arm = Arm(l1,l2,m1,m2,load,b1,b2,eta)
    duration = base_duration/speed
    st.caption(f"실제 모의 이동 시간 {duration:.3g} s")

df = simulate(arm,start,end,duration,bend)
with st.sidebar:
    st.caption(f"현재 궤적의 관절 최대 속력 {summary(df)['peak_speed_rad_s']:.3g} rad/s")

tab_pose, tab_graph, tab_path, tab_exp, tab_check = st.tabs(
    ["시뮬레이션", "시간별 그래프", "경로 최적화", "변인 통제 실험", "검증과 모델 한계"])

with tab_pose:
    st.subheader("운동 시뮬레이션")
    st.caption("재생은 로봇팔 그림을 움직입니다. 계산 시점을 옮기면 그림과 아래 수치가 해당 시간에 맞춰 갱신됩니다.")
    i = st.slider("계산 시점 · 0~400번째 표본",0,len(df)-1,len(df)//2)
    r = df.iloc[i]
    cols = st.columns(4)
    for col,(label,value,unit) in zip(cols,[("시각",r.t_s,"s"),("관절 1 돌림힘",r.tau1_Nm,"N·m"),
                                       ("관절 2 돌림힘",r.tau2_Nm,"N·m"),("역학적 에너지",r.E_J,"J")]):
        col.metric(label,f"{value:.3f} {unit}")
    st.plotly_chart(pose_chart(df,i,arm),width="stretch", key="pose")
    cols = st.columns(3)
    cols[0].metric("모터 순일",f"{r.W_net_J:.3f} J")
    cols[1].metric("모터 양의 일",f"{r.W_positive_J:.3f} J")
    cols[2].metric("추정 전기에너지",f"{r.E_elec_est_J:.3f} J")
    with st.expander("선택 시점의 공식과 실제 대입 과정",expanded=True):
        equations(arm,df,i)

with tab_graph:
    st.subheader("시간에 따른 물리량")
    groups = {
        "에너지 (J)":{"K_J":"운동","U_J":"위치","E_J":"역학"},
        "돌림힘 (N·m)":{"tau1_Nm":"관절 1","tau2_Nm":"관절 2"},
        "일률 (W)":{"P1_W":"관절 1","P2_W":"관절 2","P_net_W":"순 일률","P_elec_est_W":"추정 전기 일률","P_friction_W":"마찰 손실"},
        "누적 일과 전기에너지 (J)":{"W_net_J":"모터 순일","W_positive_J":"모터 양의 일","W_braking_J":"제동 일",
                                "W_friction_J":"마찰 손실","E_elec_est_J":"추정 전기에너지"},
        "각속도 (rad/s)":{"omega1_rad_s":"관절 1","omega2_rad_s":"관절 2"}}
    group = st.selectbox("표시 물리량", list(groups))
    fig = go.Figure()
    for field,label in groups[group].items():
        fig.add_scatter(x=df.t_s,y=df[field],mode="lines",name=label)
    fig.update_layout(xaxis_title="시간 (s)",yaxis_title=group)
    st.plotly_chart(plot_settings(fig),width="stretch", key="timeseries")
    st.caption("표본별 공식과 대입 과정은 시뮬레이션 탭에서 계산 시점을 선택해 확인할 수 있습니다.")
    meta = dict(asdict(arm), start1_deg=start[0],start2_deg=start[1],end1_deg=end[0],end2_deg=end[1],
                duration_s=duration,bend_deg=bend,speed_multiplier=speed,base_duration_s=base_duration)
    download(df.assign(**meta),"robot_timeseries")


def metric_rule(key, value, data):
    last = data.iloc[-1]
    if key == "E_elec_est_J":
        st.write(f"최종 추정 전기에너지 = 최종 모터 양의 일 / 효율 = {last.W_positive_J:.6g} / {last.W_positive_J/value:.6g} = {value:.6g} J"
                 if value else "모터의 양의 일이 0 J이므로 추정 전기에너지는 0 J입니다.")
    elif key.startswith("peak_"):
        fields = {"peak_torque_Nm":["tau1_Nm","tau2_Nm"],
                  "peak_speed_rad_s":["omega1_rad_s","omega2_rad_s"],"peak_K_J":["K_J"]}[key]
        values = data[fields].abs().to_numpy()
        row,col = np.unravel_index(values.argmax(),values.shape)
        st.write(f"전 구간 최대 절댓값 = |{data[fields[col]].iloc[row]:.6g}| = {value:.6g}, "
                 f"t = {data.t_s.iloc[row]:.6g} s · {fields[col]}")
    else:
        field = {"W_net_J":"P_net_W","W_positive_J":"P_positive_W","W_friction_J":"P_friction_W"}[key]
        prev = data.iloc[-2]
        st.write(f"최종 일 = 직전 누적값 + 마지막 구간의 평균 일률 × 시간 간격 = {prev[key]:.6g} + "
                 f"[({prev[field]:.6g}) + ({last[field]:.6g})] × {last.t_s-prev.t_s:.6g}/2 = {value:.6g} J")


with tab_path:
    st.subheader("경로별 에너지 비교")
    st.caption("모든 후보의 시작·끝 관절각, 이동 시간, 시작·끝 각속도와 장치 설정이 같습니다. 관절 2의 중간 경유각만 바뀝니다.")
    left,right,third = st.columns(3)
    bounds = left.slider("탐색할 경유 보정각 (°)",-90,90,(-60,60),5)
    count = right.slider("탐색 후보 수",3,61,25,2)
    limit = third.number_input("관절 최대 돌림힘 제한 (N·m)",min_value=0.,value=0.,step=1.,
                               help="0이면 제한을 적용하지 않습니다.")
    angles = np.unique(np.r_[np.linspace(*bounds,count),bend])
    paths = [simulate(arm,start,end,duration,b) for b in angles]
    candidates = pd.DataFrame([dict(bend_deg=b,**summary(path)) for b,path in zip(angles,paths)])
    candidates["feasible"] = (candidates.peak_torque_Nm <= limit) if limit else True
    feasible = candidates[candidates.feasible]
    current = candidates[candidates.bend_deg==bend].iloc[0]
    examples = [(float(bend),"현재")]
    if len(feasible):
        best = feasible.loc[feasible.E_elec_est_J.idxmin()]
        reduction = current.E_elec_est_J-best.E_elec_est_J
        st.success(f"후보 중 최소 · 보정각 {best.bend_deg:.2f}° · 추정 전기에너지 {best.E_elec_est_J:.4f} J")
        if current.E_elec_est_J > 0:
            st.write(f"현재 대비 절감률 = ({current.E_elec_est_J:.6g} − {best.E_elec_est_J:.6g}) / "
                     f"{current.E_elec_est_J:.6g} × 100 = {100*reduction/current.E_elec_est_J:.3f}%")
        examples.append((best.bend_deg,"최소 에너지"))
    else:
        st.warning("돌림힘 제한을 만족하는 후보가 없습니다.")
    examples += [(float(bounds[0]),"탐색 하한"),(float(bounds[1]),"탐색 상한")]
    fig = go.Figure()
    for b in dict(examples):
        path = paths[int(np.searchsorted(angles,b))]
        fig.add_scatter(x=path.joint2_x_m,y=path.joint2_y_m,mode="lines",name=f"{dict(examples)[b]} {b:g}°")
    fig.update_layout(xaxis_title="말단 x (m)",yaxis_title="말단 y (m)")
    fig.update_yaxes(scaleanchor="x")
    st.plotly_chart(plot_settings(fig),width="stretch", key="paths")
    st.caption("최적값은 지정한 후보와 401개 시간 표본에 대한 결과입니다. 최대 돌림힘 제한도 표본값에 적용합니다.")
    st.dataframe(candidates.rename(columns={v:k for k,v in METRICS.items()} |
                                     {"bend_deg":"경유 보정각 (°)","feasible":"제한 충족"}),hide_index=True)
    selected_bend = st.selectbox("대입값을 확인할 후보 (°)",angles.tolist(),format_func=lambda x:f"{x:.3g}")
    path_index = int(np.searchsorted(angles,selected_bend))
    with st.expander("선택 후보의 결과 계산"):
        for label,key in METRICS.items():
            st.markdown(f"**{label}**")
            metric_rule(key,candidates.iloc[path_index][key],paths[path_index])
    download(candidates.assign(**{k:v for k,v in meta.items() if k!="bend_deg"}, torque_limit_Nm=limit),"path_comparison")

with tab_exp:
    st.subheader("변인 통제 실험")
    hypothesis = st.text_area("가설", placeholder="예) 운반 물체의 질량이 증가하면 같은 각도로 들어 올리는 데 필요한 모터의 양의 일이 증가할 것이다.")
    independent = {
        "운반 물체 질량 (kg)":("load",0.,5.), "링크 1 질량 (kg)":("m1",.1,5.),
        "링크 2 질량 (kg)":("m2",.1,5.), "링크 1 길이 (m)":("l1",.2,1.5),
        "링크 2 길이 (m)":("l2",.2,1.5), "관절 1 점성 마찰 (N·m·s/rad)":("b1",0.,2.),
        "관절 2 점성 마찰 (N·m·s/rad)":("b2",0.,2.), "각속도 배율":("speed_multiplier",.25,3.),
        "관절 1 끝각 (°)":("end1_deg",-180.,180.), "관절 2 끝각 (°)":("end2_deg",-180.,180.),
        "중간 경유 보정각 (°)":("bend_deg",-90.,90.)}
    left,right = st.columns(2)
    var = left.selectbox("독립변인",list(independent))
    outcome = right.selectbox("종속변인",list(METRICS))
    key,lo,hi = independent[var]
    metric = METRICS[outcome]
    low,high = st.slider("독립변인의 실험 범위",(lo),(hi),(lo,hi),key=f"range_{key}")
    levels = left.slider("실험 수준 수",2,25,6)
    repeats = right.slider("수준별 반복 수",1,10,3)
    st.caption("독립변인 외의 입력은 왼쪽 설정에서 지정합니다. 속도 배율을 바꾸면 이동 시간도 함께 변합니다. 결정론적 모델이므로 같은 조건을 반복한 값은 같습니다.")
    control_labels = dict(l1="링크 1 길이 (m)",l2="링크 2 길이 (m)",m1="링크 1 질량 (kg)",m2="링크 2 질량 (kg)",
                          load="운반 질량 (kg)",b1="관절 1 점성 마찰",b2="관절 2 점성 마찰",eta="효율",
                          g="중력가속도 (m/s²)",start1_deg="관절 1 시작각 (°)",start2_deg="관절 2 시작각 (°)",
                          end1_deg="관절 1 끝각 (°)",end2_deg="관절 2 끝각 (°)",duration_s="이동 시간 (s)",
                          bend_deg="경유 보정각 (°)",speed_multiplier="각속도 배율",base_duration_s="1배속 이동 시간 (s)")
    controlled = {k:v for k,v in meta.items() if k!=key and (key!="speed_multiplier" or k!="duration_s")}
    with st.expander("이번 실험에서 고정한 변인",expanded=True):
        st.dataframe(pd.DataFrame([(control_labels[k],v) for k,v in controlled.items()],columns=["통제변인","설정값"]),hide_index=True)
    notes = st.text_area("결과 해석",placeholder="가설을 지지하는 구간과 그 근거를 수치로 기록하세요.")
    if low == high:
        st.warning("두 개 이상의 실험 수준을 만들려면 범위의 양 끝을 다르게 설정하세요.")
    else:
        records, exp_paths = [], []
        for x in np.linspace(low,high,levels):
            params = meta | {key:x}
            params["duration_s"] = params["base_duration_s"]/params["speed_multiplier"]
            model = replace(arm,**{k:params[k] for k in asdict(arm)})
            data = simulate(model,start,(params["end1_deg"],params["end2_deg"]),params["duration_s"],params["bend_deg"])
            exp_paths.append(data)
            results = summary(data)
            for trial in range(1,repeats+1):
                records.append(dict(level=x,trial=trial,**params,**results,hypothesis=hypothesis,analysis=notes,
                                    independent=var,dependent=outcome))
        runs = pd.DataFrame(records)
        means = runs.groupby("level")[metric].agg(["mean","min","max"]).reset_index()
        fig = go.Figure(go.Scatter(x=means.level,y=means["mean"],mode="lines+markers",name="반복 평균"))
        fig.update_layout(xaxis_title=var,yaxis_title=outcome)
        st.plotly_chart(plot_settings(fig),width="stretch",key="experiment")
        st.dataframe(means.rename(columns={"level":var,"mean":"평균","min":"최솟값","max":"최댓값"}),hide_index=True)
        selected_level = st.selectbox("계산을 확인할 실험 수준",range(levels),format_func=lambda j:f"{means.level.iloc[j]:.5g}")
        chosen = means.iloc[selected_level]
        with st.expander("선택 수준의 평균과 종속변인 계산"):
            st.write(f"반복 평균 = {chosen['mean']*repeats:.6g} / {repeats} = {chosen['mean']:.6g}")
            metric_rule(metric,chosen["mean"],exp_paths[selected_level])
        st.write(f"범위 양 끝의 결과 차이 = ({means['mean'].iloc[-1]:.6g}) − ({means['mean'].iloc[0]:.6g}) = "
                 f"{means['mean'].iloc[-1]-means['mean'].iloc[0]:.6g}")
        download(runs,"controlled_experiment")

with tab_check:
    st.subheader("이론값과 시뮬레이션 비교")
    check = pd.DataFrame(verification(arm,start,end,duration,bend),columns=["검증 조건","이론값","시뮬레이션"])
    check["절대오차"] = (check["시뮬레이션"]-check["이론값"]).abs()
    check["상대오차 (%)"] = 100*check["절대오차"]/check["이론값"].abs().where(check["이론값"].abs()>1e-9)
    st.dataframe(check,hide_index=True)
    st.latex(r"\tau_{1,0}=g[m_1r_1+m_2(L_1+r_2)+m_p(L_1+L_2)],\quad \tau_{2,0}=g(m_2r_2+m_pL_2)")
    st.write(f"관절 1 = {arm.g:g} × [{m1:g} × {l1/2:g} + {m2:g} × ({l1:g}+{l2/2:g}) + {load:g} × ({l1:g}+{l2:g})] = {check['이론값'].iloc[0]:.6g} N·m")
    st.write(f"관절 2 = {arm.g:g} × ({m2:g} × {l2/2:g} + {load:g} × {l2:g}) = {check['이론값'].iloc[1]:.6g} N·m")
    st.latex(r"W_{\mathrm{net,frictionless}}=\Delta K+\Delta U=U_f-U_0")
    st.write(f"양 끝 각속도가 0이므로 무마찰 순일 = ({df.U_J.iloc[-1]:.6g}) − ({df.U_J.iloc[0]:.6g}) = {check['이론값'].iloc[2]:.6g} J")
    st.latex(r"e_{\mathrm{abs}}=|x_\mathrm{sim}-x_\mathrm{theory}|,\qquad e_{\mathrm{rel}}=100e_\mathrm{abs}/|x_\mathrm{theory}|")
    for name,expected,actual,err,rel in check.itertuples(index=False,name=None):
        rel_text = f" · 상대오차 = 100 × {err:.6g} / |{expected:.6g}| = {rel:.6g}%" if math.isfinite(rel) else " · 상대오차 미정(기준값이 0에 가까움)"
        st.write(f"{name} · 절대오차 = |({actual:.10g}) − ({expected:.10g})| = {err:.6g}{rel_text}")
    st.subheader("시간 간격에 따른 에너지 수지 오차")
    st.latex(r"\epsilon(t)=W_{\rm net}(t)-[E(t)-E(0)+W_f(t)]")
    rows = []
    for n in (51,101,201,401,801,1601):
        test = simulate(arm,start,end,duration,bend,n)
        rows.append((n,duration/(n-1),test.balance_error_J.abs().max()))
    st.dataframe(pd.DataFrame(rows,columns=["표본 수","시간 간격 (s)","최대 |ε| (J)"]),hide_index=True)
    j = df.balance_error_J.abs().idxmax()
    r = df.iloc[j]
    st.write(f"401표본에서 최대 오차의 시각 {r.t_s:.6g} s · ε = {r.W_net_J:.9g} − "
             f"[({r.E_J:.9g}) − ({df.E_J.iloc[0]:.9g}) + {r.W_friction_J:.9g}] = {r.balance_error_J:.6g} J")
    download(check,"theory_verification")
    st.subheader("물리적 가정과 해석 범위")
    st.latex(r"s=t/T,\quad q=q_0+(q_f-q_0)(10s^3-15s^4+6s^5)+[0,\delta]^T64s^3(1-s)^3")
    st.write(f"T = {base_duration:g} / {speed:g} = {duration:.6g} s · "
             f"경유 보정각 δ = {bend:g}° × π/180 = {np.deg2rad(bend):.6g} rad")
    st.caption("s는 전체 이동 시간 중 경과한 비율입니다. q₀와 q_f는 시작 및 끝 관절각입니다. q를 시간으로 한 번 미분하면 각속도, 두 번 미분하면 각가속도가 됩니다.")
    st.markdown("""
- 두 링크를 수직 평면에서 움직이는 균일한 강체 막대로, 운반 물체를 말단의 점질량으로 가정합니다. 높이 기준은 고정축이며 중력가속도는 9.81 m/s²입니다.
- 시작과 끝에서 각속도와 각가속도가 0인 궤적을 먼저 만든 다음 역동역학으로 필요한 돌림힘을 구합니다. 관절 유격, 충돌, 장애물, 탄성, 모터 회전자 관성은 포함하지 않습니다.
- 마찰은 속도에 비례하는 점성 마찰입니다. 정지 마찰과 기어 손실은 생략합니다.
- 모터 순일은 부호가 있는 기계적 일입니다. 모터 양의 일은 각 관절이 공급한 양의 기계적 일의 합입니다. 추정 전기에너지는 양의 일을 고정 효율로 나눈 값이며 회생제동, 정지 유지 전력, 제어기 소비를 포함하지 않습니다. 실제 전기 소비는 실물에서 전압과 전류의 곱을 시간에 따라 적분해 구합니다.
- 검증 탭은 이상화한 모델 내부의 이론 일치도와 수치적분 오차를 보여줍니다. 실물 데이터가 있어야 실제 로봇에 대한 예측 오차를 평가할 수 있습니다.
""")
