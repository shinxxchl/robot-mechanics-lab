"""평면 2R 역동역학. SI 단위, 반시계 방향 양수."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Arm:
    l1: float = .65
    l2: float = .48
    m1: float = 1.4
    m2: float = .9
    load: float = .7
    b1: float = .12
    b2: float = .12
    eta: float = .8
    g: float = 9.81


def dynamics(p, q, v, a):
    x, y = np.asarray(q).T
    u, w = np.asarray(v).T
    ax, ay = np.asarray(a).T
    r1, r2 = p.l1/2, p.l2/2
    i1, i2 = p.m1*p.l1**2/12, p.m2*p.l2**2/12
    coupling = p.l1*(p.m2*r2 + p.load*p.l2)
    m22 = i2 + p.m2*r2**2 + p.load*p.l2**2
    m12 = m22 + coupling*np.cos(y)
    m11 = i1 + p.m1*r1**2 + (p.m2+p.load)*p.l1**2 + m22 + 2*coupling*np.cos(y)
    h = coupling*np.sin(y)
    height1 = r1*np.sin(x)
    height2 = p.l1*np.sin(x) + r2*np.sin(x+y)
    heightp = p.l1*np.sin(x) + p.l2*np.sin(x+y)
    grav2 = p.g*(p.m2*r2+p.load*p.l2)*np.cos(x+y)
    grav1 = p.g*(p.m1*r1+(p.m2+p.load)*p.l1)*np.cos(x) + grav2
    inertia = np.stack((m11*ax+m12*ay, m12*ax+m22*ay), axis=-1)
    nonlinear = np.stack((-h*(2*u*w+w*w), h*u*u), axis=-1)
    gravity = np.stack((grav1, grav2), axis=-1)
    friction = np.asarray(v)*[p.b1, p.b2]
    return dict(M11=m11, M12=m12, M22=m22, I1=i1, I2=i2, D=coupling,
                inertia=inertia, nonlinear=nonlinear, gravity=gravity, friction=friction,
                torque=inertia+nonlinear+gravity+friction, h1=height1, h2=height2, hp=heightp,
                K=.5*(m11*u*u+2*m12*u*w+m22*w*w),
                U=p.g*(p.m1*height1+p.m2*height2+p.load*heightp))


def integral(y, t):
    return np.r_[0., np.cumsum(np.diff(t)*(y[:-1]+y[1:])/2)]


def simulate(p, start, end, duration, bend=0., n=401):
    t = np.linspace(0, duration, n)
    s = t/duration
    delta = np.deg2rad(np.asarray(end)-start)
    q0 = np.deg2rad(start)
    offset = np.deg2rad([0, bend])
    shape = s**3*(10-15*s+6*s*s)
    bump = 64*s**3*(1-s)**3
    q = q0 + shape[:, None]*delta + bump[:, None]*offset
    v = (np.outer(30*s*s*(1-s)**2, delta) +
         np.outer(192*s*s*(1-s)**2*(1-2*s), offset))/duration
    a = (np.outer(60*s*(1-s)*(1-2*s), delta) +
         np.outer(384*s*(1-s)*(1-5*s+5*s*s), offset))/duration**2
    d = dynamics(p, q, v, a)
    pw = d["torque"]*v
    positive = np.maximum(pw, 0).sum(axis=1)
    braking = np.maximum(-pw, 0).sum(axis=1)
    loss = (d["friction"]*v).sum(axis=1)
    e = d["K"]+d["U"]
    work = integral(pw.sum(axis=1), t)
    heat = integral(loss, t)
    xy1 = p.l1*np.stack((np.cos(q[:,0]), np.sin(q[:,0])), axis=-1)
    xy2 = xy1 + p.l2*np.stack((np.cos(q.sum(axis=1)), np.sin(q.sum(axis=1))), axis=-1)
    cols = dict(t_s=t, K_J=d["K"], U_J=d["U"], E_J=e, P_net_W=pw.sum(axis=1),
                P_positive_W=positive, P_braking_W=braking, P_friction_W=loss,
                P_elec_est_W=positive/p.eta, W_net_J=work, W_positive_J=integral(positive,t),
                W_braking_J=integral(braking,t), W_friction_J=heat,
                E_elec_est_J=integral(positive/p.eta,t),
                balance_error_J=work-(e-e[0]+heat))
    for j in range(2):
        k = j+1
        cols.update({f"q{k}_rad":q[:,j], f"omega{k}_rad_s":v[:,j], f"alpha{k}_rad_s2":a[:,j],
                     f"tau{k}_Nm":d["torque"][:,j], f"P{k}_W":pw[:,j],
                     f"joint{k}_x_m":[xy1,xy2][j][:,0], f"joint{k}_y_m":[xy1,xy2][j][:,1]})
    return pd.DataFrame(cols)


METRICS = {"추정 전기에너지 (J)":"E_elec_est_J", "모터 양의 일 (J)":"W_positive_J",
           "모터 순일 (J)":"W_net_J", "마찰 손실 (J)":"W_friction_J",
           "최대 절댓값 돌림힘 (N·m)":"peak_torque_Nm", "최대 속력 (rad/s)":"peak_speed_rad_s",
           "최대 운동에너지 (J)":"peak_K_J"}


def summary(df):
    result = df.iloc[-1][["E_elec_est_J","W_positive_J","W_net_J","W_friction_J"]].to_dict()
    result["peak_torque_Nm"] = df[["tau1_Nm","tau2_Nm"]].abs().max().max()
    result["peak_speed_rad_s"] = df[["omega1_rad_s","omega2_rad_s"]].abs().max().max()
    result["peak_K_J"] = df.K_J.max()
    return result


def verification(p, start, end, duration, bend):
    q = np.deg2rad([0., 0.])
    a = dynamics(p, q, [0,0], [0,0])
    expected = p.g*np.array([p.m1*p.l1/2+p.m2*(p.l1+p.l2/2)+p.load*(p.l1+p.l2),
                             p.m2*p.l2/2+p.load*p.l2])
    conservative = Arm(p.l1, p.l2, p.m1, p.m2, p.load, 0, 0, p.eta, p.g)
    ds = simulate(conservative, start, end, duration, bend, n=1601)
    q0, qf = np.deg2rad([start,end])
    dy1 = np.sin(qf[0])-np.sin(q0[0])
    dy2 = np.sin(qf.sum())-np.sin(q0.sum())
    theory = p.g*((p.m1*p.l1/2+(p.m2+p.load)*p.l1)*dy1 +
                  (p.m2*p.l2/2+p.load*p.l2)*dy2)
    return [("수평 정지 · 관절 1 (N·m)", expected[0], a["torque"][0]),
            ("수평 정지 · 관절 2 (N·m)", expected[1], a["torque"][1]),
            ("무마찰 · 시작점→끝점 순일 (J)", theory, ds.W_net_J.iloc[-1])]
