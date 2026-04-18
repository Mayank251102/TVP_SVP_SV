import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.linalg import inv
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.graph_objects as go
from tqdm import tqdm
import pickle
import os
import warnings

warnings.filterwarnings('ignore')

# we are saving figs in a folder
os.makedirs("figures", exist_ok=True)

# PART 1: CUSTOM FUNCTIONS

def makelag(y, nlag):
    nr, nc = y.shape
    y1 = y[:(nr - nlag), :]
    ylag = np.vstack([np.zeros((nlag, nc)), y1])
    return ylag


def wish(h, n):
    m = h.shape[0]
    L = np.linalg.cholesky(h)
    A = L @ np.random.normal(0, 1, size=(m, n))
    A = A @ A.T
    return A


def ts_prior(rawdat, tau, p, plag):
    yt = rawdat[plag:tau + plag, :].T
    m = p + (plag * (p ** 2))

    Zt_list = []
    for i in range(plag, tau + plag):
        ztemp = np.eye(p)
        for j in range(1, plag + 1):
            xlag = rawdat[i - j, :p]
            xtemp = np.zeros((p, p ** 2))
            for jj in range(p):
                xtemp[jj, (jj * p):((jj + 1) * p)] = xlag
            ztemp = np.hstack([ztemp, xtemp])
        Zt_list.append(ztemp)

    Zt = np.vstack(Zt_list)
    vbar = np.zeros((m, m))
    xhy = np.zeros((m, 1))

    for i in range(tau):
        zhat1 = Zt[(i * p):((i + 1) * p), :]
        vbar += zhat1.T @ zhat1
        xhy += zhat1.T @ yt[:, i].reshape(-1, 1)

    vbar = inv(vbar)
    aols = vbar @ xhy

    sse2 = np.zeros((p, p))
    for i in range(tau):
        zhat1 = Zt[(i * p):((i + 1) * p), :]
        resid = yt[:, i].reshape(-1, 1) - (zhat1 @ aols)
        sse2 += resid @ resid.T

    hbar = sse2 / tau

    vbar = np.zeros((m, m))
    for i in range(tau):
        zhat1 = Zt[(i * p):((i + 1) * p), :]
        vbar += zhat1.T @ inv(hbar) @ zhat1
    vbar = inv(vbar)

    achol = np.linalg.cholesky(hbar)
    ssig = np.zeros((p, p))
    for i in range(p):
        ssig[i, i] = achol[i, i]
        for j in range(p):
            achol[j, i] = achol[j, i] / ssig[i, i]
    achol = inv(achol)

    numa = int(p * (p - 1) / 2)
    a0 = np.zeros((numa, 1))
    ic = 0
    for i in range(1, p):
        for j in range(i):
            a0[ic, 0] = achol[i, j]
            ic += 1

    ssig1 = np.zeros((p, 1))
    for i in range(p):
        ssig1[i, 0] = np.log(ssig[i, i] ** 2)

    hbar1 = inv(tau * hbar)
    a02mo = np.zeros((numa, numa))
    a0mean = np.zeros((numa, 1))

    for irep in range(4000):
        hdraw = wish(hbar1, tau)
        hdraw = inv(hdraw)
        achol = np.linalg.cholesky(hdraw)
        ssig = np.zeros((p, p))
        for i in range(p):
            ssig[i, i] = achol[i, i]
            for j in range(p):
                achol[j, i] = achol[j, i] / ssig[i, i]
        achol = inv(achol)
        a0draw = np.zeros((numa, 1))
        ic = 0
        for i in range(1, p):
            for j in range(i):
                a0draw[ic, 0] = achol[i, j]
                ic += 1
        a02mo += a0draw @ a0draw.T
        a0mean += a0draw

    a02mo /= 4000
    a0mean /= 4000
    a02mo = a02mo - a0mean @ a0mean.T

    return {'B_OLS': aols, 'VB_OLS': vbar, 'A_OLS': a0,
            'sigma_OLS': ssig1, 'VA_OLS': a02mo}


def carter_kohn(y, Z, Ht, Qt, m, p, t, B0, V0):
    bp = B0.copy()
    Vp = V0.copy()
    bt = np.zeros((t, m))
    Vt = np.zeros((m ** 2, t))
    R = np.zeros((p, p))
    H = np.zeros((p, m))

    for i in range(t):
        R[:p, :] = Ht[(i * p):((i + 1) * p), :]
        H[:p, :] = Z[(i * p):((i + 1) * p), :]
        cfe = y[:, i].reshape(-1, 1) - H @ bp
        f = H @ Vp @ H.T + R
        inv_f = inv(f)
        btt = bp + Vp @ H.T @ inv_f @ cfe
        Vtt = Vp - Vp @ H.T @ inv_f @ H @ Vp
        if i < t - 1:
            bp = btt
            Vp = Vtt + Qt
        bt[i, :] = btt.flatten()
        Vt[:, i] = Vtt.flatten()

    bdraw = np.zeros((t, m))
    bdraw[t - 1, :] = np.random.multivariate_normal(bt[t - 1, :], Vtt.reshape(m, m))

    for i in range(1, t):
        bf = bdraw[t - i, :].reshape(-1, 1)
        btt = bt[t - i - 1, :].reshape(-1, 1)
        Vtt = Vt[:, t - i - 1].reshape((m, m))
        f = Vtt + Qt
        inv_f = inv(f)
        cfe = bf - btt
        bmean = btt + Vtt @ inv_f @ cfe
        bvar = Vtt - Vtt @ inv_f @ Vtt
        bdraw[t - i - 1, :] = np.random.multivariate_normal(bmean.flatten(), bvar)

    return bdraw.T


def carter_kohn2(y, Z, Ht, Qt, m, p, t, B0, V0, kdraw):
    bp = B0.copy()
    Vp = V0.copy()
    bt = np.zeros((t, m))
    Vt = np.zeros((m ** 2, t))
    H = np.zeros((p, m))

    for i in range(t):
        H[:p, :] = Z[(i * p):((i + 1) * p), :]
        cfe = y[:, i].reshape(-1, 1) - H @ bp
        f = H @ Vp @ H.T + Ht[:, :, i]
        inv_f = H.T / f
        btt = bp + Vp @ inv_f @ cfe
        Vtt = Vp - Vp @ inv_f @ H @ Vp
        if i < t - 1:
            bp = btt
            Vp = Vtt + kdraw[i, 0] * Qt
        bt[i, :] = btt.T
        Vt[:, i] = Vtt.flatten()

    bdraw = np.zeros((t, m))
    bdraw[t - 1, :] = np.random.multivariate_normal(btt.flatten(), Vtt.reshape(m, m))

    for i in range(1, t):
        bf = bdraw[t - i, :].reshape(-1, 1)
        btt = bt[t - i - 1, :].reshape(-1, 1)
        Vtt = Vt[:, t - i - 1].reshape((m, m))
        f = Vtt + kdraw[t - i - 1, 0] * Qt
        inv_f = Vtt / f
        cfe = bf - btt
        bmean = btt + inv_f @ cfe
        bvar = Vtt - inv_f @ Vtt
        bdraw[t - i - 1, :] = np.random.multivariate_normal(bmean.flatten(), bvar)

    return bdraw.T



def rep_row(x, n):
    return np.tile(x, (n, 1))


def rep_col(x, n):
    return np.repeat(x.reshape(-1, 1), n, axis=1)


def SVRW2(Ystar, h, sig, sigma_prmean, sigma_prvar, TVP_Sigma):
    T = len(h)
    pi  = np.array([0.0073, .10556, .00002, .04395, .34001, .24566, .2575])
    mi  = np.array([-10.12999, -3.97281, -8.56686, 2.77786, .61942, 1.79518, -1.08819]) - 1.2704
    sigi = np.array([5.79596, 2.61369, 5.17950, .16735, .64009, .34023, 1.26261])
    sqrtsigi = np.sqrt(sigi)

    temprand = np.random.uniform(size=(T, 1))
    q = rep_row(pi, T) * stats.norm.pdf(
        rep_col(Ystar, 7),
        rep_col(h, 7) + rep_row(mi, T),
        rep_row(sqrtsigi, T))
    q = q / rep_col(np.sum(q, axis=1), 7)
    S = 7 - np.sum(1 * (rep_col(temprand, 7) < np.cumsum(q, axis=1)), axis=1) + 1

    vart = np.zeros((1, 1, T))
    yss1 = np.zeros((T, 1))
    for i in range(T):
        imix = int(S[i]) - 1
        vart[0, 0, i] = sigi[imix]
        yss1[i, 0] = Ystar[i, 0] - mi[imix]

    h_out = carter_kohn2(yss1.T, np.ones((T, 1)), vart, sig, 1, 1, T,
                         sigma_prmean, sigma_prvar,
                         kdraw=(TVP_Sigma * np.ones((T, 1))))
    return h_out



def corrvc(vc):
    if np.iscomplexobj(vc):
        return None
    std = np.sqrt(np.diag(vc)).reshape(-1, 1)
    return vc / (std @ std.T)


def read_list(file_name):
    with open(file_name, "rb") as f:
        return pickle.load(f)



def results_figures(var_i_s, var_i_r, np_var, fsi_data):
    os.makedirs("figures", exist_ok=True)

    var_i_s_0 = var_i_s - 1
    var_i_r_0 = var_i_r - 1

    # ─────────────────────────────────────────────
    # Helper: read matrix
    # ─────────────────────────────────────────────
    def read_data_matrix(file_name, var_s, var_r, np_v):
        read_llo = read_list(file_name)

        col_nm = read_llo[0].shape[1]
        row_nm = read_llo[0].shape[0]
        N_sim  = len(read_llo)

        select_col = list(range(var_s, col_nm, np_v))
        select_row = list(range(var_r, row_nm, np_v))

        irfmcmc_by_time = []
        for j in select_row:
            irf_sim = np.zeros((N_sim, len(select_col)))
            for i in range(N_sim):
                irf_sim[i, :] = read_llo[i][j, select_col]
            irfmcmc_by_time.append(irf_sim)

        return irfmcmc_by_time

    # ─────────────────────────────────────────────
    # Quantile calculation
    # ─────────────────────────────────────────────
    def calculate_imp_res_quantile(np_v, var_r, var_s, qntl):
        file_names = [f"irfmcmc{i}.pkl" for i in range(1, 11)]

        dd_list = []
        for fname in file_names:
            dm = read_data_matrix(fname, var_s, var_r, np_v)
            if dm is not None:
                dd_list.append(dm)

        if not dd_list:
            print("No data files found — using zero fallback.")
            return np.zeros((212, 21))

        t = len(dd_list[0])
        imp_res = np.zeros((t, 21))

        for i in range(t):
            draws = np.vstack([dl[i] for dl in dd_list])
            imp_res[i, :] = np.quantile(draws, q=qntl, axis=0)

        return imp_res

    # ─────────────────────────────────────────────
    # Column summation
    # ─────────────────────────────────────────────
    def calculate_cols(df, num_cols):
        return df.iloc[:, 1:2 + num_cols].sum(axis=1)

    # ─────────────────────────────────────────────
    # Compute quantiles
    # ─────────────────────────────────────────────
    dd16 = pd.DataFrame(calculate_imp_res_quantile(np_var, var_i_r_0, var_i_s_0, 0.16))
    dd50 = pd.DataFrame(calculate_imp_res_quantile(np_var, var_i_r_0, var_i_s_0, 0.50))
    dd84 = pd.DataFrame(calculate_imp_res_quantile(np_var, var_i_r_0, var_i_s_0, 0.84))

    # Time index
    Time  = pd.date_range(start="2004-07-01", end="2022-02-01", freq='MS')
    y_lab = Time.strftime('%b-%y')

    dd16.insert(0, "period", y_lab)
    dd50.insert(0, "period", y_lab)
    dd84.insert(0, "period", y_lab)

    # Labels
    lookup_s = ["oil supply", "oil demand", "risk-related", "FSI"]
    lookup_r = ["oil prices", "RXOI", "VIX", "FSI"]

    S = lookup_s[var_i_s_0]
    R = lookup_r[var_i_r_0]

    # Aggregated data
    df4  = pd.DataFrame({"period": Time,
                         "L": calculate_cols(dd16, 4),
                         "M": calculate_cols(dd50, 4),
                         "U": calculate_cols(dd84, 4)})

    df8  = pd.DataFrame({"period": Time,
                         "L": calculate_cols(dd16, 8),
                         "M": calculate_cols(dd50, 8),
                         "U": calculate_cols(dd84, 8)})

    df12 = pd.DataFrame({"period": Time,
                         "L": calculate_cols(dd16, 12),
                         "M": calculate_cols(dd50, 12),
                         "U": calculate_cols(dd84, 12)})

    # ─────────────────────────────────────────────
    # Styling
    # ─────────────────────────────────────────────
    def _style_ax(ax, title):
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title(title, fontsize=14)
        ax.xaxis.set_major_locator(mdates.YearLocator(3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b-%Y'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # ─────────────────────────────────────────────
    # Figure 1
    # ─────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    fig.suptitle(f"Accumulated IRF of {R} to {S} shocks", fontsize=16)

    for ax, df, lbl in zip(axes, [df4, df8, df12], ["(a)", "(b)", "(c)"]):
        ax.plot(df['period'], df['M'], color='black')
        ax.fill_between(df['period'], df['L'], df['U'], color='gray', alpha=0.3)
        _style_ax(ax, lbl)

    plt.tight_layout()

    fig_name = f"figures/irf_{S.replace(' ','_')}_{R.replace(' ','_')}_panel.png"
    fig.savefig(fig_name, dpi=150)
    plt.close(fig)

    print("Saved:", fig_name)

    # ─────────────────────────────────────────────
    # Figure 2
    # ─────────────────────────────────────────────
    target_periods = ["Aug-04", "Feb-09", "Jul-16", "Dec-21"]
    dd_fig2 = dd50[dd50['period'].isin(target_periods)]

    if not dd_fig2.empty:

        dd_vals = np.cumsum(dd_fig2.drop(columns=['period']).values, axis=1)
        df_fig2 = pd.DataFrame(dd_vals.T, columns=dd_fig2['period'])
        df_fig2.insert(0, "Periods", range(21))

        fig2, ax2 = plt.subplots(figsize=(10, 5))

        for col in df_fig2.columns[1:]:
            ax2.plot(df_fig2["Periods"], df_fig2[col], label=col)

        ax2.set_title(f"IRF at selected periods ({R} ← {S})")
        ax2.legend()

        fig2_name = f"figures/irf_{S.replace(' ','_')}_{R.replace(' ','_')}_periods.png"
        fig2.savefig(fig2_name, dpi=150)
        plt.close(fig2)

        print("Saved:", fig2_name)

    else:
        print("Figure 2 skipped (no matching periods)")

    # ─────────────────────────────────────────────
    # Figure 3 (Plotly)
    # ─────────────────────────────────────────────
    IRF = dd50.drop(columns=['period']).values.astype(float)

    fig3 = go.Figure(data=[go.Surface(z=IRF)])

    fig3.update_layout(
        title=f"Median IRF ({R} ← {S})",
        scene=dict(
            xaxis_title="Horizon",
            yaxis_title="Time",
            zaxis_title="IRF"
        )
    )

    html_name = f"figures/irf_{S.replace(' ','_')}_{R.replace(' ','_')}_3d.html"
    fig3.write_html(html_name)

    print("Saved:", html_name)

    # Optional PNG
    png_name = html_name.replace(".html", ".png")
        fig3.write_image(png_name)
        print("Saved:", png_name)


def create_graph2(FSIdata, col_n):
    
    col_n -= 1
    Period   = pd.date_range(start="2001-01-01", end="2022-03-01", freq='MS')
    lookup_v = ["FSI_MM", "FSI_DM", "FSI_EM", "FSI_B", "FSI_FX"]
    V        = lookup_v[col_n]

    # Flexible column lookup: handle both 'FSI_MM' and 'FSI.MM' spellings
    col_key = V
    if col_key not in FSIdata.columns:
        alt = V.replace("_", ".")
        if alt in FSIdata.columns:
            col_key = alt
        else:
            print(f"  Warning: column '{V}' not found in FSI data. Skipping.")
            return

    fig2_df = pd.DataFrame({"Period": Period, "value": FSIdata[col_key].values})

    fig, (ax1, ax2) = plt.subplots(1, 2,
                                    gridspec_kw={'width_ratios': [11, 1]},
                                    figsize=(12, 4))

    ax1.plot(fig2_df['Period'], fig2_df['value'], color='black')
    ax1.fill_between(fig2_df['Period'], 0, fig2_df['value'], color='grey', alpha=0.2)
    ax1.set_title(V, fontsize=14)
    ax1.axhline(0, color='black', linewidth=0.5)

    for d in ["2002-01-01", "2004-01-01", "2006-01-01", "2008-01-01",
              "2010-01-01", "2012-01-01", "2014-01-01", "2016-01-01",
              "2018-01-01", "2020-01-01", "2022-01-01"]:
        ax1.axvline(pd.to_datetime(d), color='grey', linewidth=0.75, alpha=0.7)

    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=29))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))

    ax2.boxplot(fig2_df['value'].dropna(), widths=0.5,
                flierprops=dict(marker='o', markersize=3))
    ax2.set_xticks([])
    ax2.set_ylabel("Value")
    for spine in ['top', 'right', 'bottom']:
        ax2.spines[spine].set_visible(False)

    plt.tight_layout()
    out = os.path.join("figures", f"FSI_subindex_{V}.png")
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_fsi_main(FSIdata):
    """
    Plot the main FSI figure (VEW + PCA).
    Flexible column name handling for both dot and underscore variants.
    Saves to figures/FSI_main.png — no plt.show().
    """
    Period = pd.date_range(start="2001-01-01", end="2022-03-01", freq='MS')

    # ── Robust column lookup ──────────────────────────────────────────────
    def find_col(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        # case-insensitive fallback
        low = {k.lower(): k for k in df.columns}
        for c in candidates:
            if c.lower() in low:
                return low[c.lower()]
        return None

    col_vew = find_col(FSIdata, ["FSI.VEW", "FSI_VEW", "FSIVEW", "fsi.vew", "fsi_vew"])
    col_pca = find_col(FSIdata, ["FSI.PCA", "FSI_PCA", "FSIPCA", "fsi.pca", "fsi_pca"])

    if col_vew is None or col_pca is None:
        print(f"  Warning: FSI VEW/PCA columns not found. Available: {list(FSIdata.columns)}")
        return

    fig1_df = pd.DataFrame({
        'Period':  Period,
        'FSI.VEW': FSIdata[col_vew].values,
        'FSI.PCA': FSIdata[col_pca].values
    })

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(fig1_df['Period'], fig1_df['FSI.VEW'],
            label="FSI.VEW", linestyle='dotted', color='black', linewidth=1.5)
    ax.plot(fig1_df['Period'], fig1_df['FSI.PCA'],
            label="FSI.PCA", linestyle='solid', color='black', linewidth=1.5)
    ax.set_title("Figure 1: Financial stress index for India for the period 2001 to 2022",
                 fontsize=14)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=29))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
    ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    out = os.path.join("figures", "FSI_main.png")
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out}")


fsi_data=pd.read_csv("FSI_data.csv")
results_figures(var_i_s=1, var_i_r=2, np_var=4, fsi_data=fsi_data)
create_graph2(fsi_data, col_n=1)

# =============================================================================
# PART 2: MAIN SCRIPT EXECUTION
# =============================================================================

if __name__ == "__main__":

    print("Loading data...")
    Y_data  = pd.read_csv("data.csv")
    Y_lab   = pd.to_datetime(Y_data.iloc[:, 0],
                                 format="%d-%b-%y").dt.strftime("%b-%y").values
    Y       = Y_data.iloc[:, 1:].values
    FSIdata = pd.read_csv("FSI_data.csv")

    t, M = Y.shape
    tau  = 40
    p    = 2
    numa = int(M * (M - 1) / 2)

    ylag = np.hstack((makelag(Y, 1), makelag(Y, 2)))[(tau + p):, :]
    K = M + p * (M ** 2)
    Z = np.zeros(((t - tau - p) * M, K))

    for i in range(t - tau - p):
        ztemp = np.eye(M)
        for j in range(1, p + 1):
            xtemp = ylag[i, (j - 1) * M: j * M]
            xtemp = np.kron(np.eye(M), xtemp.reshape(1, -1))
            ztemp = np.hstack([ztemp, xtemp])
        Z[i * M: (i + 1) * M, :] = ztemp

    y     = Y[tau + p: t, :].T
    y_lab = Y_lab[tau + p: t]
    t     = y.shape[1]

    # Sampling config
    nrep  = 30000
    nburn = 10000
    bn    = 3000

    print("Computing priors...")
    priors       = ts_prior(Y, tau, M, p)
    A_OLS        = priors['A_OLS']
    B_OLS        = priors['B_OLS']
    VA_OLS       = priors['VA_OLS']
    VB_OLS       = priors['VB_OLS']
    sigma_OLS    = priors['sigma_OLS']

    sigma_prmean = sigma_OLS.copy()
    sigma_prvar  = 4 * np.eye(M)

    consQ, consS, consH, consW = 0.0001, 0.0001, 0.01, 0.0001
    k_Q,   k_S,  k_W          = 0.01,   0.1,   0.01

    sizeW = M
    sizeS = np.arange(1, M + 1)

    B_0_prmean = B_OLS.copy()
    B_0_prvar  = 4 * VB_OLS
    A_0_prmean = A_OLS.copy()
    A_0_prvar  = 4 * VA_OLS
    Q_prmean   = (k_Q ** 2) * tau * VB_OLS
    Q_prvar    = tau
    W_prmean   = (k_W ** 2) * np.ones((M, 1))
    W_prvar    = 2

    S_prmean    = []
    S_prvar_list = []
    ind = 0
    for ii in range(2, M + 1):
        block = VA_OLS[ind: ind + (ii - 1), ind: ind + (ii - 1)]
        S_prmean.append((k_S ** 2) * (1 + sizeS[ii - 1]) * block)
        S_prvar_list.append(1 + sizeS[ii - 1])
        ind += (ii - 1)

    Ht    = np.kron(np.ones((t, 1)), consH * np.eye(M))
    Qdraw = consQ * np.eye(K)
    Sdraw = consS * np.eye(numa)

    Sblockdraw = []
    ijc = 0
    for jj in range(2, M + 1):
        Sblockdraw.append(Sdraw[ijc: ijc + (jj - 1), ijc: ijc + (jj - 1)])
        ijc += (jj - 1)

    Wdraw    = consW * np.ones((M, 1))
    Sigtdraw = np.zeros((t, M))

    Bt_postmean   = np.zeros((K, t))
    At_postmean   = np.zeros((numa, t))
    Sigt_postmean = np.zeros((t, M))
    Qmean         = np.zeros((K, K))
    Smean         = np.zeros((numa, numa))
    Wmean         = np.zeros((M, 1))
    sigmean       = np.zeros((t, M))
    cormean       = np.zeros((t, numa))
    sig2mo        = np.zeros((t, M))
    cor2mo        = np.zeros((t, numa))

    nhor    = 21
    bigj    = np.zeros((M, M * p))
    bigj[0:M, 0:M] = np.eye(M)
    imprespt    = np.zeros((M * t, M * nhor))
    irf_buffer  = []

    total_reps = nrep + nburn
    print(f"Starting Gibbs Sampler ({total_reps} total iterations: {nburn} burn-in + {nrep} sampling)...")

    for irep in tqdm(range(1, total_reps + 1)):

        # STEP I: Sample B
        Btdraw = carter_kohn(y, Z, Ht, Qdraw, K, M, t, B_0_prmean, B_0_prvar)

        Btemp = Btdraw[:, 1:t].T - Btdraw[:, 0:t - 1].T
        sse_2 = np.zeros((K, K))
        for i in range(t - 1):
            sse_2 += Btemp[i, :].reshape(-1, 1) @ Btemp[i, :].reshape(1, -1)

        Qinv    = inv(sse_2 + Q_prmean)
        Qinvdraw = wish(Qinv, t - 1 + Q_prvar)
        Qdraw   = inv(Qinvdraw)

        # STEP II: Draw A(t)
        yhat = np.zeros((M, t))
        for i in range(t):
            yhat[:, i] = y[:, i] - Z[i * M: (i + 1) * M, :] @ Btdraw[:, i]

        Zc          = -yhat.T
        sigma2temp  = np.exp(Sigtdraw)

        Atdraw = carter_kohn(yhat[1, :].reshape(1, -1),
                             Zc[:, 0].reshape(-1, 1),
                             sigma2temp[:, 1].reshape(-1, 1),
                             Sblockdraw[0],
                             sizeS[0], 1, t,
                             A_0_prmean[0, :].reshape(-1, 1),
                             np.array([[A_0_prvar[0, 0]]]))

        ind = 1
        for ii in range(3, M + 1):
            start_idx = ind
            end_idx   = ind + (ii - 1)
            Atblockdraw = carter_kohn(yhat[ii - 1, :].reshape(1, -1),
                                      Zc[:, :ii - 1],
                                      sigma2temp[:, ii - 1].reshape(-1, 1),
                                      Sblockdraw[ii - 2],
                                      sizeS[ii - 2], 1, t,
                                      A_0_prmean[start_idx:end_idx, :],
                                      A_0_prvar[start_idx:end_idx, start_idx:end_idx])
            Atdraw = np.vstack((Atdraw, Atblockdraw))
            ind += (ii - 1)

        Attemp  = Atdraw[:, 1:t].T - Atdraw[:, 0:t - 1].T
        sse_2_A = np.zeros((numa, numa))
        for i in range(t - 1):
            sse_2_A += Attemp[i, :].reshape(-1, 1) @ Attemp[i, :].reshape(1, -1)

        ijc = 0
        for jj in range(2, M + 1):
            s = ijc; e = ijc + (jj - 1)
            Sinv          = inv(sse_2_A[s:e, s:e] + S_prmean[jj - 2])
            Sinvblockdraw = wish(Sinv, t - 1 + S_prvar_list[jj - 2])
            Sblockdraw[jj - 2] = inv(Sinvblockdraw)
            ijc += (jj - 1)

        # STEP III: Draw diagonal VAR covariance
        capAt = np.eye(M)
        aatemp = Atdraw[:, 0]
        ic = 0
        for j in range(2, M + 1):
            capAt[j - 1, :j - 1] = aatemp[ic: ic + j - 1]
            ic += (j - 1)

        capAt_all = [capAt]
        for i in range(1, t):
            capatemp = np.eye(M)
            aatemp   = Atdraw[:, i]
            ic = 0
            for j in range(2, M + 1):
                capatemp[j - 1, :j - 1] = aatemp[ic: ic + j - 1]
                ic += (j - 1)
            capAt_all.append(capatemp)
        capAt_all = np.vstack(capAt_all)

        y2 = np.zeros((t, M))
        for i in range(t):
            ytemps     = capAt_all[i * M: (i + 1) * M, :] @ yhat[:, i]
            y2[i, :]   = ytemps ** 2

        yss = np.log(y2 + 1e-6)

        for j in range(M):
            Sigtdraw[:, j] = SVRW2(
                yss[:, j].reshape(-1, 1),
                Sigtdraw[:, j].reshape(-1, 1),
                Wdraw[j, :].reshape(-1, 1),
                np.array([[sigma_prmean[j, 0]]]),
                np.array([[sigma_prvar[j, j]]]),
                1
            ).flatten()

        sigt = np.exp(0.5 * Sigtdraw)
        e2   = Sigtdraw[1:, :] - Sigtdraw[:-1, :]
        W1   = W_prvar + t - p - 1
        W2   = W_prmean + np.sum(e2 ** 2, axis=0).reshape(-1, 1)
        Winvdraw = np.random.gamma(shape=W1 / 2, scale=2 / W2)
        Wdraw    = 1 / Winvdraw

        Ht    = np.zeros((M * t, M))
        Htsd  = np.zeros((M * t, M))
        for i in range(t):
            inva  = inv(capAt_all[i * M: (i + 1) * M, :])
            stem  = np.diag(sigt[i, :])
            Hsd   = inva @ stem
            Hdraw = Hsd @ Hsd.T
            Ht[i * M: (i + 1) * M, :]   = Hdraw
            Htsd[i * M: (i + 1) * M, :] = Hsd

        # Save after burn-in
        if irep > nburn:
            Bt_postmean   += Btdraw
            At_postmean   += Atdraw
            Sigt_postmean += Sigtdraw
            Qmean         += Qdraw

            ikc = 0
            for kk in range(2, M + 1):
                s = ikc; e = ikc + (kk - 1)
                Sdraw[s:e, s:e] = Sblockdraw[kk - 2]
                ikc += (kk - 1)

            Smean += Sdraw
            Wmean += Wdraw

            stemp5 = np.zeros((t, M))
            stemp7 = np.zeros((t, numa))
            for i in range(t):
                stemp8  = corrvc(Ht[i * M: (i + 1) * M, :])
                stemp7a = []
                ic = 1
                for j in range(M):
                    if j > 0:
                        stemp7a.extend(stemp8[j, 0:ic])
                        ic += 1
                    stemp5[i, j] = np.sqrt(Ht[(i * M) + j, j])
                stemp7[i, :] = stemp7a

            sigmean += stemp5
            cormean += stemp7
            sig2mo  += stemp5 ** 2
            cor2mo  += stemp7 ** 2

            # Impulse Responses
            biga = np.zeros((M * p, M * p))
            for j in range(1, p):
                biga[j * M: (j + 1) * M, (j - 1) * M: j * M] = np.eye(M)

            for i in range(t):
                bbtemp = Btdraw[M:K, i]
                splace = 0
                for ii in range(p):
                    for iii in range(M):
                        biga[iii, ii * M: (ii + 1) * M] = bbtemp[splace: splace + M]
                        splace += M

                Hsd      = Htsd[i * M: (i + 1) * M, :]
                diagonal = np.diag(np.diag(Hsd))
                Hsd      = inv(diagonal) @ Hsd

                impresp = np.zeros((M, M * nhor))
                impresp[:, :M] = Hsd

                bigai = biga.copy()
                for j in range(1, nhor):
                    impresp[:, j * M: (j + 1) * M] = bigj @ bigai @ bigj.T @ Hsd
                    bigai = bigai @ biga

                imprespt[i * M: (i + 1) * M, :] = impresp

            irf_buffer.append(imprespt.copy())
            current_save_idx = irep - nburn

            if current_save_idx % bn == 0:
                block     = current_save_idx // bn
                file_name = f"irfmcmc{block}.pkl"
                with open(file_name, "wb") as f:
                    pickle.dump(irf_buffer, f)
                irf_buffer = []
                print(f"\n  Saved IRF block {block} -> {file_name}")

    # Flush any remaining draws
    if irf_buffer:
        existing = [f"irfmcmc{i}.pkl" for i in range(1, 11)]
        block    = max([int(f.replace("irfmcmc","").replace(".pkl",""))
                        for f in existing if os.path.exists(f)], default=0) + 1
        file_name = f"irfmcmc{block}.pkl"
        with open(file_name, "wb") as f:
            pickle.dump(irf_buffer, f)
        print(f"\n  Flushed remaining {len(irf_buffer)} draws -> {file_name}")

    # =========================================================================
    # PLOTTING (all figures saved to figures/ — no plt.show() calls)
    # =========================================================================
    print("\nSampling complete. Generating and saving figures...")

    # IRF figures for all shock-response pairs
    for s, r in [(1, 4), (2, 4), (3, 4), (4, 1)]:
        print(f"\n  IRF: shock={s}, response={r}")
        results_figures(var_i_s=s, var_i_r=r, np_var=M)

    # Main FSI plot (Fig 1)
    print("\n  FSI main figure...")
    plot_fsi_main(FSIdata)

    # FSI sub-index figures (Appendix)
    print("\n  FSI sub-index figures...")
    for i in range(1, 6):
        create_graph2(FSIdata, col_n=i)

    print("\nAll figures saved to the 'figures/' directory.")
