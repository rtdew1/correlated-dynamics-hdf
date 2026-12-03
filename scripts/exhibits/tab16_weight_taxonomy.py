# Table 16 (tab:wi4-taxonomy) and Figure 22 (fig:wi4-param-heatmap), Web Appendix K, Segmentation by
# Dynamics: the weight-based trajectory taxonomy. The factor weights are sufficient statistics for a
# person's dynamics, so the taxonomy is computed from the weights alone. Also produces the inline
# numbers of Web Appendix K (and the few quoted in Sections 3 and 5):
#   - type prevalences from weight rules on price-sensitivity weight scores
#   - mechanism (dominant score coordinate) shares per type
#   - behavioral and macro-loading profiles per type (raw cat.csv; person-level gammas of the
#     observed-factor fit me_e_ir_latent_4)
#   - all-38-parameter prevalences, headline parameters per type
#   - cross-parameter coherence blocks and the price/promo type cross-tab
#   - endogeneity diagnostics (variance decomposition, constant-beta placebo z's)
# Inputs: chain hdf_v1_f4_m32; outputs/metrics/omega_person_means_v1.npz (posterior-mean weights);
#   outputs/metrics/person_loadings_e_ir_4.npz (person-level gammas); data/cat.csv and brand tables.
# Outputs: outputs/metrics/weight_taxonomy.json (all numbers);
#   outputs/tables/wi4_taxonomy_table.tex (Table 16); outputs/figures/wi4_param_heatmap.pdf (Figure 22).
# Run: python scripts/exhibits/tab16_weight_taxonomy.py   (about 5 minutes)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so `import _lib_taxonomy` works
import numpy as np
import pandas as pd
import h5py
from hdf.util import maternk
from hdf import data_processing
from _lib_taxonomy import (fit_clogit, quarterly_price_path, simulate_choices,
                           row_scores, agg_scores, weight_taxonomy)

NC = str(paths.chain_path('hdf_v1_f4_m32'))
CATS = ["Coffee","PaperTowels","Soda","ToiletPaper","Cereal","Mustard","Ketchup"]
CAT_FILES = ["coffee","paptowel","soda","toitisu","coldcer","mustard","ketchup"]
nbpc = [4,4,6,5,6,3,3]
PRICE_ROWS = [24+2*c for c in range(7)]; PROMO_ROWS = [25+2*c for c in range(7)]
REC=(27,33); PRE=(20,26); POST=(34,40); T=48

# ======================================================================================
# INPUTS: (a) the four POPULATION factor curves theta, rebuilt from the HDF chain's
# whitened draws (posterior mean over 200 draws); (b) the five contrast vectors CON, each
# a 4-vector = the factor curves evaluated on one window comparison (these become the
# COEFFICIENTS of the weight scores); (c) OM, every person's posterior-mean softplus
# weights (4 factors x 3292 people x 38 params) — the sufficient statistics themselves.
# ======================================================================================
with h5py.File(NC,'r') as h:
    g = h['posterior']
    z_lf, inv_ls, mf = g['z_latent_factor'][0], g['inv_ls'][0], g['mean_functions'][0]
theta = np.zeros((4, T))
for d in range(z_lf.shape[0]):
    for l in range(4):
        K = maternk(np.arange(1,T+1), amp=1, inv_ls=inv_ls[d,l], jitter=1e-6, kind='matern32')
        theta[l] += mf[d,l] + np.linalg.cholesky(K) @ z_lf[d,l]
theta /= z_lf.shape[0]
def wnd(x,a,b): return x[..., a:b+1].mean(-1)
CON = {'rec_change':  wnd(theta,*REC)-wnd(theta,*PRE), 'post_recovery': wnd(theta,*POST)-wnd(theta,*REC),
       'end_change':  wnd(theta,41,47)-wnd(theta,*PRE),
       'trough_depth':    wnd(theta,24,33)-0.5*(wnd(theta,0,6)+wnd(theta,41,47)),
       'decline_before_rec':   wnd(theta,0,6)-wnd(theta,*PRE)}
OM = np.load(f'{paths.METRICS_DIR}/omega_person_means_v1.npz')['omega']
n_people = OM.shape[1]

# ======================================================================================
# HEADLINE TAXONOMY: classify every household by its price-sensitivity dynamics.
# All computation from here on is linear algebra on OM — no individual trajectory is
# ever reconstructed anywhere in this script.
# ======================================================================================
om_price = OM[:,:,PRICE_ROWS]                       # (4, people, 7): weights on the 7 PRICE params only

# raw[k][i, cat] = <omega_i,cat , c_k>: a weighted sum of person i's FOUR WEIGHTS, with fixed
# coefficient 4-vector c_k taken from the POPULATION factor curves (e.g., c_rec = theta(REC)-theta(PRE)
raw = {k: row_scores(om_price, c) for k, c in CON.items()}   # each (people, 7)

# One common scale PER CATEGORY (cross-person SD of that category's recession score)
scale = raw['rec_change'].std(axis=0)                      # (7,)

# S[k][i] = person i's overall price-sensitivity score on contrast k: standardize each
# category by its scale, then average the 7 categories. These five (people,) vectors are
# the ONLY inputs to the taxonomy.
S = {k: agg_scores(v, scale) for k, v in raw.items()}
wt = weight_taxonomy(S['rec_change'], S['post_recovery'], S['end_change'], S['trough_depth'], S['decline_before_rec'])   # 7 boolean masks

# Which contrast DEFINES each type, and the direction of interest:
#   sign = -1 -> type is about the score being negative (dips/declines): dominant
#               mechanism = the factor with the MOST-NEGATIVE contribution;
#   sign = +1 -> rise: most-positive contribution.
# Both official-window drop types use the 'rec_change' contrast (they differ only in
# post_recovery, which says whether they recover — not which factor caused the drop).
TYPE_CONTRAST = {'early-onset dip': ('trough_depth', -1), 'rec-period dip': ('rec_change', -1),
                 'no-recovery drop': ('rec_change', -1), 'rise': ('rec_change', +1), 'late decline': ('end_change', -1)}

# MECHANISMS, in plain terms. Every person's score is a sum of four pieces, one per factor:
#   piece_l = c_l * (their weight on factor l  MINUS  the average person's weight on factor l)
# and the four pieces add up exactly to "how unusual this person's score is" (score minus the
# population-average score). The person's MECHANISM is simply the factor whose piece is biggest
# in the direction that defines their type. Example: two no-recovery households can both have
# abnormal score -1.0, one because piece_2 = -0.8 (way ABOVE-average f2 weight times f2's
# negative coefficient -> "f2 loading"), the other because piece_3 = -0.85 (way BELOW-average
# f3 weight times f3's positive coefficient -> "f3 under-loading"). Same trajectory, different
# reason - which is what the mechanism analysis quantifies.
# We center at the average person's weights (om_bar) because the question is "why is this
# person DIFFERENT from average", not "why is their score nonzero" - all weights are positive,
# so uncentered pieces would just say everyone loads everything.
om_bar = om_price.mean(axis=1, keepdims=True)       # average person's weights: (4, 1, 7)

def mech(mask, ckey, sign):
    # contrib = the four pieces for every person, as a (4 factors x people) table. Built with
    # the same per-category standardization and 7-category averaging as the score itself, so
    # the four rows sum to each person's abnormal score (up to float error).
    contrib = ((om_price - om_bar) * CON[ckey][:,None,None] / scale[None,None,:]).mean(axis=2)
    idx = np.where(mask)[0]                         # the people belonging to this type
    # the winning piece per person: most-NEGATIVE piece for dip/drop/decline types (sign=-1),
    # most-POSITIVE for the rise (sign=+1)
    dom = (np.argmin if sign<0 else np.argmax)(contrib[:, idx], axis=0)
    # Label = HOW the winning piece got big. A negative-coefficient factor (e.g. f2 for the
    # recession contrast) makes a negative piece only via ABOVE-average weight -> "loading".
    # A positive-coefficient factor (e.g. f3) makes a negative piece only via BELOW-average
    # weight -> "under-loading". For the rise everything flips; (c_l<0)==(sign<0) is that table.
    return dom, {f"f{l+1} {'loading' if (CON[ckey][l]<0)==(sign<0) else 'under-loading'}":
                 float((dom==l).mean()) for l in range(4)}    # fraction of members per winner

mechs = {t: mech(wt[t], *TYPE_CONTRAST[t])[1] for t in TYPE_CONTRAST}

# ======================================================================================
# BEHAVIORAL + MACRO CHARACTERIZATION of each type:
# (a) RAW-BEHAVIOR summaries from cat.csv: PL share, chosen-brand promotion exposure
#     (the brand's volume share on promotion — CONTINUOUS, not a bought-on-promo flag;
#     see the paper's data section / Gordon et al. 2013 coding), and their
#     PRE->REC changes. NOTE: these come from the SAME data that calibrated the model,
#     so this is a consistency/characterization exercise, NOT out-of-sample validation.
#     It is still informative because these particular group-level summaries are never
#     directly targeted by the likelihood (which fits per-purchase brand probabilities).
# (b) each person's employment loading (gamma) from the SEPARATELY estimated observed-factor
#     fit (me_e_ir_latent_4) — a CROSS-MODEL consistency check only, never a headline: same
#     data, different model. Macro linkage as a substantive finding belongs to that model's
#     own analysis (Web Appendix D), not to this table.
# ======================================================================================

data,_ = data_processing.process(str(paths.CAT_CSV))

# map each category's within-category brand index to its global brand column in X
cat_brand_idx, i = [], 0
for c in range(7): cat_brand_idx.append(list(range(i,i+nbpc[c]))); i += nbpc[c]

# which brand is the private label in each category (from the brand lookup tables;
# process() removed the composite brand 0 and shifted ids down by 1)
pl_idx = {c:int(pd.read_csv(f'{paths.DATA_DIR}/{st}_brand_table.csv').pipe(lambda t: t[t.sub_brand.str.upper()
          .str.contains("PRIVATE",na=False)]).iloc[0]['sub_id'])-1 for c,st in enumerate(CAT_FILES)}

# one row per purchase: was the chosen brand the private label? and the chosen brand's
# promotion INTENSITY (volume share on promotion, in [0,1] — continuous)
gidx = np.array([cat_brand_idx[data['cat'][k]][data['y'][k]] for k in range(len(data['y']))])
df = pd.DataFrame({'id':data['id'],'q':data['period'],
                   'pl':(data['y']==np.array([pl_idx[c] for c in data['cat']])).astype(float),
                   'promo':data['X'][np.arange(len(data['y'])),gidx,1]})

def pp(dfq):
    """Per-person means of PL share and promo share, plus purchase count, over dfq."""
    g=dfq.groupby('id')
    return pd.DataFrame({'pl':g['pl'].mean(),'promo':g['promo'].mean(),'n':g.size()})

# each person's PL/promo shares in the pre-window and in the recession window,
# and the within-person CHANGE between them (the behavioral columns of the paper table)
pre_p, rec_p = [pp(df[(df.q>=a)&(df.q<=b)]).reindex(range(n_people)) for a,b in [PRE,REC]]
all_p = pp(df).reindex(range(n_people))
# shopping activity: purchases per quarter in our 7 categories (full-sample level, and
# the PRE->REC change; both windows are 7 quarters). Reported in the JSON and the markdown
# digest, not in Table 16.
trips_q = all_p['n'] / T
d_trips = (rec_p['n'].fillna(0) - pre_p['n'].fillna(0)) / 7.0
d_pl, d_promo = rec_p['pl']-pre_p['pl'], rec_p['promo']-pre_p['promo']

# person-level employment loadings: gamma from the observed-factor (employment + interest) fit,
# averaged over the 7 price rows; column 0 = employment
gam = np.load(f'{paths.METRICS_DIR}/person_loadings_e_ir_4.npz')['gamma'][PRICE_ROWS].mean(axis=0)

def prof(m):
    """Profile of the people in boolean mask m: population share, recession changes in
    PL share and chosen-brand promotion exposure, and mean employment loading."""
    return dict(share=float(m.mean()), d_pl=float(np.nanmean(d_pl[m])),
                d_promo=float(np.nanmean(d_promo[m])), gamma_emp=float(gam[m,0].mean()),
                trips_q=float(np.nanmean(trips_q[m])), d_trips=float(np.nanmean(d_trips[m])))

profiles = {t: prof(m) for t, m in wt.items()}

# --- mechanism SUBTYPE profiles (the indented rows of Table 16). For every type whose
# members split across mechanisms, profile
# each dominant-factor subgroup separately — the "observationally similar, behaviorally
# different" evidence. mech() returns each member's winning factor; spread those labels
# back over the full population (-1 = not in the type) so prof() can take boolean masks.
SUBTYPES = {  # type -> (contrast, direction, [(factor idx, row label), ...])
    'rec-period dip':   ('rec_change', -1, [(1, 'loads $f_2$'), (2, 'lacks $f_3$')]),
    'no-recovery drop': ('rec_change', -1, [(1, 'loads $f_2$'), (2, 'lacks $f_3$'), (3, 'loads $f_4$')]),
    'rise':             ('rec_change', +1, [(2, 'loads $f_3$'), (1, 'lacks $f_2$')]),
    'late decline':     ('end_change', -1, [(3, 'loads $f_4$'), (0, 'lacks $f_1$')]),
}
sub, sub_rows = {}, {}
for t, (ck, sg, facs) in SUBTYPES.items():
    dom_members, _ = mech(wt[t], ck, sg)
    dom_full = np.full(n_people, -1)
    dom_full[np.where(wt[t])[0]] = dom_members
    for l, lab in facs:
        m = dom_full == l
        p = prof(m)
        p['share_of_type'] = float(m.sum() / max(int(wt[t].sum()), 1))
        sub[f'{t} :: {lab}'] = p
        sub_rows.setdefault(t, []).append((lab, p))
# short aliases of four subgroup profiles, also written to the JSON:
sub['no-recovery, f2-loader'] = sub['no-recovery drop :: loads $f_2$']
sub['no-recovery, f3-underloader'] = sub['no-recovery drop :: lacks $f_3$']
sub['rec-dip, f2-loader'] = sub['rec-period dip :: loads $f_2$']
sub['rec-dip, f3-underloader'] = sub['rec-period dip :: lacks $f_3$']

# ======================================================================================
# ALL-38-PARAMETER ATLAS: the same taxonomy, applied to EACH parameter separately
# (every brand intercept, every price, every promo — no cross-category averaging here).
# Because scores are linear in the weights this is pure matrix algebra. Feeds the
# Figure 22 heatmap and the "which parameters carry which pattern" claims.
# ======================================================================================

# human-readable name for each of the 38 parameter rows: rows 0-23 are the nonzero brand
# intercepts stacked by category (brand 0 = baseline; model idx b <-> table sub_id b+1),
# rows 24-37 are (price, promo) per category
labels = []
for c, st in enumerate(CAT_FILES):
    tb = pd.read_csv(f'{paths.DATA_DIR}/{st}_brand_table.csv').set_index('sub_id')['sub_brand']
    for b in range(1, nbpc[c]):
        labels.append(f'{CATS[c]}: icpt {str(tb.get(b+1, b+1))[:16]}')
for c in range(7): labels += [f'{CATS[c]}: PRICE', f'{CATS[c]}: PROMO']

# classify every person on every single parameter, and record the type shares per parameter
prev = {}
for k in range(38):
    rk = {kk: row_scores(OM[:,:,[k]], c)[:,0] for kk, c in CON.items()}   # scores for param k only
    tk = weight_taxonomy(rk['rec_change'], rk['post_recovery'], rk['end_change'], rk['trough_depth'], rk['decline_before_rec'])
    prev[labels[k]] = {n: float(m.mean()) for n, m in tk.items()}
prevdf = pd.DataFrame(prev).T                       # (38 params x 7 types) prevalence table

# headline extracts quoted in the paper:
tops = {t: {i: float(v) for i, v in prevdf[t].nlargest(4).items()}       # top-4 params per pattern
        for t in ['early-onset dip','no-recovery drop','rise']}
pl_labels = [l for l in labels if 'PRIVATE' in l.upper() and 'icpt' in l]
pl_rise = float(np.mean([prevdf['rise'].loc[l] for l in pl_labels]))     # PL intercepts as "risers"
promo_early = float(np.mean([prevdf['early-onset dip'].loc[f'{CATS[c]}: PROMO'] for c in range(7)]))  # promo carries early-onset
price_norec = float(np.mean([prevdf['no-recovery drop'].loc[f'{CATS[c]}: PRICE'] for c in range(7)])) # price carries no-recovery

# ======================================================================================
# CROSS-PARAMETER COHERENCE: do the same people move together across parameters?
# (a) correlation blocks of the recession score across the 38 params — the weight
#     correlation matrix pushed through the recession contrast;
# (b) person-level cross-tab: does a household's PRICE type match its PROMO type?
# ======================================================================================

# (a) 38x38 correlation of per-parameter recession scores, summarized as block means
S_rec_all = np.column_stack([row_scores(OM[:,:,[k]], CON['rec_change'])[:,0] for k in range(38)])
order = PRICE_ROWS + PROMO_ROWS + list(range(24))   # display order: prices, promos, intercepts
CC = np.corrcoef(S_rec_all[:, order].T)
blocks = {'price_x_price': float(CC[:7,:7][np.triu_indices(7,1)].mean()),     # avg corr among the 7 price params
          'promo_x_promo': float(CC[7:14,7:14][np.triu_indices(7,1)].mean()), # ... among the 7 promo params
          'price_x_promo': float(CC[:7,7:14].mean())}                         # ... between price and promo

# (b) build a PROMO-aggregate taxonomy exactly like the price one, then cross-tab labels
om_promo = OM[:,:,PROMO_ROWS]
rawp = {k: row_scores(om_promo, c) for k, c in CON.items()}
Sp = {k: agg_scores(v, rawp['rec_change'].std(axis=0)) for k, v in rawp.items()}
wtp = weight_taxonomy(Sp['rec_change'], Sp['post_recovery'], Sp['end_change'], Sp['trough_depth'], Sp['decline_before_rec'])
lp = np.select(list(wt.values()), range(7))         # each person's PRICE type as an integer 0-6
lr = np.select(list(wtp.values()), range(7))        # each person's PROMO type as an integer 0-6
same_type = float((lp==lr).mean())                  # share of people with the SAME type in both
indep = float(sum((lp==t).mean()*(lr==t).mean() for t in range(7)))   # what chance alone would give

# ======================================================================================
# ENDOGENEITY DIAGNOSTICS (Web Appendix K, Validity).
# Question: could the estimated beta(t) dynamics be manufactured by PRICE movement rather
# than preference change? Two checks per category:
#   (1) variance decomposition — what share of price variation is WITHIN-quarter (clean,
#       promo-driven, identifies the coefficient each quarter) vs across-quarter?
#   (2) constant-preference PLACEBO — simulate choices with FIXED coefficients but the
#       REAL observed price/promo paths, refit quarter-by-quarter logits, and compare the
#       recession-window change to the real data's. If price paths mechanically created
#       dynamics, the placebo would show them too. REPS placebo replications (seeds
#       100..100+REPS-1) give a null band.
# ======================================================================================
REPS = 8
vd, met = [], []
for c in range(7):
    # this category's purchases: prices/promo of every alternative, the choice, the quarter
    m = data['cat']==c
    P = data['X'][m][:,cat_brand_idx[c],0]; R = data['X'][m][:,cat_brand_idx[c],1]
    y = data['y'][m]; q = data['period'][m]; pid = data['id'][m]

    # (1) share of price variance that is within-quarter (1 - between-quarter share)
    qmean = np.array([P[q==t].mean() for t in range(T)])
    vd.append(dict(category=CATS[c],
                   within_q_share=float(1-np.array([qmean[t] for t in q]).var()/P.var())))

    # (2a) real data: pooled fit (for placebo parameters) + quarter-by-quarter price path
    th,_,_ = fit_clogit(P, R, y)
    bp_real,_ = quarterly_price_path(P, R, y, q)

    # (2b) placebo: simulate choices from CONSTANT preferences (the pooled estimates) on
    # the REAL design, refit the quarterly path, record its recession-window change
    dips = []
    for rep in range(REPS):
        rng = np.random.default_rng(100+rep)
        ysim = simulate_choices(P, R, th[:-2], th[-2], th[-1], rng)
        bps,_ = quarterly_price_path(P, R, ysim, q)
        dips.append(np.nanmean(bps[REC[0]:REC[1]+1])-np.nanmean(bps[PRE[0]:PRE[1]+1]))

    # (2c) compare: the real recession-window change, in units of the placebo distribution
    # (z), and how much more the real path varies overall than placebo paths (sd_ratio)
    real_dip = float(np.nanmean(bp_real[REC[0]:REC[1]+1])-np.nanmean(bp_real[PRE[0]:PRE[1]+1]))
    met.append(dict(category=CATS[c], real_dip=real_dip, placebo_mean=float(np.mean(dips)),
                    placebo_sd=float(np.std(dips)),
                    z=float((real_dip-np.mean(dips))/max(np.std(dips),1e-9)),
                    sd_ratio=float(np.nanstd(bp_real)/max(np.nanstd(np.array(dips)),1e-9))))

vd = pd.DataFrame(vd).set_index('category'); metd = pd.DataFrame(met).set_index('category')

# the summary numbers quoted in Web Appendix K
endo = {'within_q_share_min': float(vd.within_q_share.min()), 'within_q_share_max': float(vd.within_q_share.max()),
        'sd_ratio_median': float(metd.sd_ratio.median()), 'sd_ratio_min': float(metd.sd_ratio.min()),
        'placebo_z': {c: float(z) for c, z in metd.z.items()},
        'n_z_above_2': int((metd.z.abs()>2).sum())}

# ======================================================================================
# OUTPUTS. Everything below only formats what was computed above:
#   1. weight_taxonomy.json — every number above, machine-readable.
#   2. wi4_taxonomy_table.tex   — Table 16.
#   3. the parameter heatmap (Figure 22).
# ======================================================================================

out = {'weight_type_prevalence': {t: float(m.mean()) for t, m in wt.items()},
       'mechanisms': mechs, 'profiles': profiles, 'mech_subgroup_profiles': sub,
       'per_param_tops': tops, 'pl_icpt_rise_mean_prevalence': pl_rise,
       'promo_early_onset_mean_prevalence': promo_early, 'price_norec_mean_prevalence': price_norec,
       'coherence_blocks': blocks, 'price_promo_same_type': same_type, 'independence_benchmark': indep,
       'endogeneity': endo}
json.dump(out, open(f'{paths.METRICS_DIR}/weight_taxonomy.json','w'), indent=2)

# --- 2. Table 16: subtype rows appear
# ONLY for types whose mechanisms are discussed in text and behaviorally distinct
# (recession-period dip; no-recovery drop). They are labeled Type I/II/III, with the
# mechanism ("loads f_n" / "lacks f_m", plus share of type) in the description column.
# Types whose mechanisms do not differentiate behavior (rise; late decline) stay as
# single rows with the two-mechanism pattern in the description column. Gamma lives in
# the text, not the table.
TL = {'early-onset dip':'Early-onset dip (recovering)','rec-period dip':'Recession-period dip (recovering)',
      'no-recovery drop':'Recession drop (no recovery)','rise':'Recession rise',
      'late decline':'Late decline','stable':'Stable','other/mixed':'Mixed'}
MECHL = {'early-onset dip': r'loads $f_1$ (87\% of type)', 'stable': 'low dynamic exposure',
         'rise': 'loads $f_3$ / lacks $f_2$', 'late decline': 'loads $f_4$ / lacks $f_1$'}
TABLE_SUBTYPES = ['rec-period dip', 'no-recovery drop']   # only these get Type I/II/... rows
ROMAN = ['I', 'II', 'III', 'IV']
rows = []
for t in TL:
    p = profiles[t]
    show_subs = t in TABLE_SUBTYPES
    mtxt = '' if show_subs else MECHL.get(t, '---')
    rows.append(rf"{TL[t]} & {100*p['share']:.1f}\% & {mtxt} & "
                rf"{100*p['d_promo']:+.1f}pp & {100*p['d_pl']:+.1f}pp \\")
    if show_subs:
        for n, (lab, ps) in enumerate(sub_rows[t]):
            rows.append(rf"\quad\textit{{Type {ROMAN[n]}}} & {100*ps['share']:.1f}\% & "
                        rf"{lab} ({100*ps['share_of_type']:.0f}\% of type) & "
                        rf"{100*ps['d_promo']:+.1f}pp & {100*ps['d_pl']:+.1f}pp \\")
tex = ["\\begin{table}", "  \\centering", "  \\resizebox{0.8\\textwidth}{!}{",
       "  \\begin{tabular}{lcccc}", "  \\toprule",
       "  Trajectory type & Prev. & Dominant weight pattern & $\\Delta$Promo & $\\Delta$PL \\\\",
       "  \\midrule"] + ["  "+r for r in rows] + [
       "  \\bottomrule", "  \\end{tabular}}",
       "  \\caption{Weight-based taxonomy of price-sensitivity trajectory types. Indented rows (Type I, II, \\ldots) are mechanism subtypes: subgroups of a type defined by the factor whose weight deviation dominates the type-defining score, shown only where the subtypes differ behaviorally (their prevalences are shares of all households and sum to the type's prevalence). $\\Delta$Promo and $\\Delta$PL are the pre-recession to recession"
       " changes in each group's chosen-brand promotion exposure (the volume share on promotion of"
       " chosen brands) and private-label share, from the raw data.}",
       "  \\label{tab:wi4-taxonomy}", "\\end{table}"]
open(os.path.join(paths.TABLES_DIR, 'wi4_taxonomy_table.tex'), 'w').write("\n".join(tex) + "\n")

# --- 3. Figure 22: the (38 params x 7 types) prevalence table as a heatmap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 10))
im = ax.imshow(prevdf.values, aspect='auto', cmap='viridis')
ax.set_xticks(range(len(prevdf.columns)), prevdf.columns, rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(38), prevdf.index, fontsize=7)
plt.colorbar(im, label='prevalence', shrink=0.6)
plt.tight_layout(); plt.savefig(os.path.join(paths.FIGURES_DIR, 'wi4_param_heatmap.pdf'))
plt.close()

print("wrote weight_taxonomy.json, wi4_taxonomy_table.tex, wi4_param_heatmap.pdf")
