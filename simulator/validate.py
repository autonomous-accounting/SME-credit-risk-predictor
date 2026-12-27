"""Realism checks for the Study 2 dataset: default path, sector rates, oracle ceiling, and how well
application-only, full-bank and macro-augmented models do under a customer-grouped split and an
out-of-time split (train 2016-2021, test 2022-2024).

    python -m simulator.validate [data/raw/study2]
"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
D = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/study2'
s = pd.read_parquet(f'{D}/sme_loan_snapshots.parquet'); o = pd.read_csv(f'{D}/oracle_pd.csv')
env = pd.read_csv(f'{D}/environment_monthly.csv')
s = s.merge(o, on='snapshot_id')
s['year'] = s.observation_period.str[:4].astype(int)
pd.set_option('display.width', 220)
print(s.groupby('year').agg(rows=('loan_id','size'), d90=('default_90dpd_12m','mean'), d30=('default_30dpd_12m','mean'), oracle=('oracle_pd_12m','mean')).round(4).T.to_string())
print(s.groupby('sme_sector').default_90dpd_12m.mean().mul(100).round(1).sort_values().to_string())
print(s.groupby('outcome_12m').size().to_dict())
y = s.default_90dpd_12m.to_numpy()
print('oracle ceiling (all rows): ROC %.3f PR %.3f' % (auc(y, s.oracle_pd_12m), ap(y, s.oracle_pd_12m)))
macro_cols = ['ccpi_yoy_pct','awpr_pct','usd_lkr','diesel_rs_l','power_cut_hours','tourist_arrivals','gdp_growth_total','gdp_growth_industry','gdp_growth_services','unemployment_rate','private_credit_growth_pct','rainfall_z']
s = s.merge(env[['period','district','sme_sector']+macro_cols].rename(columns={'period':'observation_period'}), on=['observation_period','district','sme_sector'], how='left')
cat = ['province','district','sme_sector','sector_category','loan_type','rate_type','collateral_type']
for c in cat: s[c] = s[c].astype('category')
drop = {'snapshot_id','loan_id','customer_id','observation_period','disbursement_date','default_90dpd_12m','default_30dpd_12m','months_to_default','outcome_12m','oracle_pd_12m','year'}
base = [c for c in s.columns if c not in drop and c not in macro_cols]
app = ['business_age_years','number_of_employees','annual_revenue_lkr_mn','net_profit_margin_pct','current_ratio','debt_service_coverage_ratio','debt_to_income_ratio','crib_score','previous_default_flag','existing_loans_count','loan_type','loan_amount_lkr_mn','loan_term_months','interest_rate_pct','rate_type','collateral_type','loan_to_value_ratio','province','district','sme_sector','sector_category','digital_payment_usage_score']
rng = np.random.default_rng(0)
cust = s.customer_id.unique(); test_c = set(rng.choice(cust, int(0.25*len(cust)), replace=False))
te = s.customer_id.isin(test_c).to_numpy()
def fit_lgb(cols, tr, tst):
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(s.loc[tr, cols], y[tr]); p = m.predict_proba(s.loc[tst, cols])[:,1]; return p
def fit_lr(cols, tr, tst):
    X = pd.get_dummies(s[cols], columns=[c for c in cols if c in cat], dummy_na=False).astype(float)
    m = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
    m.fit(X[tr], y[tr]); return m.predict_proba(X[tst])[:,1]
def report(name, p, tst):
    print(f'{name:48s} ROC {auc(y[tst], p):.3f}  PR {ap(y[tst], p):.3f}')
print('\n-- random customer-grouped split (25% test customers) --')
report('oracle', s.oracle_pd_12m[te], te)
report('LR  application-only', fit_lr(app, ~te, te), te)
report('LR  all bank features', fit_lr(base, ~te, te), te)
report('LGB application-only', fit_lgb(app, ~te, te), te)
report('LGB all bank features', fit_lgb(base, ~te, te), te)
report('LR  bank + macro', fit_lr(base + macro_cols, ~te, te), te)
report('LGB bank + macro', fit_lgb(base + macro_cols, ~te, te), te)
print('\n-- out-of-time: train obs <= 2021, test 2022-2024 (test customers unseen) --')
tr = (s.year <= 2021).to_numpy() & ~te; tst = (s.year >= 2022).to_numpy() & te
report('oracle', s.oracle_pd_12m[tst], tst)
report('LR  all bank features', fit_lr(base, tr, tst), tst)
report('LGB all bank features', fit_lgb(base, tr, tst), tst)
report('LR  bank + macro', fit_lr(base + macro_cols, tr, tst), tst)
report('LGB bank + macro', fit_lgb(base + macro_cols, tr, tst), tst)
print('\nmissing share:', s[['net_profit_margin_pct','current_ratio','repayment_score_m01_oldest','loan_to_value_ratio','months_since_restructure']].isna().mean().round(3).to_dict())
print(s[['annual_revenue_lkr_mn','loan_amount_lkr_mn','interest_rate_pct','debt_service_coverage_ratio','crib_score','business_age_years','months_since_disbursement']].describe().round(2).to_string())
