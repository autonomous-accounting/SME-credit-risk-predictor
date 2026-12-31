"""Fixed design choices for the Study 2 simulator.

Every number here is a modelling assumption, documented in simulator/README.md. Values that come from
real data (macro series, tourist arrivals, rainfall, event dates) live in simulator/reference/ instead.
"""
import numpy as np

SEED = 20261227

# Calendar ---------------------------------------------------------------------------------------------
SIM_START = "2013-01"        # loans originate from here so that 2016 snapshots include seasoned loans
ENV_START = "2015-01"        # first month of real reference data; 2013-2014 reuse 2015 values (burn-in)
SIM_END = "2025-12"          # last month simulated (outcomes observed to here)
SNAPSHOT_START = "2016-03"
SNAPSHOT_END = "2024-12"     # a 12-month outcome window must fit before SIM_END
SNAPSHOT_MONTHS = (3, 6, 9, 12)
OUTCOME_MONTHS = 12

# Scale ------------------------------------------------------------------------------------------------
N_BUSINESSES = 36_000
TARGET_SNAPSHOT_ROWS = 100_000

# Geography: district -> (province, share of SME loan book). Shares follow the concentration of SME
# credit in the Western Province and the larger provincial centres; they sum to 1.
DISTRICTS = {
    "Colombo": ("Western", 0.150), "Gampaha": ("Western", 0.110), "Kalutara": ("Western", 0.055),
    "Kandy": ("Central", 0.060), "Matale": ("Central", 0.022), "Nuwara Eliya": ("Central", 0.025),
    "Galle": ("Southern", 0.045), "Matara": ("Southern", 0.035), "Hambantota": ("Southern", 0.025),
    "Jaffna": ("Northern", 0.025), "Kilinochchi": ("Northern", 0.008), "Mannar": ("Northern", 0.008),
    "Mullaitivu": ("Northern", 0.007), "Vavuniya": ("Northern", 0.010),
    "Batticaloa": ("Eastern", 0.022), "Ampara": ("Eastern", 0.028), "Trincomalee": ("Eastern", 0.018),
    "Kurunegala": ("North Western", 0.065), "Puttalam": ("North Western", 0.030),
    "Anuradhapura": ("North Central", 0.035), "Polonnaruwa": ("North Central", 0.020),
    "Badulla": ("Uva", 0.030), "Monaragala": ("Uva", 0.017),
    "Ratnapura": ("Sabaragamuwa", 0.040), "Kegalle": ("Sabaragamuwa", 0.030),
}

SECTOR_CATEGORY = {
    "Coconut-Based Products": "Agriculture/export",
    "Tea (Ceylon Tea)": "Agriculture/export",
    "Rubber and Rubber Products": "Agriculture/manufacturing/export",
    "Ship and Boat Building": "Capital-intensive manufacturing",
    "Construction and Infrastructure": "Construction/project-based",
    "Apparel and Textiles": "Export-oriented manufacturing",
    "Information and Communication": "Knowledge/service",
    "Transportation and Storage": "Logistics/service",
    "Gems and Jewellery": "Luxury/export/trade",
    "Food and Beverage Processing": "Manufacturing/domestic demand",
    "Furniture, Metal and Plastic Products": "Manufacturing/domestic demand",
    "Repair of Motor Vehicles and Motorcycles": "Service/domestic demand",
    "Tourism and Hospitality": "Service/tourism",
    "Wholesale and Retail Trade": "Trade/domestic demand",
}
SECTORS = list(SECTOR_CATEGORY)

# National share of SME borrowers by sector (trade and food processing dominate SME books).
SECTOR_SHARE = np.array([0.045, 0.055, 0.035, 0.015, 0.095, 0.075, 0.060, 0.085, 0.035, 0.105,
                         0.070, 0.070, 0.070, 0.185])

# Sector tilt by district: multiplies SECTOR_SHARE before renormalising. Encodes where activity sits
# (research/district_profiles.csv): tea in the hills, coconut in the triangle, tourism on the coasts, etc.
DISTRICT_SECTOR_TILT = {
    "Tea (Ceylon Tea)": {"Nuwara Eliya": 6, "Badulla": 4, "Kandy": 3, "Ratnapura": 3, "Kegalle": 2,
                         "Galle": 2, "Matara": 2.5, "Matale": 2},
    "Coconut-Based Products": {"Kurunegala": 5, "Puttalam": 5, "Gampaha": 2.5, "Jaffna": 1.5},
    "Rubber and Rubber Products": {"Kegalle": 5, "Ratnapura": 4, "Kalutara": 4, "Gampaha": 1.5},
    "Ship and Boat Building": {"Colombo": 2, "Galle": 3, "Trincomalee": 3, "Puttalam": 2,
                               "Jaffna": 2, "Batticaloa": 2, "Hambantota": 2, "Matara": 2},
    "Tourism and Hospitality": {"Galle": 3.5, "Colombo": 1.5, "Kandy": 2, "Nuwara Eliya": 2.5,
                                "Matale": 1.8, "Trincomalee": 2.5, "Batticaloa": 1.8, "Hambantota": 1.8,
                                "Ampara": 1.5, "Kalutara": 2, "Matara": 1.8, "Badulla": 1.5,
                                "Anuradhapura": 1.5, "Polonnaruwa": 1.5},
    "Apparel and Textiles": {"Gampaha": 3, "Colombo": 1.5, "Kurunegala": 1.8, "Kalutara": 1.5},
    "Information and Communication": {"Colombo": 3.5, "Gampaha": 1.5, "Kandy": 1.5, "Galle": 1.2},
    "Gems and Jewellery": {"Ratnapura": 6, "Colombo": 1.5, "Kandy": 1.5, "Galle": 1.3},
    "Food and Beverage Processing": {"Polonnaruwa": 2, "Anuradhapura": 1.8, "Ampara": 1.8,
                                     "Kurunegala": 1.5, "Hambantota": 1.4},
    "Construction and Infrastructure": {"Colombo": 1.5, "Gampaha": 1.3},
}

# Exposure of each sector to each shock channel (0 = none, 1 = full). A judgement summary of
# research/sector_profiles.md; the README explains each row.
CHANNELS = ["tourism", "export_demand", "import_cost", "fx_export_gain", "fuel", "electricity",
            "rain_agri", "mobility", "real_income", "rate_demand", "construction", "fertiliser"]
EXPOSURE = {
    #                                       tour exp  imp   fxg  fuel elec rain  mob  inc  rate cons fert
    "Coconut-Based Products":              [0.0, 0.5, 0.2, 0.4, 0.4, 0.3, 1.0, 0.2, 0.3, 0.1, 0.0, 0.7],
    "Tea (Ceylon Tea)":                    [0.0, 0.7, 0.2, 0.6, 0.4, 0.3, 0.8, 0.1, 0.0, 0.1, 0.0, 1.0],
    "Rubber and Rubber Products":          [0.0, 0.8, 0.4, 0.5, 0.3, 0.5, 0.5, 0.2, 0.0, 0.1, 0.0, 0.3],
    "Ship and Boat Building":              [0.1, 0.3, 0.7, 0.2, 1.0, 0.4, 0.2, 0.3, 0.2, 0.5, 0.0, 0.0],
    "Construction and Infrastructure":     [0.0, 0.0, 0.8, 0.0, 0.5, 0.2, 0.4, 0.6, 0.3, 0.8, 1.0, 0.0],
    "Apparel and Textiles":                [0.0, 1.0, 0.6, 0.6, 0.2, 0.6, 0.0, 0.5, 0.1, 0.1, 0.0, 0.0],
    "Information and Communication":       [0.0, 0.4, 0.4, 0.4, 0.1, 0.8, 0.0, 0.1, 0.3, 0.1, 0.0, 0.0],
    "Transportation and Storage":          [0.4, 0.2, 0.5, 0.0, 1.0, 0.1, 0.2, 0.9, 0.4, 0.6, 0.2, 0.0],
    "Gems and Jewellery":                  [0.7, 0.6, 0.3, 0.5, 0.1, 0.1, 0.3, 0.5, 0.4, 0.2, 0.0, 0.0],
    "Food and Beverage Processing":        [0.1, 0.1, 0.5, 0.1, 0.4, 0.6, 0.6, 0.3, 0.6, 0.2, 0.0, 0.5],
    "Furniture, Metal and Plastic Products": [0.0, 0.1, 0.8, 0.0, 0.3, 0.7, 0.1, 0.5, 0.6, 0.6, 0.7, 0.0],
    "Repair of Motor Vehicles and Motorcycles": [0.1, 0.0, 0.7, 0.0, 0.6, 0.2, 0.1, 0.7, 0.7, 0.5, 0.0, 0.0],
    "Tourism and Hospitality":             [1.0, 0.0, 0.3, 0.3, 0.4, 0.5, 0.2, 1.0, 0.1, 0.3, 0.0, 0.0],
    "Wholesale and Retail Trade":          [0.1, 0.0, 0.6, 0.0, 0.3, 0.3, 0.2, 0.6, 1.0, 0.4, 0.0, 0.1],
}

# Monthly revenue seasonality per sector (Jan..Dec), from the seasonality notes in sector_profiles.md.
# Each row is rescaled to mean 1 at load time.
SEASONALITY = {
    "Coconut-Based Products":              [0.95, 0.95, 1.10, 1.15, 1.10, 0.95, 0.90, 0.90, 1.05, 1.05, 0.95, 0.95],
    "Tea (Ceylon Tea)":                    [0.90, 0.90, 1.05, 1.15, 1.15, 1.00, 0.95, 0.95, 1.00, 1.05, 1.00, 0.90],
    "Rubber and Rubber Products":          [1.05, 1.05, 0.90, 0.90, 0.95, 1.00, 1.00, 1.00, 1.05, 1.05, 1.00, 1.05],
    "Ship and Boat Building":              [1.05, 1.05, 1.05, 1.00, 0.90, 0.90, 0.95, 0.95, 1.00, 1.05, 1.05, 1.05],
    "Construction and Infrastructure":     [0.95, 1.00, 1.05, 1.00, 0.90, 0.90, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20],
    "Apparel and Textiles":                [1.05, 1.05, 1.05, 0.95, 0.90, 1.00, 1.05, 1.05, 1.05, 1.00, 0.95, 0.90],
    "Information and Communication":       [1.00, 1.00, 1.00, 1.05, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.95],
    "Transportation and Storage":          [1.10, 1.05, 1.00, 1.10, 0.95, 0.90, 0.95, 0.95, 0.95, 0.95, 1.00, 1.10],
    "Gems and Jewellery":                  [1.15, 1.10, 1.05, 1.00, 0.95, 0.85, 0.85, 0.95, 1.00, 0.95, 1.05, 1.10],
    "Food and Beverage Processing":        [0.95, 1.00, 1.10, 1.15, 1.00, 0.95, 0.95, 1.00, 1.00, 0.95, 0.95, 1.00],
    "Furniture, Metal and Plastic Products": [0.95, 1.00, 1.10, 1.10, 0.95, 0.90, 0.90, 0.95, 1.00, 1.00, 1.05, 1.10],
    "Repair of Motor Vehicles and Motorcycles": [0.95, 1.00, 1.10, 1.10, 1.00, 1.00, 0.95, 0.95, 0.95, 0.95, 1.00, 1.05],
    "Tourism and Hospitality":             [1.35, 1.30, 1.15, 0.95, 0.70, 0.75, 0.95, 1.05, 0.80, 0.80, 0.95, 1.25],
    "Wholesale and Retail Trade":          [0.95, 0.95, 1.10, 1.20, 1.00, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 1.10],
}

# Cost structure: variable-cost share of revenue and imported share of that cost.
VARIABLE_COST = {s: v for s, v in zip(SECTORS, [0.70, 0.66, 0.70, 0.68, 0.74, 0.70, 0.52, 0.64,
                                                0.66, 0.72, 0.70, 0.62, 0.58, 0.80])}

# Loan products: (share, min term, max term, repayment style, typical size as a share of annual revenue)
LOAN_TYPES = {
    "Working Capital":   (0.30, 12, 24, "amortising", (0.10, 0.35)),
    "Term Loan":         (0.24, 36, 84, "amortising", (0.20, 0.70)),
    "Overdraft":         (0.14, 12, 12, "interest_only", (0.05, 0.20)),
    "Project Loan":      (0.12, 48, 84, "grace_amortising", (0.30, 0.90)),
    "Trade Finance":     (0.10, 6, 12, "bullet_rollover", (0.10, 0.30)),
    "Equipment Finance": (0.10, 24, 60, "amortising", (0.15, 0.50)),
}
COLLATERAL = {  # (share, haircut volatility, advance cap LTV)
    "Property": (0.29, 0.10, 0.75), "Inventory": (0.14, 0.30, 0.60), "Machinery": (0.14, 0.25, 0.70),
    "Receivables": (0.12, 0.30, 0.70), "Vehicle": (0.11, 0.20, 0.80), "Personal Guarantee": (0.10, 0.0, np.nan),
    "Unsecured": (0.10, 0.0, np.nan),
}

# Calibration knobs, tuned by simulator/calibrate.py so that the simulated 12-month 90+ DPD rate follows
# the shape of the banking-sector NPL path (low 2016-18, rise 2019, moratoria 2020-21, peak 2022-23, fall).
CALIBRATION = {
    "buffer_months_median": 14.0,  # cash buffer at origination, in months of revenue (incl. owner's reserves)
    "drawings_share": 0.65,        # share of positive monthly surplus withdrawn by the owner
    "willingness_scale": 1.0,      # strength of the latent willingness-to-pay effect
    "macro_scale": 0.45,           # global multiplier on sector shock channels
    "idio_vol": 0.15,              # monthly volatility of the business-specific revenue shock
    "jump_rate": 0.010,            # monthly probability of a sudden business event (about 11% a year)
    "expense_rate": 0.04,          # monthly probability of an unexpected cash expense
    # Paid in full but after the due date. Judgement, not calibrated: no public Sri Lankan figure was found.
    "short_delay_base": -2.2,      # log-odds for an average borrower (about 10% of months)
    "short_delay_days": 6.0,       # mean days late, capped at 29
}
# Chosen by simulator/calibrate.py (grid search, 2 seeds x 10,000 businesses, log-squared error against
# calibrate.TARGET). Check run (14,000 businesses): 2016-2025 annual default incidence 2.4, 3.1, 3.9, 4.6,
# 3.3, 6.7, 11.7, 11.1, 6.0, 6.0 % versus targets 3.0, 3.0, 3.6, 4.6, 3.6, 4.6, 9.0, 10.0, 6.5, 4.5 %.
