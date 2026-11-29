"""Shared constants, taxonomies, color palettes, and geographic metadata."""

CPI_INDEX = {
    2021: 100.0,
    2022: 106.7,
    2023: 112.5,
    2024: 118.6,
    2025: 124.8,
}

EDU_YEARS = {
    "Not Literate": 0,
    "Literate (No Formal)": 0,
    "Literate (Others)": 0,
    "Below Primary": 3,
    "Primary": 5,
    "Middle": 8,
    "Secondary": 10,
    "Higher Secondary": 12,
    "Diploma/Certificate": 14,
    "Graduate": 15,
    "Post Graduate & Above": 17,
}

EDU_ORDER = [
    "Not Literate",
    "Literate (No Formal)",
    "Literate (Others)",
    "Below Primary",
    "Primary",
    "Middle",
    "Secondary",
    "Higher Secondary",
    "Diploma/Certificate",
    "Graduate",
    "Post Graduate & Above",
]

KEY_EDU_TIERS = [
    "Not Literate",
    "Primary",
    "Secondary",
    "Higher Secondary",
    "Diploma/Certificate",
    "Graduate",
    "Post Graduate & Above",
]

CAREER_BINS = [0, 5, 15, 25, 40, 60]
CAREER_LABELS = [
    "Entry (0-4 yrs)",
    "Early (5-14 yrs)",
    "Mid-Career (15-24 yrs)",
    "Senior (25-39 yrs)",
    "Veteran (40+ yrs)",
]

HOURS_BINS = [10, 35, 49, 61, 101]
HOURS_LABELS = [
    "Part-Time (10-34h)",
    "Standard (35-48h)",
    "Extended (49-60h)",
    "Overtime (>60h)",
]

DAY_HOUR_COLS = [f"Day{i}_Hours" for i in range(1, 8)]

PALETTE = {
    "navy": "#1f4e78",
    "blue": "#2b5c8f",
    "sky": "#5c9bd6",
    "orange": "#d95f02",
    "amber": "#e68a47",
    "green": "#2e8b57",
    "red": "#c0392b",
    "slate": "#475569",
}

CLEANING_FUNNEL = [
    {"Step": "1. All Surveyed Citizens (2021-2025)", "Remaining": 2833966, "Pct_Raw": 100.00},
    {"Step": "2. Working-Age Citizens (Age 15-65)", "Remaining": 2025889, "Pct_Raw": 71.49},
    {"Step": "3. Active Salaried Earners (Salary > 0)", "Remaining": 301065, "Pct_Raw": 10.62},
    {"Step": "4. Valid Weekly Work Hours (10-100 hrs)", "Remaining": 296888, "Pct_Raw": 10.48},
    {"Step": "5. Male & Female Workers (Excl. 9 Sparse)", "Remaining": 296879, "Pct_Raw": 10.48},
    {"Step": "6. Final Clean Sample (1%-99% Outlier Trim)", "Remaining": 290952, "Pct_Raw": 10.27},
]

BENCHMARK_STATES = [
    "Delhi",
    "Karnataka",
    "Telangana",
    "Maharashtra",
    "Kerala",
    "Tamil Nadu",
    "Bihar",
    "Gujarat",
    "West Bengal",
    "Uttar Pradesh",
]

STATE_COORDS = {
    "Andaman & Nicobar Islands": (11.67, 92.74),
    "Andhra Pradesh": (15.91, 79.74),
    "Arunachal Pradesh": (28.22, 94.73),
    "Assam": (26.20, 92.94),
    "Bihar": (25.10, 85.31),
    "Chandigarh": (30.73, 76.78),
    "Chhattisgarh": (21.27, 81.87),
    "Dadra & Nagar Haveli and Daman & Diu": (20.30, 72.90),
    "Delhi": (28.61, 77.21),
    "Goa": (15.30, 74.12),
    "Gujarat": (22.26, 71.19),
    "Haryana": (29.06, 76.09),
    "Himachal Pradesh": (31.10, 77.17),
    "Jammu & Kashmir": (33.78, 76.58),
    "Jharkhand": (23.61, 85.28),
    "Karnataka": (15.32, 75.71),
    "Kerala": (10.85, 76.27),
    "Ladakh": (34.15, 77.58),
    "Lakshadweep": (10.57, 72.64),
    "Madhya Pradesh": (22.97, 78.66),
    "Maharashtra": (19.75, 75.71),
    "Manipur": (24.66, 93.91),
    "Meghalaya": (25.47, 91.37),
    "Mizoram": (23.16, 92.94),
    "Nagaland": (26.16, 94.56),
    "Odisha": (20.95, 85.10),
    "Puducherry": (11.94, 79.81),
    "Punjab": (31.15, 75.34),
    "Rajasthan": (27.02, 74.22),
    "Sikkim": (27.53, 88.51),
    "Tamil Nadu": (11.13, 78.66),
    "Telangana": (18.11, 79.02),
    "Tripura": (23.94, 91.99),
    "Uttar Pradesh": (26.85, 80.95),
    "Uttarakhand": (30.07, 79.02),
    "West Bengal": (22.99, 87.85),
}
