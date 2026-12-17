"""A dirty three-table customer database with known ground truth.

Defects injected on purpose: near-duplicate entities (typos, initials, case
and spacing, alternative city names, differently formatted phones), exact
duplicate rows, invalid ages / e-mails / dates, foreign-key violations,
income outliers, and MCAR / MAR / MNAR missingness. The returned ``truth``
dictionary records the entity id of every row and the clean numeric values,
so cleaning steps can be scored rather than eyeballed.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

CITY_VARIANTS = {
    "Bengaluru": ["Bangalore", "BENGALURU", "Bengluru", " Bangalore "],
    "Chennai": ["Madras", "CHENNAI", "Chenai"],
    "Delhi": ["New Delhi", "DELHI", " Delhi ", "Dilli"],
    "Hyderabad": ["HYDERABAD", "Hyd", "Hyderbad"],
    "Kolkata": ["Calcutta", "KOLKATA", "Kolkatta"],
    "Mumbai": ["Bombay", "MUMBAI", "Mumbay"],
    "Pune": ["Poona", "PUNE", "Puna"],
    "Jaipur": ["JAIPUR", "Jaypur"],
    "Kochi": ["Cochin", "KOCHI", "Kochin"],
    "Lucknow": ["LUCKNOW", "Lakhnau"],
}
CITY_ALIASES = {v.strip().lower(): c for c, vs in CITY_VARIANTS.items() for v in vs + [c]}

FIRST = ["Aarav", "Aditi", "Akshay", "Ananya", "Arjun", "Diya", "Ishaan", "Kavya", "Kabir", "Meera",
         "Nikhil", "Nisha", "Pooja", "Pranav", "Priya", "Rahul", "Rohan", "Saanvi", "Sahil", "Shreya",
         "Tanvi", "Varun", "Vikram", "Zoya", "Harsh", "Riya", "Dev", "Anjali"]
LAST = ["Agarwal", "Banerjee", "Bose", "Das", "Desai", "Gupta", "Iyer", "Jain", "Joshi", "Kapoor",
        "Khan", "Kulkarni", "Mehta", "Menon", "Mishra", "Nair", "Patel", "Rao", "Reddy", "Sen",
        "Shah", "Sharma", "Singh", "Sinha", "Tiwari", "Verma"]


def _phone_variant(p: str, rng) -> str:
    return [p, f"+91 {p[:5]} {p[5:]}", f"91-{p[:3]}-{p[3:6]}-{p[6:]}", f"({p[:3]}) {p[3:6]}-{p[6:]}",
            f" {p[:5]}-{p[5:]} "][int(rng.integers(5))]


def _drop_char(s: str, rng) -> str:
    if len(s) < 4:
        return s
    k = int(rng.integers(1, len(s) - 1))
    return s[:k] + s[k + 1:]


def _name_variant(name: str, rng) -> str:
    first, last = name.split(" ", 1)
    return [f"{first[0]}. {last}", f"{_drop_char(first, rng)} {last}", f"{first} {last[0]}.",
            f"  {first.lower()}   {last.lower()} ", f"{first} {_drop_char(last, rng)}", name.upper()][int(rng.integers(6))]


def _email_variant(email: str, rng) -> str:
    local, domain = email.split("@")
    return [email.upper(), f" {email} ", f"{_drop_char(local, rng)}@{domain}",
            f"{local.replace('.', '')}@{domain}", email][int(rng.integers(5))]


def make_customer_database(n_entities: int = 5000, n_near_dups: int = 600, seed: int = 11):
    rng = np.random.default_rng(seed)
    cities = list(CITY_VARIANTS)
    rows = []
    for i in range(n_entities):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        dob = pd.Timestamp("1950-01-01") + pd.Timedelta(days=int(rng.integers(0, 20_000)))
        rows.append(dict(
            customer_id=f"C{i:06d}", name=name, dob=dob.strftime("%Y-%m-%d"),
            age=int((pd.Timestamp("2026-01-01") - dob).days // 365.2425),
            city=str(rng.choice(cities)), phone=f"{int(rng.integers(6_000_000_000, 9_999_999_999))}",
            email=f"{re.sub('[^a-z]+', '.', name.lower())}.{i:04d}@example.in",
            annual_income=float(np.round(np.exp(rng.normal(np.log(800_000), 0.6)), -2)),
            household_size=int(rng.integers(1, 8)),
            signup_date=(pd.Timestamp("2016-01-01") + pd.Timedelta(days=int(rng.integers(0, 3600)))).strftime("%Y-%m-%d")))
    base = pd.DataFrame(rows)
    entity = [f"E{i:06d}" for i in range(n_entities)]

    dups = []
    for j, src in enumerate(rng.choice(n_entities, n_near_dups, replace=False)):
        r = base.iloc[int(src)].copy()
        r["customer_id"] = f"C{n_entities + j:06d}"
        r["name"] = _name_variant(r["name"], rng)
        r["city"] = str(rng.choice(CITY_VARIANTS[r["city"]] + [r["city"]]))
        r["phone"] = _phone_variant(r["phone"], rng)
        r["email"] = _email_variant(r["email"], rng)
        if rng.random() < 0.1:                       # off-by-a-few-days birth date
            r["dob"] = (pd.Timestamp(r["dob"]) + pd.Timedelta(days=int(rng.choice([-1, 1, 7])))).strftime("%Y-%m-%d")
        dups.append(r)
        entity.append(entity[int(src)])
    full = pd.concat([base, pd.DataFrame(dups)], ignore_index=True)

    exact = rng.choice(len(full), 15, replace=False)  # exact duplicate rows
    full = pd.concat([full, full.iloc[exact]], ignore_index=True)
    entity = np.array(entity + [entity[k] for k in exact])
    clean_numeric = full[["age", "annual_income", "household_size"]].to_numpy(float).copy()

    dirty = full.copy()
    n = len(dirty)
    for idx in rng.choice(n, int(0.2 * n), replace=False):           # formatting noise everywhere
        dirty.at[idx, "city"] = str(rng.choice(CITY_VARIANTS[full.at[idx, "city"].strip()]
                                               if full.at[idx, "city"].strip() in CITY_VARIANTS else [full.at[idx, "city"]]))
    for idx in rng.choice(n, int(0.15 * n), replace=False):
        dirty.at[idx, "phone"] = _phone_variant(re.sub(r"\D", "", full.at[idx, "phone"])[-10:], rng)
    bad = rng.choice(n, 16, replace=False)
    dirty.loc[bad[:8], "age"] = rng.choice([130, 150, 210], 8)
    dirty.loc[bad[8:], "age"] = rng.choice([-5, -1], 8)
    dirty.loc[rng.choice(n, 25, replace=False), "annual_income"] *= rng.uniform(12, 35, 25)
    dirty.loc[rng.choice(n, 10, replace=False), "email"] = "not-an-email"
    bad = rng.choice(n, 12, replace=False)
    dirty.loc[bad[:6], "signup_date"] = "31-31-2024"
    dirty.loc[bad[6:], "dob"] = "not-a-date"

    city_now = dirty["city"].str.strip().str.lower().map(CITY_ALIASES)
    masks = {
        "MCAR_phone": rng.random(n) < 0.05,
        "MAR_household_size": rng.random(n) < np.where(city_now.isin(["Delhi", "Mumbai", "Kolkata"]), 0.16, 0.03),
        "MNAR_annual_income": rng.random(n) < np.where(clean_numeric[:, 1] >= np.quantile(clean_numeric[:, 1], .75), .25, .03),
    }
    dirty.loc[masks["MCAR_phone"], "phone"] = np.nan
    dirty.loc[masks["MAR_household_size"], "household_size"] = np.nan
    dirty.loc[masks["MNAR_annual_income"], "annual_income"] = np.nan

    m = 4000
    tx = pd.DataFrame({
        "transaction_id": [f"T{i:07d}" for i in range(m)],
        "customer_id": rng.choice(dirty.customer_id.unique(), m).astype(object),
        "transaction_date": (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, m), unit="D")).strftime("%Y-%m-%d"),
        "amount": np.round(np.exp(rng.normal(np.log(1800), 0.9, m)), 2),
        "channel": rng.choice(["online", "store", "mobile"], m, p=[.5, .3, .2]),
    })
    tx.loc[rng.choice(m, 15, replace=False), "customer_id"] = "C_UNKNOWN"
    tx.loc[rng.choice(m, 15, replace=False), "amount"] *= -1
    tx.loc[rng.choice(m, 15, replace=False), "amount"] *= rng.uniform(20, 80, 15)
    tx.loc[rng.choice(m, 8, replace=False), "transaction_date"] = "bad-date"

    k = 2000
    src = rng.choice(len(full), k)
    contacts = pd.DataFrame({"contact_id": [f"K{i:06d}" for i in range(k)],
                             "customer_id": full.customer_id.to_numpy()[src].astype(object),
                             "phone": full.phone.to_numpy()[src], "source": rng.choice(["crm", "support", "branch"], k)})
    contacts.loc[rng.choice(k, 10, replace=False), "customer_id"] = "C_MISSING"

    groups = pd.Series(np.arange(len(entity))).groupby(entity).agg(list)
    duplicate_pairs = sorted((int(i), int(j)) for idx in groups if len(idx) > 1
                             for a, i in enumerate(idx) for j in idx[a + 1:])
    truth = {"entity_ids": entity, "duplicate_pairs": np.array(duplicate_pairs, dtype=int).reshape(-1, 2),
             "clean_numeric": clean_numeric, "missing_masks": masks}
    return dirty, tx, contacts, truth
