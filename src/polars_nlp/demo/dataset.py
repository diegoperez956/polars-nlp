"""Synthetic demo dataset for polars-nlp."""

from __future__ import annotations

import datetime

import polars as pl


def build_demo_dataframe() -> pl.DataFrame:
    """Build a ~60-row synthetic people dataset."""
    records = [
        ("Alice", "Johnson", 29, "White", "1996-08-14", "New York", 72000.0),
        ("Bob", "Smith", 45, "Black", "1980-11-02", "Chicago", 95000.0),
        ("Carlos", "Garcia", 34, "Hispanic", "1991-05-21", "Houston", 68000.0),
        ("Diana", "Chen", 27, "Asian", "1998-12-03", "San Francisco", 89000.0),
        ("Elena", "Williams", 52, "White", "1973-03-17", "Boston", 110000.0),
        ("Frank", "Brown", 38, "Black", "1987-09-09", "Atlanta", 78000.0),
        ("Grace", "Kim", 31, "Asian", "1994-06-25", "Seattle", 102000.0),
        ("Henry", "Martinez", 41, "Hispanic", "1984-01-30", "Phoenix", 71000.0),
        ("Iris", "Davis", 24, "White", "2001-07-11", "Denver", 55000.0),
        ("James", "Wilson", 56, "Black", "1969-10-22", "Detroit", 88000.0),
        ("Karen", "Lee", 33, "Asian", "1992-04-08", "Portland", 93000.0),
        ("Luis", "Rodriguez", 47, "Hispanic", "1978-08-15", "Miami", 76000.0),
        ("Maria", "Anderson", 29, "White", "1996-12-01", "Austin", 64000.0),
        ("Nathan", "Taylor", 36, "Black", "1989-02-14", "Dallas", 82000.0),
        ("Olivia", "Nguyen", 28, "Asian", "1997-09-19", "San Jose", 97000.0),
        ("Pablo", "Hernandez", 43, "Hispanic", "1982-06-07", "Los Angeles", 73000.0),
        ("Quinn", "Thomas", 25, "White", "2000-11-28", "Minneapolis", 58000.0),
        ("Rachel", "Jackson", 39, "Black", "1986-03-12", "Philadelphia", 85000.0),
        ("Satoshi", "Tanaka", 30, "Asian", "1995-10-05", "Honolulu", 91000.0),
        ("Teresa", "Lopez", 50, "Hispanic", "1975-07-23", "San Antonio", 69000.0),
        ("Uma", "Moore", 26, "White", "1999-05-16", "Nashville", 61000.0),
        ("Victor", "White", 44, "Black", "1981-12-09", "Baltimore", 79000.0),
        ("Wendy", "Park", 32, "Asian", "1993-08-21", "Irvine", 98000.0),
        ("Xavier", "Gonzalez", 37, "Hispanic", "1988-04-03", "Tucson", 67000.0),
        ("Yuki", "Sato", 23, "Asian", "2002-01-17", "Sacramento", 54000.0),
        ("Zara", "Thompson", 48, "White", "1977-06-30", "Raleigh", 92000.0),
        ("Aaron", "Harris", 35, "Black", "1990-09-14", "Charlotte", 77000.0),
        ("Bianca", "Flores", 42, "Hispanic", "1983-02-26", "El Paso", 70000.0),
        ("Caleb", "Robinson", 22, "White", "2003-11-08", "Columbus", 48000.0),
        ("Destiny", "Clark", 40, "Black", "1985-07-19", "Memphis", 83000.0),
        ("Ethan", "Yamamoto", 28, "Asian", "1997-03-22", "Oakland", 94000.0),
        ("Fatima", "Ramirez", 46, "Hispanic", "1979-10-11", "Albuquerque", 72000.0),
        ("George", "Lewis", 55, "White", "1970-04-05", "Louisville", 105000.0),
        ("Hannah", "Walker", 31, "Black", "1994-01-28", "Kansas City", 80000.0),
        ("Ian", "Patel", 26, "Asian", "1999-08-13", "Fremont", 87000.0),
        ("Julia", "Cruz", 38, "Hispanic", "1987-12-20", "Fresno", 66000.0),
        ("Kyle", "Allen", 33, "White", "1992-06-06", "Omaha", 74000.0),
        ("Lena", "Scott", 49, "Black", "1976-09-01", "Newark", 90000.0),
        ("Ming", "Wang", 24, "Asian", "2001-05-14", "Cupertino", 96000.0),
        ("Nina", "Morales", 36, "Hispanic", "1989-11-27", "Laredo", 63000.0),
        ("Oscar", "Young", 53, "White", "1972-02-10", "Pittsburgh", 99000.0),
        ("Priya", "Gupta", 27, "Asian", "1998-07-08", "Edison", 88000.0),
        ("Rosa", "Perez", 44, "Hispanic", "1981-04-16", "Bakersfield", 65000.0),
        ("Sam", "King", 30, "Black", "1995-12-23", "Milwaukee", 76000.0),
        ("Tara", "Wright", 21, "White", "2004-03-07", "Madison", 45000.0),
        ("Uri", "Nakamura", 39, "Asian", "1986-10-18", "Bellevue", 101000.0),
        ("Vera", "Santos", 51, "Hispanic", "1974-08-29", "Riverside", 71000.0),
        ("Will", "Adams", 34, "Black", "1991-01-04", "Richmond", 81000.0),
        ("Xena", "Hall", 43, "White", "1982-07-15", "Boise", 86000.0),
        ("Yolanda", "Reyes", 29, "Hispanic", "1996-06-22", "Corpus Christi", 59000.0),
    ]

    first_names = [r[0] for r in records]
    last_names = [r[1] for r in records]
    ages = [r[2] for r in records]
    ethnicities = [r[3] for r in records]
    dobs = [datetime.date.fromisoformat(r[4]) for r in records]
    cities = [r[5] for r in records]
    salaries = [r[6] for r in records]
    # created_at: some datetime in 2024-2025
    created_ats = [
        datetime.datetime(2024, (i % 12) + 1, (i % 28) + 1, 10, 30) for i in range(len(records))
    ]

    return pl.DataFrame(
        {
            "first_name": first_names,
            "last_name": last_names,
            "age": ages,
            "ethnicity": ethnicities,
            "date_of_birth": dobs,
            "city": cities,
            "salary": salaries,
            "created_at": created_ats,
        }
    )
