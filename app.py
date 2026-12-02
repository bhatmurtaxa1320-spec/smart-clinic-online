"""Smart Clinic Management & Analytics System  (single-file Flask app)

Everything lives in this one file: the pages (HTML), the styling (CSS),
the data logic (Pandas + NumPy) and the charts (Matplotlib + Seaborn).
The 1,000 sample records are stored inside this file and are written to
data/clinic_dataset_1000.csv the first time the app starts.

Run online (Render, Railway, ...):   gunicorn app:app
Run on your own computer:            python app.py
"""
import base64
import io
import os
import re
import tempfile
import threading
import zlib
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

import matplotlib

matplotlib.use("Agg")  # draw charts without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from flask import (Flask, Response, abort, flash, redirect, render_template,
                   request, url_for)
from jinja2 import DictLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=None)
app.secret_key = os.environ.get("SECRET_KEY", "smart-clinic-dev-key-change-me")


def _pick_data_dir():
    """Use ./data (or $DATA_DIR). If that folder is read-only, fall back to a temp folder."""
    wanted = os.environ.get("DATA_DIR") or os.path.join(BASE_DIR, "data")
    try:
        os.makedirs(wanted, exist_ok=True)
        with tempfile.TemporaryFile(dir=wanted):
            pass
        return wanted
    except OSError:
        fallback = os.path.join(tempfile.gettempdir(), "smart_clinic_data")
        os.makedirs(fallback, exist_ok=True)
        return fallback


DATA_PATH = os.path.join(_pick_data_dir(), "clinic_dataset_1000.csv")
CHARTS = {}  # chart name -> PNG bytes (filled by the charts section)


def ensure_data():
    """First start: write the built-in sample dataset to the CSV file."""
    if not os.path.exists(DATA_PATH):
        raw = zlib.decompress(base64.b64decode("".join(SEED_B64)))
        with open(DATA_PATH, "wb") as f:
            f.write(raw)


# ==========================================================================
# 1. DATA LAYER  (CSV + Pandas + NumPy)
# ==========================================================================

COLUMNS = [
    "Patient_ID", "Patient_Name", "Age", "Gender", "Contact", "Blood_Group",
    "Medical_History", "Appointment_ID", "Doctor_Name", "Appointment_Date",
    "Appointment_Time", "Appointment_Status", "Bill_ID", "Treatment",
    "Amount_USD", "Payment_Status",
]

BLOOD_GROUPS = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
GENDERS = ["Male", "Female", "Other"]
STATUSES = ["Scheduled", "Pending", "Completed", "Cancelled"]
PAYMENT_STATUSES = ["Paid", "Pending", "Failed"]
TIME_SLOTS = [f"{h:02d}:{m:02d}" for h in range(8, 17) for m in (0, 30)]  # 08:00 .. 16:30
FILTER_KEYS = ["q", "doctor", "status", "payment", "treatment", "date_from", "date_to"]

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'\-]{1,59}$")
PHONE_RE = re.compile(r"^[0-9+\-\s]{7,20}$")

_lock = threading.Lock()  # one writer at a time (CSV prototype)


# --------------------------------------------------------------------------
# Load / save
# --------------------------------------------------------------------------
def load():
    """Read the CSV and clean it: trim spaces, fix types, fill blanks."""
    df = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    df = df.apply(lambda col: col.str.strip())
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce").fillna(0).astype(int)
    df["Amount_USD"] = pd.to_numeric(df["Amount_USD"], errors="coerce").fillna(0.0)
    df["Medical_History"] = df["Medical_History"].replace("", "None")
    return df[COLUMNS]


def save(df):
    """Write the CSV safely (temp file, then replace)."""
    folder = os.path.dirname(DATA_PATH)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".csv")
    os.close(fd)
    df[COLUMNS].to_csv(tmp, index=False)
    os.replace(tmp, DATA_PATH)


def data_version():
    return os.path.getmtime(DATA_PATH)


def _next_id(series, prefix, start):
    nums = pd.to_numeric(series.str.extract(r"(\d+)$")[0], errors="coerce")
    top = nums.max()
    return f"{prefix}-{int(top) + 1 if pd.notna(top) else start}"


# --------------------------------------------------------------------------
# Lists used by forms and filters
# --------------------------------------------------------------------------
def doctor_list(df):
    return sorted(df["Doctor_Name"].unique())


def standard_prices(df):
    """Typical price per treatment (median of existing bills)."""
    med = df.groupby("Treatment")["Amount_USD"].median()
    return {t: float(np.round(v, 2)) for t, v in med.items()}


def conditions(df):
    return sorted(df["Medical_History"].unique())


# --------------------------------------------------------------------------
# Add patient (with validation)
# --------------------------------------------------------------------------
def validate_new(form, df):
    f = {k: (form.get(k) or "").strip() for k in [
        "name", "age", "gender", "contact", "blood_group", "history", "doctor",
        "date", "time", "treatment", "amount", "status", "payment"]}
    errors = {}

    if not NAME_RE.match(f["name"]):
        errors["name"] = "Enter a valid name (letters only, 2-60 characters)."

    try:
        age = int(f["age"])
        if not 1 <= age <= 120:
            raise ValueError
    except ValueError:
        age = None
        errors["age"] = "Age must be a number between 1 and 120."

    if f["gender"] not in GENDERS:
        errors["gender"] = "Choose a gender."
    if not PHONE_RE.match(f["contact"]):
        errors["contact"] = "Enter a valid contact number (digits, + or -)."
    if f["blood_group"] not in BLOOD_GROUPS:
        errors["blood_group"] = "Choose a blood group."
    if len(f["history"]) > 60:
        errors["history"] = "Keep the medical history under 60 characters."
    if f["doctor"] not in doctor_list(df):
        errors["doctor"] = "Choose a doctor."

    prices = standard_prices(df)
    if f["treatment"] not in prices:
        errors["treatment"] = "Choose a treatment."

    try:
        app_date=datetime.strptime(f["date"],"%Y-%m-%d").date()
        if app_date < datetime.date.today():
            errors["date"]="Appointment date cannot be in the past"
    except ValueError:
        errors["date"] = "Choose a valid appointment date."
    if f["time"] not in TIME_SLOTS:
        errors["time"] = "Choose a time slot."
    if f["status"] not in STATUSES:
        errors["status"] = "Choose an appointment status."
    if f["payment"] not in PAYMENT_STATUSES:
        errors["payment"] = "Choose a payment status."

    amount = None
    if f["amount"] == "" and f["treatment"] in prices:
        amount = prices[f["treatment"]]
    elif f["amount"] != "":
        try:
            amount = float(f["amount"])
            if not 0 < amount <= 100000:
                raise ValueError
        except ValueError:
            errors["amount"] = "Amount must be a positive number."

    # Same doctor, same day, same slot is a clash (unless the old one is cancelled).
    if not errors:
        clash = df[(df["Doctor_Name"] == f["doctor"]) & (df["Appointment_Date"] == f["date"])
                   & (df["Appointment_Time"] == f["time"]) & (df["Appointment_Status"] != "Cancelled")]
        if len(clash):
            errors["time"] = f"{f['doctor']} already has an appointment at {f['time']} on that date."

    if errors:
        return None, errors, f

    record = {
        "Patient_ID": _next_id(df["Patient_ID"], "P", 1000),
        "Patient_Name": f["name"].title() if f["name"].islower() else f["name"],
        "Age": age,
        "Gender": f["gender"],
        "Contact": f["contact"],
        "Blood_Group": f["blood_group"],
        "Medical_History": f["history"] or "None",
        "Appointment_ID": _next_id(df["Appointment_ID"], "APT", 5000),
        "Doctor_Name": f["doctor"],
        "Appointment_Date": f["date"],
        "Appointment_Time": f["time"],
        "Appointment_Status": f["status"],
        "Bill_ID": _next_id(df["Bill_ID"], "BLL", 9000),
        "Treatment": f["treatment"],
        "Amount_USD": amount,
        "Payment_Status": f["payment"],
    }
    return record, {}, f


def add_patient_record(form):
    """Validate and append one patient. Returns (record, errors, cleaned_form)."""
    with _lock:
        df = load()
        record, errors, cleaned = validate_new(form, df)
        if record:
            df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
            save(df)
        return record, errors, cleaned


def get_patient(pid):
    df = load()
    row = df[df["Patient_ID"] == pid]
    return row.iloc[0].to_dict() if len(row) else None


def update_statuses(pid, status, payment):
    if status not in STATUSES or payment not in PAYMENT_STATUSES:
        return False
    with _lock:
        df = load()
        mask = df["Patient_ID"] == pid
        if not mask.any():
            return False
        df.loc[mask, "Appointment_Status"] = status
        df.loc[mask, "Payment_Status"] = payment
        save(df)
    return True


def delete_patient_record(pid):
    with _lock:
        df = load()
        mask = df["Patient_ID"] == pid
        if not mask.any():
            return False
        save(df[~mask])
    return True


# --------------------------------------------------------------------------
# Search / filter / sort
# --------------------------------------------------------------------------
def filter_df(df, q="", doctor="", status="", payment="", treatment="",
              date_from="", date_to=""):
    out = df
    if q:
        # Text search covers the patient's own fields; doctor/treatment use the dropdowns.
        hay = (out["Patient_ID"] + " " + out["Patient_Name"] + " " + out["Contact"] + " "
               + out["Appointment_ID"] + " " + out["Bill_ID"] + " "
               + out["Medical_History"]).str.lower()
        out = out[hay.str.contains(q.lower(), regex=False)]
    if doctor:
        out = out[out["Doctor_Name"] == doctor]
    if status:
        out = out[out["Appointment_Status"] == status]
    if payment:
        out = out[out["Payment_Status"] == payment]
    if treatment:
        out = out[out["Treatment"] == treatment]
    if date_from:
        out = out[out["Appointment_Date"] >= date_from]
    if date_to:
        out = out[out["Appointment_Date"] <= date_to]
    return out


def newest_patients_first(df):
    n = pd.to_numeric(df["Patient_ID"].str.extract(r"(\d+)$")[0], errors="coerce")
    return df.assign(_n=n).sort_values("_n", ascending=False).drop(columns="_n")


def latest_appointments_first(df):
    return df.sort_values(["Appointment_Date", "Appointment_Time"], ascending=False)


def paginate(df, page, per_page=20):
    total = len(df)
    pages = max(1, -(-total // per_page))
    page = min(max(page, 1), pages)
    start = (page - 1) * per_page
    return df.iloc[start:start + per_page], page, pages, total


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def kpis(df):
    paid = df.loc[df["Payment_Status"] == "Paid", "Amount_USD"].sum()
    pending = df.loc[df["Payment_Status"] == "Pending", "Amount_USD"].sum()
    failed = df.loc[df["Payment_Status"] == "Failed", "Amount_USD"].sum()
    ages = df["Age"].to_numpy()
    return {
        "patients": int(df["Patient_ID"].nunique()),
        "appointments": int(len(df)),
        "completed": int((df["Appointment_Status"] == "Completed").sum()),
        "upcoming": int(df["Appointment_Status"].isin(["Scheduled", "Pending"]).sum()),
        "cancelled": int((df["Appointment_Status"] == "Cancelled").sum()),
        "doctors": int(df["Doctor_Name"].nunique()),
        "billed": float(df["Amount_USD"].sum()),
        "collected": float(paid),
        "pending_amt": float(pending),
        "failed_amt": float(failed),
        "avg_age": float(np.round(ages.mean(), 1)) if len(ages) else 0.0,
        "median_age": float(np.median(ages)) if len(ages) else 0.0,
    }


def doctor_summary(df):
    """One row per doctor: patients, status counts and money."""
    status = (pd.crosstab(df["Doctor_Name"], df["Appointment_Status"])
              .reindex(columns=STATUSES, fill_value=0))
    out = pd.DataFrame({"Patients": df.groupby("Doctor_Name")["Patient_ID"].nunique()})
    out = out.join(status)
    out["Billed"] = df.groupby("Doctor_Name")["Amount_USD"].sum()
    out["Collected"] = df[df["Payment_Status"] == "Paid"].groupby("Doctor_Name")["Amount_USD"].sum()
    out = out.fillna(0).sort_values("Patients", ascending=False)
    out.index.name = "Doctor"
    return out.reset_index()


# ==========================================================================
# 2. CHARTS  (Matplotlib + Seaborn)
# ==========================================================================

CHART_NAMES = [
    "patients_by_doctor", "monthly_visits", "appointment_status",
    "age_distribution", "revenue_by_treatment", "doctor_treatment_heatmap",
]

BLUE = "#2a78d6"      # single-series colour
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e7e6e2"

_chart_lock = threading.Lock()
_built_for = None


def _style():
    sns.set_theme(style="white")
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig, name):
    """Keep each chart as PNG bytes in memory (no static folder needed)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    CHARTS[name] = buf.getvalue()


def _hbar(df_counts, name, xlabel, money=False):
    """Horizontal bar chart, largest at the top, value written on each bar."""
    s = df_counts.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    pad = s.max() * 0.015
    for y, v in enumerate(s.values):
        ax.text(v + pad, y, f"${v:,.0f}" if money else f"{v:,}", va="center", color=INK)
    ax.set_xlim(0, s.max() * 1.12)
    _save(fig, name)


def build_all(df):
    _style()

    # 1. Patients per doctor
    _hbar(df.groupby("Doctor_Name")["Patient_ID"].nunique(),
          "patients_by_doctor", "Patients")

    # 2. Appointments per month (trend)
    dates = pd.to_datetime(df["Appointment_Date"])
    monthly = dates.dt.to_period("M").value_counts()
    full = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    monthly = monthly.reindex(full, fill_value=0).sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(monthly))
    ax.plot(x, monthly.values, color=BLUE, linewidth=2, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1.5)
    step = 2 if len(x) > 8 else 1
    ax.set_xticks(x[::step])
    ax.set_xticklabels([p.strftime("%b %y") for p in monthly.index[::step]])
    ax.set_ylabel("Appointments")
    ax.set_ylim(0, monthly.max() * 1.2)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    peak = int(np.argmax(monthly.values))
    ax.annotate(f"Peak: {monthly.values[peak]} ({monthly.index[peak].strftime('%b %y')})",
                (peak, monthly.values[peak]), textcoords="offset points", xytext=(0, 9),
                ha="center", color=INK)
    _save(fig, "monthly_visits")

    # 3. Appointment status
    counts = df["Appointment_Status"].value_counts().reindex(STATUSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(counts.index, counts.values, color=BLUE, width=0.55)
    ax.set_ylabel("Appointments")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for i, v in enumerate(counts.values):
        ax.text(i, v + counts.max() * 0.015, f"{v:,}", ha="center", color=INK)
    ax.set_ylim(0, counts.max() * 1.12)
    _save(fig, "appointment_status")

    # 4. Age distribution (Seaborn histogram, 5-year bins made with NumPy)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(15, 90, 5)
    sns.histplot(df["Age"], bins=bins, color=BLUE, edgecolor="white", linewidth=1.5, ax=ax)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Patients")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    _save(fig, "age_distribution")

    # 5. Revenue collected by treatment
    paid = df[df["Payment_Status"] == "Paid"].groupby("Treatment")["Amount_USD"].sum()
    _hbar(paid, "revenue_by_treatment", "Revenue collected (USD)", money=True)

    # 6. Doctor x treatment heatmap (Seaborn)
    table = pd.crosstab(df["Doctor_Name"], df["Treatment"])
    table.columns = [c.replace(" ", "\n", 1) for c in table.columns]  # two-line labels
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.heatmap(table, annot=True, fmt="d", annot_kws={"fontsize": 10},
                cmap=sns.light_palette(BLUE, as_cmap=True),
                linewidths=2, linecolor="white", cbar=False, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=8.5, rotation=0)
    ax.tick_params(axis="y", labelsize=9.5, rotation=0)
    _save(fig, "doctor_treatment_heatmap")


def ensure_charts(df, version):
    """Rebuild the charts only when the CSV changed since the last build."""
    global _built_for
    with _chart_lock:
        if _built_for != version or len(CHARTS) < len(CHART_NAMES):
            build_all(df)
            _built_for = version


# ==========================================================================
# 3. FLASK APP  (pages and routes)
# ==========================================================================

# ---- Landing page content ------------------------------------------------
PROJECT = {
    "title": "Smart Clinic Management & Analytics System",
    "tagline": "Patient records, appointments, billing and health data analytics, all in one place.",
}

MODULES = [
    {"icon": "🗂️", "name": "Patient Records", "link": "patients",
     "desc": "Search, view and add patients with their history and contact details."},
    {"icon": "📅", "name": "Appointments", "link": "appointments",
     "desc": "Book appointments, filter by doctor, status or date, and avoid clashes."},
    {"icon": "💳", "name": "Billing", "link": "billing",
     "desc": "Bills, payment status and revenue totals for every visit."},
    {"icon": "📊", "name": "Health Data Analytics", "link": "analytics",
     "desc": "Pandas, NumPy, Matplotlib and Seaborn charts built from the clinic data."},
]

TECH = ["Python", "Flask", "HTML", "CSS", "NumPy", "Pandas", "Matplotlib", "Seaborn"]

ABOUT = {
    "name": "Murtaza Bhat",
    "role": "B.Com Student & Aspiring Data Analyst",
    "college": "Islamia College",
    "grad": "2028",
    "bio": ("I am pursuing B.Com at Islamia College (expected graduation 2028). "
            "Alongside commerce I am learning data analysis with Python, and this "
            "project applies it to a real clinic problem."),
    "skills": ["Python", "NumPy", "Pandas", "Seaborn", "Matplotlib"],
    "languages": ["English", "Urdu"],
    "email": "bhatmurtaxa1320@gmail.com",
    "phone": "9186148828",
}


# ---- Helpers -------------------------------------------------------------
@app.context_processor
def inject_globals():
    def chart_url(name):
        return url_for("chart", name=name, v=int(data_version()))
    return {"chart_url": chart_url, "STATUSES": STATUSES,
            "PAYMENT_STATUSES": PAYMENT_STATUSES}


def get_filters():
    """Only the filters the user actually filled in."""
    found = {k: request.args.get(k, "").strip() for k in FILTER_KEYS}
    return {k: v for k, v in found.items() if v}


def get_page():
    try:
        return int(request.args.get("page", 1))
    except ValueError:
        return 1


def listing(sorter):
    """Shared logic for the Patients / Appointments / Billing tables."""
    df = load()
    f = get_filters()
    filtered = filter_df(df, **f)
    page_df, page, pages, total = paginate(sorter(filtered), get_page())
    return {
        "rows": page_df.to_dict("records"), "f": f, "page": page, "pages": pages,
        "total": total, "doctors": doctor_list(df),
        "treatments": sorted(df["Treatment"].unique()),
        "totals": kpis(filtered) if total else None,
    }


def form_options(df):
    return {
        "doctors": doctor_list(df), "prices": standard_prices(df),
        "conditions": conditions(df), "genders": GENDERS,
        "blood_groups": BLOOD_GROUPS, "time_slots": TIME_SLOTS,
    }


# ---- Pages ---------------------------------------------------------------
@app.route("/")
def index():
    stats = kpis(load())
    return render_template("index.html", project=PROJECT, modules=MODULES,
                           tech=TECH, about=ABOUT, stats=stats)


@app.route("/dashboard")
def dashboard():
    df = load()
    docs = doctor_summary(df)
    return render_template(
        "dashboard.html", k=kpis(df), docs=docs.to_dict("records"),
        max_patients=int(docs["Patients"].max()),
        recent=newest_patients_first(df).head(6).to_dict("records"))


@app.route("/patients")
def patients():
    return render_template("patients.html", **listing(newest_patients_first))


@app.route("/appointments")
def appointments():
    return render_template("appointments.html", **listing(latest_appointments_first))


@app.route("/billing")
def billing():
    return render_template("billing.html", **listing(latest_appointments_first))


@app.route("/doctors")
def doctors():
    df = load()
    return render_template("doctors.html", docs=doctor_summary(df).to_dict("records"))


@app.route("/analytics")
def analytics():
    df = load()
    return render_template("analytics.html", k=kpis(df))


@app.route("/patients/add", methods=["GET", "POST"])
def add_patient():
    df = load()
    opts = form_options(df)
    if request.method == "POST":
        record, errors, values = add_patient_record(request.form)
        if record:
            flash(f"Patient {record['Patient_Name']} added ({record['Patient_ID']}) "
                  f"with {record['Doctor_Name']}.", "success")
            return redirect(url_for("patient_detail", pid=record["Patient_ID"]))
        return render_template("add_patient.html", errors=errors, v=values, **opts)
    return render_template("add_patient.html", errors={}, v={"history": "None"}, **opts)


@app.route("/patients/<pid>")
def patient_detail(pid):
    p = get_patient(pid)
    if p is None:
        abort(404)
    return render_template("patient_detail.html", p=p)


@app.route("/patients/<pid>/update", methods=["POST"])
def update_patient(pid):
    ok = update_statuses(pid, request.form.get("status", ""), request.form.get("payment", ""))
    flash("Status updated." if ok else "Could not update this record.", "success" if ok else "error")
    return redirect(url_for("patient_detail", pid=pid))


@app.route("/patients/<pid>/delete", methods=["POST"])
def delete_patient(pid):
    ok = delete_patient_record(pid)
    flash(f"Patient {pid} deleted." if ok else "Patient not found.", "success" if ok else "error")
    return redirect(url_for("patients"))


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


@app.route("/charts/<name>.png")
def chart(name):
    """Serve a chart image (built on demand, rebuilt after the data changes)."""
    if name not in CHART_NAMES:
        abort(404)
    ensure_charts(load(), data_version())
    return Response(CHARTS[name], mimetype="image/png",
                    headers={"Cache-Control": "public, max-age=300"})


@app.route("/style.css")
def style_css():
    return Response(CSS, mimetype="text/css", headers={"Cache-Control": "public, max-age=300"})


# ==========================================================================
# 4. CSS
# ==========================================================================

CSS = r""":root {
    --primary: #0d9488;
    --primary-dark: #0f766e;
    --ink: #0f172a;
    --muted: #64748b;
    --bg: #ffffff;
    --bg-alt: #f1f5f9;
    --card: #ffffff;
    --border: #e2e8f0;
    --danger: #b91c1c;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }

body {
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    color: var(--ink);
    background: var(--bg);
    line-height: 1.6;
}

a { color: var(--primary-dark); }
.container { width: min(1100px, 92%); margin: 0 auto; }
.narrow-page { width: min(860px, 92%); }
.center { text-align: center; }
.muted { color: var(--muted); }

/* ---------- Navbar ---------- */
.nav {
    position: sticky; top: 0; z-index: 10;
    background: rgba(255, 255, 255, .94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
}
.nav-inner { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 12px 0; flex-wrap: wrap; }
.logo { font-weight: 700; font-size: 1.2rem; color: var(--primary-dark); text-decoration: none; }
.nav-links { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
.nav-links a:not(.btn) {
    padding: 6px 12px; border-radius: 8px; color: var(--ink);
    text-decoration: none; font-weight: 500; font-size: .95rem;
}
.nav-links a:not(.btn):hover { background: var(--bg-alt); }
.nav-links a.active { background: #ccfbf1; color: var(--primary-dark); }
.nav-links .btn { margin-left: 8px; }

/* ---------- Buttons ---------- */
.btn {
    display: inline-block; padding: 12px 24px; border-radius: 10px; border: 2px solid transparent;
    font: inherit; font-weight: 600; text-decoration: none; cursor: pointer; transition: .2s;
}
.btn-sm { padding: 7px 16px; font-size: .9rem; border-radius: 8px; }
.btn-primary { background: var(--primary); color: #fff; }
.btn-primary:hover { background: var(--primary-dark); }
.btn-outline { border-color: var(--primary); color: var(--primary-dark); background: transparent; }
.btn-outline:hover { background: var(--primary); color: #fff; }
.btn-danger { background: #fff; border-color: var(--danger); color: var(--danger); }
.btn-danger:hover { background: var(--danger); color: #fff; }

/* ---------- Landing ---------- */
.hero {
    padding: 100px 0 80px; text-align: center;
    background: linear-gradient(135deg, #ecfeff 0%, #ccfbf1 100%);
}
.badge {
    display: inline-block; padding: 6px 14px; border-radius: 999px;
    background: #fff; color: var(--primary-dark); font-size: .85rem; font-weight: 600;
    border: 1px solid #99f6e4; margin-bottom: 20px;
}
.hero h1 { font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.15; margin-bottom: 16px; }
.tagline { max-width: 640px; margin: 0 auto 32px; color: var(--muted); font-size: 1.15rem; }
.hero-buttons { display: flex; gap: 14px; justify-content: center; flex-wrap: wrap; }
.hero-stats { display: flex; gap: 14px; justify-content: center; flex-wrap: wrap; margin-top: 48px; }
.hero-stats div {
    background: #fff; border: 1px solid #99f6e4; border-radius: 14px;
    padding: 14px 26px; min-width: 130px;
}
.hero-stats strong { display: block; font-size: 1.6rem; color: var(--primary-dark); }
.hero-stats span { color: var(--muted); font-size: .9rem; }

.section { padding: 80px 0; }
.section.tight { padding: 36px 0 56px; }
.section.alt { background: var(--bg-alt); }
.section-title { font-size: 2rem; text-align: center; margin-bottom: 8px; }
.section-title.left { text-align: left; }
.section-sub { text-align: center; color: var(--muted); margin-bottom: 40px; }

.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 22px; }
.card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 28px 24px; transition: .25s;
}
.card-link { text-decoration: none; color: inherit; display: block; }
.card:hover { transform: translateY(-6px); box-shadow: 0 12px 28px rgba(15, 23, 42, .08); }
.card .icon { font-size: 2.2rem; margin-bottom: 12px; }
.card h3 { margin-bottom: 8px; }
.card p { color: var(--muted); font-size: .96rem; }

.chips { display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; }
.chips.left { justify-content: flex-start; }
.chip {
    padding: 8px 18px; border-radius: 999px; background: #fff;
    border: 1px solid var(--border); font-weight: 600; color: var(--primary-dark);
}

.about { display: flex; gap: 44px; align-items: center; }
.avatar {
    flex: 0 0 150px; height: 150px; border-radius: 50%;
    display: grid; place-items: center; font-size: 4rem; font-weight: 700;
    color: #fff; background: linear-gradient(135deg, var(--primary), #0891b2);
}
.about-text h3 { font-size: 1.5rem; }
.about-text .role { color: var(--primary-dark); font-weight: 600; margin-bottom: 12px; }
.about-text .meta { color: var(--muted); margin-top: 6px; }
.about-text h4 { margin: 18px 0 10px; }
.contact-links { display: flex; gap: 14px; justify-content: center; flex-wrap: wrap; }

/* ---------- App pages ---------- */
.page-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }
.page-head h1 { font-size: 1.8rem; line-height: 1.2; }
.page-head p { margin-top: 4px; max-width: 680px; }
.crumbs { margin-bottom: 8px; }

.flashes { margin-top: 16px; }
.flash { padding: 12px 16px; border-radius: 10px; margin-bottom: 10px; border: 1px solid; }
.flash-success { background: #f0fdf4; border-color: #86efac; color: #166534; }
.flash-error { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 24px; }
.kpis.small { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin: 4px 0 20px; }
.kpi { background: var(--bg-alt); border-radius: 12px; padding: 14px 18px; }
.kpi span { display: block; color: var(--muted); font-size: .85rem; }
.kpi strong { font-size: 1.6rem; line-height: 1.3; }

.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 20px; margin-bottom: 20px; }
.two-col > * { min-width: 0; }
.panel { background: #fff; border: 1px solid var(--border); border-radius: 14px; padding: 22px; min-width: 0; }
.panel .table td, .panel .table th { white-space: normal; }
.panel h2 { font-size: 1.05rem; margin-bottom: 14px; }
.panel .details + h2, .panel h2.danger-h { margin-top: 22px; }
.panel.chart img { width: 100%; height: auto; display: block; }
.panel.narrow { max-width: 640px; margin-top: 24px; }
.more { display: inline-block; margin-top: 12px; font-weight: 600; text-decoration: none; }

.bars { list-style: none; }
.bars li { display: grid; grid-template-columns: 150px 1fr 40px; gap: 12px; align-items: center; margin-bottom: 12px; }
.bars a { text-decoration: none; color: var(--ink); font-size: .95rem; }
.bars a:hover { color: var(--primary-dark); text-decoration: underline; }
.bars strong { text-align: right; }
.bar-track { background: var(--bg-alt); border-radius: 6px; height: 12px; overflow: hidden; }
.bar-fill { background: #2a78d6; height: 100%; border-radius: 0 6px 6px 0; }

/* Filters */
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 18px; }
.filters input[type=search] { flex: 1 1 260px; }
.filters input, .filters select, .form input, .form select {
    padding: 9px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
    font: inherit; background: #fff; color: var(--ink); width: 100%;
}
.filters select, .filters input[type=date] { width: auto; }
.filters input:focus, .filters select:focus, .form input:focus, .form select:focus {
    outline: 2px solid var(--primary); outline-offset: 1px; border-color: var(--primary);
}
.date-f { display: flex; align-items: center; gap: 6px; font-size: .9rem; color: var(--muted); }

/* Tables */
.table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; }
.table { width: 100%; border-collapse: collapse; font-size: .92rem; }
.table th {
    background: var(--bg-alt); text-align: left; padding: 10px 14px; font-weight: 600;
    color: #334155; white-space: nowrap;
}
.table td { padding: 10px 14px; border-top: 1px solid var(--border); white-space: nowrap; }
.table tbody tr:hover { background: #f8fafc; }
.table .num { text-align: right; }
.table .empty { text-align: center; color: var(--muted); padding: 32px; }
.table.compact th, .table.compact td { padding: 8px 10px; }
.panel .table { border: 0; }

.pill {
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: .8rem; font-weight: 600; border: 1px solid;
}
.s-completed, .s-paid { background: #f0fdf4; color: #166534; border-color: #bbf7d0; }
.s-scheduled { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
.s-pending { background: #fffbeb; color: #92400e; border-color: #fde68a; }
.s-cancelled, .s-failed { background: #fef2f2; color: #991b1b; border-color: #fecaca; }

.pager { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-top: 16px; color: var(--muted); font-size: .92rem; flex-wrap: wrap; }
.pager .btn { margin-left: 6px; }

/* Forms */
.form fieldset { border: 1px solid var(--border); border-radius: 14px; padding: 20px 22px 22px; margin-bottom: 20px; }
.form legend { padding: 0 8px; font-weight: 700; color: var(--primary-dark); }
.form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px 20px; }
.form label { display: block; font-weight: 600; font-size: .9rem; }
.form label input, .form label select { margin-top: 6px; font-weight: 400; }
.form .btn { margin-top: 6px; }
.panel .form label { margin-bottom: 14px; }
.field-error { display: block; color: var(--danger); font-size: .82rem; font-weight: 500; margin-top: 4px; }
.form-actions { display: flex; gap: 12px; }

.details { display: grid; grid-template-columns: 130px 1fr; gap: 8px 12px; }
.details dt { color: var(--muted); }
.details dd { font-weight: 500; }

.footer { text-align: center; padding: 26px 16px; background: var(--ink); color: #cbd5e1; font-size: .88rem; }

@media (max-width: 720px) {
    .about { flex-direction: column; text-align: center; }
    .section-title.left { text-align: center; }
    .chips.left { justify-content: center; }
    .two-col { grid-template-columns: 1fr; }
    .kpis { grid-template-columns: repeat(2, 1fr); gap: 10px; }
    .kpi strong { font-size: 1.3rem; }
    .panel { padding: 16px; }
    .bars li { grid-template-columns: 120px 1fr 32px; }
    .nav-links .btn { margin-left: 0; }
}
"""


# ==========================================================================
# 5. HTML TEMPLATES  (Jinja2)
# ==========================================================================

TEMPLATES = {
"404.html": r"""{% extends "base.html" %}
{% block title %}Not found{% endblock %}
{% block content %}
<section class="section">
    <div class="container center">
        <h1>Page not found</h1>
        <p class="muted">That page or patient does not exist.</p>
        <p><a class="btn btn-primary" href="{{ url_for('dashboard') }}">Go to dashboard</a></p>
    </div>
</section>
{% endblock %}
""",
"_macros.html": r"""{% macro badge(value) -%}
<span class="pill s-{{ value|lower }}">{{ value }}</span>
{%- endmacro %}

{% macro pager(endpoint, f, page, pages, total) -%}
<div class="pager">
    <span>{{ total }} record{{ '' if total == 1 else 's' }} · page {{ page }} of {{ pages }}</span>
    <span>
        {% if page > 1 %}<a class="btn btn-sm btn-outline" href="{{ url_for(endpoint, page=page-1, **f) }}">← Prev</a>{% endif %}
        {% if page < pages %}<a class="btn btn-sm btn-outline" href="{{ url_for(endpoint, page=page+1, **f) }}">Next →</a>{% endif %}
    </span>
</div>
{%- endmacro %}

{% macro filter_bar(endpoint, f, doctors, treatments, statuses, payments, show_status=false, show_payment=false, show_treatment=false, show_dates=false, placeholder="Search name, patient ID, contact or condition...") -%}
<form class="filters" method="get" action="{{ url_for(endpoint) }}">
    <input type="search" name="q" value="{{ f.get('q', '') }}" placeholder="{{ placeholder }}" aria-label="Search">
    <select name="doctor" aria-label="Doctor">
        <option value="">All doctors</option>
        {% for d in doctors %}<option value="{{ d }}" {{ 'selected' if f.get('doctor') == d }}>{{ d }}</option>{% endfor %}
    </select>
    {% if show_status %}
    <select name="status" aria-label="Appointment status">
        <option value="">All statuses</option>
        {% for s in statuses %}<option value="{{ s }}" {{ 'selected' if f.get('status') == s }}>{{ s }}</option>{% endfor %}
    </select>
    {% endif %}
    {% if show_payment %}
    <select name="payment" aria-label="Payment status">
        <option value="">All payments</option>
        {% for s in payments %}<option value="{{ s }}" {{ 'selected' if f.get('payment') == s }}>{{ s }}</option>{% endfor %}
    </select>
    {% endif %}
    {% if show_treatment %}
    <select name="treatment" aria-label="Treatment">
        <option value="">All treatments</option>
        {% for t in treatments %}<option value="{{ t }}" {{ 'selected' if f.get('treatment') == t }}>{{ t }}</option>{% endfor %}
    </select>
    {% endif %}
    {% if show_dates %}
    <label class="date-f">From <input type="date" name="date_from" value="{{ f.get('date_from', '') }}"></label>
    <label class="date-f">To <input type="date" name="date_to" value="{{ f.get('date_to', '') }}"></label>
    {% endif %}
    <button class="btn btn-primary btn-sm" type="submit">Search</button>
    {% if f %}<a class="btn btn-outline btn-sm" href="{{ url_for(endpoint) }}">Clear</a>{% endif %}
</form>
{%- endmacro %}
""",
"add_patient.html": r"""{% extends "base.html" %}
{% block title %}Add Patient{% endblock %}
{% macro err(name) %}{% if errors.get(name) %}<span class="field-error">{{ errors[name] }}</span>{% endif %}{% endmacro %}
{% block content %}
<section class="section tight">
    <div class="container narrow-page">
        <div class="page-head">
            <div>
                <h1>Add Patient &amp; Book Appointment</h1>
                <p class="muted">IDs for the patient, appointment and bill are created automatically. Use fictional data only.</p>
            </div>
        </div>

        {% if errors %}<div class="flash flash-error">Please fix the highlighted fields.</div>{% endif %}

        <form method="post" class="form" novalidate>
            <fieldset>
                <legend>Patient details</legend>
                <div class="form-grid">
                    <label>Full name
                        <input type="text" name="name" value="{{ v.get('name', '') }}" maxlength="60" required>
                        {{ err('name') }}
                    </label>
                    <label>Age
                        <input type="number" name="age" value="{{ v.get('age', '') }}" min="0" max="120" required>
                        {{ err('age') }}
                    </label>
                    <label>Gender
                        <select name="gender" required>
                            <option value="">Select</option>
                            {% for g in genders %}<option {{ 'selected' if v.get('gender') == g }}>{{ g }}</option>{% endfor %}
                        </select>
                        {{ err('gender') }}
                    </label>
                    <label>Contact number
                        <input type="tel" name="contact" value="{{ v.get('contact', '') }}" placeholder="555-1234" required>
                        {{ err('contact') }}
                    </label>
                    <label>Blood group
                        <select name="blood_group" required>
                            <option value="">Select</option>
                            {% for b in blood_groups %}<option {{ 'selected' if v.get('blood_group') == b }}>{{ b }}</option>{% endfor %}
                        </select>
                        {{ err('blood_group') }}
                    </label>
                    <label>Medical history
                        <input type="text" name="history" value="{{ v.get('history', 'None') }}" list="conditions" maxlength="60">
                        <datalist id="conditions">
                            {% for c in conditions %}<option value="{{ c }}">{% endfor %}
                        </datalist>
                        {{ err('history') }}
                    </label>
                </div>
            </fieldset>

            <fieldset>
                <legend>Appointment &amp; billing</legend>
                <div class="form-grid">
                    <label>Doctor
                        <select name="doctor" required>
                            <option value="">Select</option>
                            {% for d in doctors %}<option {{ 'selected' if v.get('doctor') == d }}>{{ d }}</option>{% endfor %}
                        </select>
                        {{ err('doctor') }}
                    </label>
                    <label>Treatment
                        <select name="treatment" required>
                            <option value="">Select</option>
                            {% for t, price in prices.items() %}
                            <option value="{{ t }}" {{ 'selected' if v.get('treatment') == t }}>{{ t }} (standard ${{ '{:,.0f}'.format(price) }})</option>
                            {% endfor %}
                        </select>
                        {{ err('treatment') }}
                    </label>
                    <label>Appointment date
                        <input type="date" name="date" value="{{ v.get('date', '') }}" required>
                        {{ err('date') }}
                    </label>
                    <label>Time slot
                        <select name="time" required>
                            <option value="">Select</option>
                            {% for t in time_slots %}<option {{ 'selected' if v.get('time') == t }}>{{ t }}</option>{% endfor %}
                        </select>
                        {{ err('time') }}
                    </label>
                    <label>Appointment status
                        <select name="status">
                            {% for s in STATUSES %}<option {{ 'selected' if v.get('status', 'Scheduled') == s }}>{{ s }}</option>{% endfor %}
                        </select>
                        {{ err('status') }}
                    </label>
                    <label>Amount (USD)
                        <input type="number" name="amount" value="{{ v.get('amount', '') }}" min="1" step="0.01" placeholder="Leave blank for standard price">
                        {{ err('amount') }}
                    </label>
                    <label>Payment status
                        <select name="payment">
                            {% for s in PAYMENT_STATUSES %}<option {{ 'selected' if v.get('payment', 'Pending') == s }}>{{ s }}</option>{% endfor %}
                        </select>
                        {{ err('payment') }}
                    </label>
                </div>
            </fieldset>

            <div class="form-actions">
                <button class="btn btn-primary" type="submit">Save patient</button>
                <a class="btn btn-outline" href="{{ url_for('patients') }}">Cancel</a>
            </div>
        </form>
    </div>
</section>
{% endblock %}
""",
"analytics.html": r"""{% extends "base.html" %}
{% block title %}Analytics{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container">
        <div class="page-head">
            <div>
                <h1>Health Data Analytics</h1>
                <p class="muted">Descriptive summaries of the sample dataset ({{ '{:,}'.format(k.appointments) }} records). Average age {{ k.avg_age }}, median {{ k.median_age|round|int }}. These charts do not predict disease or recommend treatment.</p>
            </div>
        </div>

        <div class="two-col">
            <figure class="panel chart">
                <h2>Patients per doctor</h2>
                <img src="{{ chart_url('patients_by_doctor') }}" alt="Bar chart of patients per doctor">
            </figure>
            <figure class="panel chart">
                <h2>Appointments per month</h2>
                <img src="{{ chart_url('monthly_visits') }}" alt="Line chart of appointments per month">
            </figure>
            <figure class="panel chart">
                <h2>Appointment status</h2>
                <img src="{{ chart_url('appointment_status') }}" alt="Bar chart of appointment status counts">
            </figure>
            <figure class="panel chart">
                <h2>Age distribution</h2>
                <img src="{{ chart_url('age_distribution') }}" alt="Histogram of patient ages in 5-year groups">
            </figure>
            <figure class="panel chart">
                <h2>Revenue collected by treatment</h2>
                <img src="{{ chart_url('revenue_by_treatment') }}" alt="Bar chart of revenue collected for each treatment">
            </figure>
            <figure class="panel chart">
                <h2>Doctor × treatment (patient counts)</h2>
                <img src="{{ chart_url('doctor_treatment_heatmap') }}" alt="Heatmap of patient counts by doctor and treatment">
            </figure>
        </div>
    </div>
</section>
{% endblock %}
""",
"appointments.html": r"""{% extends "base.html" %}
{% from "_macros.html" import badge, pager, filter_bar %}
{% block title %}Appointments{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container">
        <div class="page-head">
            <div>
                <h1>Appointments</h1>
                <p class="muted">Filter by doctor, status, treatment or date range.</p>
            </div>
            <a href="{{ url_for('add_patient') }}" class="btn btn-primary">+ Book Appointment</a>
        </div>

        {{ filter_bar('appointments', f, doctors, treatments, STATUSES, PAYMENT_STATUSES, show_status=true, show_treatment=true, show_dates=true, placeholder="Search patient name, patient ID or appointment ID...") }}

        <div class="table-wrap">
            <table class="table">
                <thead>
                    <tr><th>Appt ID</th><th>Patient</th><th>Doctor</th><th>Date</th><th>Time</th><th>Treatment</th><th>Status</th></tr>
                </thead>
                <tbody>
                    {% for r in rows %}
                    <tr>
                        <td>{{ r.Appointment_ID }}</td>
                        <td><a href="{{ url_for('patient_detail', pid=r.Patient_ID) }}">{{ r.Patient_Name }}</a></td>
                        <td>{{ r.Doctor_Name }}</td>
                        <td>{{ r.Appointment_Date }}</td>
                        <td>{{ r.Appointment_Time }}</td>
                        <td>{{ r.Treatment }}</td>
                        <td>{{ badge(r.Appointment_Status) }}</td>
                    </tr>
                    {% else %}
                    <tr><td colspan="7" class="empty">No appointments match these filters.</td></tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {{ pager('appointments', f, page, pages, total) }}
    </div>
</section>
{% endblock %}
""",
"base.html": r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}{{ 'Smart Clinic' }}{% endblock %} · Smart Clinic</title>
    <link rel="stylesheet" href="{{ url_for('style_css') }}">
</head>
<body>
    {% set ep = request.endpoint %}
    <header class="nav">
        <div class="container nav-inner">
            <a href="{{ url_for('index') }}" class="logo">🏥 SmartClinic</a>
            <nav class="nav-links">
                <a href="{{ url_for('dashboard') }}" class="{{ 'active' if ep == 'dashboard' }}">Dashboard</a>
                <a href="{{ url_for('patients') }}" class="{{ 'active' if ep in ('patients', 'patient_detail') }}">Patients</a>
                <a href="{{ url_for('appointments') }}" class="{{ 'active' if ep == 'appointments' }}">Appointments</a>
                <a href="{{ url_for('billing') }}" class="{{ 'active' if ep == 'billing' }}">Billing</a>
                <a href="{{ url_for('doctors') }}" class="{{ 'active' if ep == 'doctors' }}">Doctors</a>
                <a href="{{ url_for('analytics') }}" class="{{ 'active' if ep == 'analytics' }}">Analytics</a>
                <a href="{{ url_for('add_patient') }}" class="btn btn-primary btn-sm">+ Add Patient</a>
            </nav>
        </div>
    </header>

    {% with messages = get_flashed_messages(with_categories=true) %}
    {% if messages %}
    <div class="container flashes">
        {% for cat, msg in messages %}<div class="flash flash-{{ cat }}">{{ msg }}</div>{% endfor %}
    </div>
    {% endif %}
    {% endwith %}

    {% block content %}{% endblock %}

    <footer class="footer">
        <p>© 2026 Murtaza Bhat · Smart Clinic Management &amp; Analytics System · Sample data only, not for real clinical use</p>
    </footer>
</body>
</html>
""",
"billing.html": r"""{% extends "base.html" %}
{% from "_macros.html" import badge, pager, filter_bar %}
{% block title %}Billing{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container">
        <div class="page-head">
            <div>
                <h1>Billing</h1>
                <p class="muted">Bills and payment status. Totals below follow your filters.</p>
            </div>
        </div>

        {{ filter_bar('billing', f, doctors, treatments, STATUSES, PAYMENT_STATUSES, show_payment=true, show_treatment=true, show_dates=true, placeholder="Search patient, bill ID...") }}

        {% if totals %}
        <div class="kpis small">
            <div class="kpi"><span>Billed</span><strong>${{ '{:,.0f}'.format(totals.billed) }}</strong></div>
            <div class="kpi"><span>Collected</span><strong>${{ '{:,.0f}'.format(totals.collected) }}</strong></div>
            <div class="kpi"><span>Pending</span><strong>${{ '{:,.0f}'.format(totals.pending_amt) }}</strong></div>
            <div class="kpi"><span>Failed</span><strong>${{ '{:,.0f}'.format(totals.failed_amt) }}</strong></div>
        </div>
        {% endif %}

        <div class="table-wrap">
            <table class="table">
                <thead>
                    <tr><th>Bill ID</th><th>Patient</th><th>Doctor</th><th>Date</th><th>Treatment</th><th class="num">Amount</th><th>Payment</th></tr>
                </thead>
                <tbody>
                    {% for r in rows %}
                    <tr>
                        <td>{{ r.Bill_ID }}</td>
                        <td><a href="{{ url_for('patient_detail', pid=r.Patient_ID) }}">{{ r.Patient_Name }}</a></td>
                        <td>{{ r.Doctor_Name }}</td>
                        <td>{{ r.Appointment_Date }}</td>
                        <td>{{ r.Treatment }}</td>
                        <td class="num">${{ '{:,.2f}'.format(r.Amount_USD) }}</td>
                        <td>{{ badge(r.Payment_Status) }}</td>
                    </tr>
                    {% else %}
                    <tr><td colspan="7" class="empty">No bills match these filters.</td></tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {{ pager('billing', f, page, pages, total) }}
    </div>
</section>
{% endblock %}
""",
"dashboard.html": r"""{% extends "base.html" %}
{% block title %}Dashboard{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container">
        <div class="page-head">
            <div>
                <h1>Dashboard</h1>
                <p class="muted">A quick summary of the clinic dataset.</p>
            </div>
            <a href="{{ url_for('add_patient') }}" class="btn btn-primary">+ Add Patient</a>
        </div>

        <div class="kpis">
            <div class="kpi"><span>Patients</span><strong>{{ '{:,}'.format(k.patients) }}</strong></div>
            <div class="kpi"><span>Completed visits</span><strong>{{ '{:,}'.format(k.completed) }}</strong></div>
            <div class="kpi"><span>Upcoming (scheduled + pending)</span><strong>{{ '{:,}'.format(k.upcoming) }}</strong></div>
            <div class="kpi"><span>Cancelled</span><strong>{{ k.cancelled }}</strong></div>
            <div class="kpi"><span>Revenue collected</span><strong>${{ '{:,.0f}'.format(k.collected) }}</strong></div>
            <div class="kpi"><span>Payment pending</span><strong>${{ '{:,.0f}'.format(k.pending_amt) }}</strong></div>
            <div class="kpi"><span>Payment failed</span><strong>${{ '{:,.0f}'.format(k.failed_amt) }}</strong></div>
            <div class="kpi"><span>Average age</span><strong>{{ k.avg_age }}</strong></div>
        </div>

        <div class="two-col">
            <div class="panel">
                <h2>Patients per doctor</h2>
                <ul class="bars">
                    {% for d in docs %}
                    <li>
                        <a href="{{ url_for('patients', doctor=d.Doctor) }}">{{ d.Doctor }}</a>
                        <div class="bar-track"><div class="bar-fill" style="width: {{ (d.Patients / max_patients * 100)|round(1) }}%"></div></div>
                        <strong>{{ d.Patients|int }}</strong>
                    </li>
                    {% endfor %}
                </ul>
                <a class="more" href="{{ url_for('doctors') }}">Full doctor report →</a>
            </div>
            <div class="panel">
                <h2>Recently added patients</h2>
                <table class="table compact">
                    <thead><tr><th>ID</th><th>Name</th><th>Doctor</th></tr></thead>
                    <tbody>
                        {% for r in recent %}
                        <tr>
                            <td>{{ r.Patient_ID }}</td>
                            <td><a href="{{ url_for('patient_detail', pid=r.Patient_ID) }}">{{ r.Patient_Name }}</a></td>
                            <td>{{ r.Doctor_Name }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
                <a class="more" href="{{ url_for('patients') }}">All patients →</a>
            </div>
        </div>

        <div class="two-col">
            <figure class="panel chart">
                <h2>Appointments per month</h2>
                <img src="{{ chart_url('monthly_visits') }}" alt="Line chart of appointments per month">
            </figure>
            <figure class="panel chart">
                <h2>Appointment status</h2>
                <img src="{{ chart_url('appointment_status') }}" alt="Bar chart of appointment status counts">
            </figure>
        </div>
        <a class="more" href="{{ url_for('analytics') }}">More charts →</a>
    </div>
</section>
{% endblock %}
""",
"doctors.html": r"""{% extends "base.html" %}
{% block title %}Doctors{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container">
        <div class="page-head">
            <div>
                <h1>Doctors &amp; Patient Load</h1>
                <p class="muted">How many patients each doctor has, with appointment status and revenue.</p>
            </div>
        </div>

        <div class="table-wrap">
            <table class="table">
                <thead>
                    <tr>
                        <th>Doctor</th><th class="num">Patients</th><th class="num">Scheduled</th>
                        <th class="num">Pending</th><th class="num">Completed</th><th class="num">Cancelled</th>
                        <th class="num">Billed</th><th class="num">Collected</th><th></th>
                    </tr>
                </thead>
                <tbody>
                    {% for d in docs %}
                    <tr>
                        <td><strong>{{ d.Doctor }}</strong></td>
                        <td class="num"><strong>{{ d.Patients|int }}</strong></td>
                        <td class="num">{{ d.Scheduled|int }}</td>
                        <td class="num">{{ d.Pending|int }}</td>
                        <td class="num">{{ d.Completed|int }}</td>
                        <td class="num">{{ d.Cancelled|int }}</td>
                        <td class="num">${{ '{:,.0f}'.format(d.Billed) }}</td>
                        <td class="num">${{ '{:,.0f}'.format(d.Collected) }}</td>
                        <td><a class="btn btn-outline btn-sm" href="{{ url_for('patients', doctor=d.Doctor) }}">View patients</a></td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>

        <figure class="panel chart narrow">
            <h2>Patients per doctor</h2>
            <img src="{{ chart_url('patients_by_doctor') }}" alt="Bar chart of the number of patients for each doctor">
        </figure>
    </div>
</section>
{% endblock %}
""",
"index.html": r"""{% extends "base.html" %}
{% block title %}Home{% endblock %}
{% block content %}

<section id="home" class="hero">
    <div class="container">
        <span class="badge">Python + Flask Project</span>
        <h1>{{ project.title }}</h1>
        <p class="tagline">{{ project.tagline }}</p>
        <div class="hero-buttons">
            <a href="{{ url_for('dashboard') }}" class="btn btn-primary">Open Dashboard</a>
            <a href="{{ url_for('add_patient') }}" class="btn btn-outline">Add a Patient</a>
        </div>
        <div class="hero-stats">
            <div><strong>{{ '{:,}'.format(stats.patients) }}</strong><span>Patients</span></div>
            <div><strong>{{ stats.doctors }}</strong><span>Doctors</span></div>
            <div><strong>{{ '{:,}'.format(stats.appointments) }}</strong><span>Appointments</span></div>
            <div><strong>${{ '{:,.0f}'.format(stats.collected) }}</strong><span>Collected</span></div>
        </div>
    </div>
</section>

<section id="features" class="section">
    <div class="container">
        <h2 class="section-title">Project Scope</h2>
        <p class="section-sub">The four modules this system is built on.</p>
        <div class="grid">
            {% for m in modules %}
            <a class="card card-link" href="{{ url_for(m.link) }}">
                <div class="icon">{{ m.icon }}</div>
                <h3>{{ m.name }}</h3>
                <p>{{ m.desc }}</p>
            </a>
            {% endfor %}
        </div>
    </div>
</section>

<section id="tech" class="section alt">
    <div class="container">
        <h2 class="section-title">Tech Stack</h2>
        <p class="section-sub">Only Python, HTML and CSS, as planned in the project synopsis.</p>
        <div class="chips">
            {% for t in tech %}<span class="chip">{{ t }}</span>{% endfor %}
        </div>
    </div>
</section>

<section id="about" class="section">
    <div class="container about">
        <div class="avatar">{{ about.name[0] }}</div>
        <div class="about-text">
            <h2 class="section-title left">About the Developer</h2>
            <h3>{{ about.name }}</h3>
            <p class="role">{{ about.role }}</p>
            <p>{{ about.bio }}</p>
            <p class="meta">🎓 B.Com, {{ about.college }} · Expected {{ about.grad }}</p>
            <p class="meta">🗣️ Languages: {{ about.languages | join(', ') }}</p>
            <h4>Skills</h4>
            <div class="chips left">
                {% for s in about.skills %}<span class="chip">{{ s }}</span>{% endfor %}
            </div>
        </div>
    </div>
</section>

<section id="contact" class="section alt">
    <div class="container center">
        <h2 class="section-title">Contact</h2>
        <p class="section-sub">Get in touch about this project or collaboration.</p>
        <div class="contact-links">
            <a class="btn btn-primary" href="mailto:{{ about.email }}">✉️ {{ about.email }}</a>
            <a class="btn btn-outline" href="tel:{{ about.phone }}">📞 {{ about.phone }}</a>
        </div>
    </div>
</section>

{% endblock %}
""",
"patient_detail.html": r"""{% extends "base.html" %}
{% from "_macros.html" import badge %}
{% block title %}{{ p.Patient_Name }}{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container narrow-page">
        <p class="crumbs"><a href="{{ url_for('patients') }}">← All patients</a></p>
        <div class="page-head">
            <div>
                <h1>{{ p.Patient_Name }}</h1>
                <p class="muted">{{ p.Patient_ID }} · {{ p.Age }} years · {{ p.Gender }} · Blood group {{ p.Blood_Group }}</p>
            </div>
            <div>{{ badge(p.Appointment_Status) }} {{ badge(p.Payment_Status) }}</div>
        </div>

        <div class="two-col">
            <div class="panel">
                <h2>Patient</h2>
                <dl class="details">
                    <dt>Contact</dt><dd>{{ p.Contact }}</dd>
                    <dt>Medical history</dt><dd>{{ p.Medical_History }}</dd>
                </dl>
                <h2>Appointment</h2>
                <dl class="details">
                    <dt>Appointment ID</dt><dd>{{ p.Appointment_ID }}</dd>
                    <dt>Doctor</dt><dd><a href="{{ url_for('patients', doctor=p.Doctor_Name) }}">{{ p.Doctor_Name }}</a></dd>
                    <dt>Date &amp; time</dt><dd>{{ p.Appointment_Date }} at {{ p.Appointment_Time }}</dd>
                    <dt>Treatment</dt><dd>{{ p.Treatment }}</dd>
                </dl>
                <h2>Bill</h2>
                <dl class="details">
                    <dt>Bill ID</dt><dd>{{ p.Bill_ID }}</dd>
                    <dt>Amount</dt><dd>${{ '{:,.2f}'.format(p.Amount_USD) }}</dd>
                </dl>
            </div>

            <div class="panel">
                <h2>Update status</h2>
                <form method="post" action="{{ url_for('update_patient', pid=p.Patient_ID) }}" class="form">
                    <label>Appointment status
                        <select name="status">
                            {% for s in STATUSES %}<option {{ 'selected' if p.Appointment_Status == s }}>{{ s }}</option>{% endfor %}
                        </select>
                    </label>
                    <label>Payment status
                        <select name="payment">
                            {% for s in PAYMENT_STATUSES %}<option {{ 'selected' if p.Payment_Status == s }}>{{ s }}</option>{% endfor %}
                        </select>
                    </label>
                    <button class="btn btn-primary" type="submit">Save changes</button>
                </form>

                <h2 class="danger-h">Delete record</h2>
                <form method="post" action="{{ url_for('delete_patient', pid=p.Patient_ID) }}">
                    <button class="btn btn-danger" type="submit">Delete this patient</button>
                </form>
            </div>
        </div>
    </div>
</section>
{% endblock %}
""",
"patients.html": r"""{% extends "base.html" %}
{% from "_macros.html" import badge, pager, filter_bar %}
{% block title %}Patients{% endblock %}
{% block content %}
<section class="section tight">
    <div class="container">
        <div class="page-head">
            <div>
                <h1>Patient Records</h1>
                <p class="muted">Search by name, patient ID, contact or condition, and filter by doctor or status.</p>
            </div>
            <a href="{{ url_for('add_patient') }}" class="btn btn-primary">+ Add Patient</a>
        </div>

        {{ filter_bar('patients', f, doctors, treatments, STATUSES, PAYMENT_STATUSES, show_status=true) }}

        <div class="table-wrap">
            <table class="table">
                <thead>
                    <tr><th>ID</th><th>Name</th><th>Age</th><th>Gender</th><th>Contact</th><th>Blood</th><th>Condition</th><th>Doctor</th><th>Status</th></tr>
                </thead>
                <tbody>
                    {% for r in rows %}
                    <tr>
                        <td>{{ r.Patient_ID }}</td>
                        <td><a href="{{ url_for('patient_detail', pid=r.Patient_ID) }}">{{ r.Patient_Name }}</a></td>
                        <td>{{ r.Age }}</td>
                        <td>{{ r.Gender }}</td>
                        <td>{{ r.Contact }}</td>
                        <td>{{ r.Blood_Group }}</td>
                        <td>{{ r.Medical_History }}</td>
                        <td><a href="{{ url_for('patients', doctor=r.Doctor_Name) }}">{{ r.Doctor_Name }}</a></td>
                        <td>{{ badge(r.Appointment_Status) }}</td>
                    </tr>
                    {% else %}
                    <tr><td colspan="9" class="empty">No patients match this search.</td></tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {{ pager('patients', f, page, pages, total) }}
    </div>
</section>
{% endblock %}
""",
}


# ==========================================================================
# 6. SAMPLE DATASET  (1,000 records, compressed; written to data/ on first start)
# ==========================================================================

SEED_B64 = (
    "eNqdvU2zJrmNHrr3r+j9nHaQBAEQ3nWPrj1XYbkVlu71cuK4VaGumOoqRXXJtv69k5nMfAkkwaS9GMVEV7EOD5MEQeD5+OP7"
    "t48fPn/71//3d29/bP/vf3n/9cPbD3/98PafPnz+y4evb//85fO395+/vf346cuXv/zrf/r65e9/e/vDh798/Pn907/+y8ff"
    "vn35+o+3H/72ty8fP3/7tf1Tv/vy8/af27/U/dHv3r/p//Dnj+Zv/Onb+7e///b248dPn+o/9OevH973P3j74dcvf9/+/P/7"
    "U53oP7q/++/++H0MIbz97v1/fPzLd/V/f3tjfvuPH359//ThDRG/zzmUt5++f/svXz5vP+yPf/4e97//9d9/d4zZfvEPn95S"
    "SPR9wO8Dv0X8DxC23/vXv3368O3DX95+/M//+XvZx3x8/+/bf/ntuz+8f37/64d9YimEfx+2OX38yzGT+PbDpw//670u3Xf/"
    "/On967+9UXr7wzmXwjnZucR9Ln96//r+y3e///D53z5+/q3NJn+f8C3m/xAGs9lGbT/+/dP2Qz68f/74+a9vCfVM0tt/25bx"
    "4/uv3/35/R+fvnzd/tF+WYRxm8o/vf35H3/78F367vzdzlml0Qrh9zF+v/3RtkKjOaW3P/79069fPr9//cd3f/7w27c3MFOC"
    "bnF+/Prlf35+w9zPKcn2V378p7d/2eb09duHz799/PL5nBCMlwnrR4PYPtqffv7lw1/+/uk1Jajb+MPXuk5fPv/290/bnqn/"
    "ZjQTy23//PmXL7++//ZG4fXJYuRc1+lPH95/2361T9/98OnTh69//fhaqrzP7A8ff/7l/cP2c355rx+jzSzFtyDD7ZSnM9vO"
    "3vZNj8nh23/98t+39dh+RP3Rb6i2N6TtX//hn9SWwn1GbdT///755w9tQrD9e28R6oTajzing2///P71Lx+/fPry139896ef"
    "v374sG+qbBaKrk31+/ef/21bkDdO/WwwFa6r1c+GvNnI95HfQql7ycyG3n76+u2XL3+rcWZb0Q8//9sWdcAcNX77f3799f3c"
    "SKSmEbdP+MOPeh68z+OHzx+/vW+z+cfrkG27Jww3NK8tStkm8vHTP85zBmpFStx+mx++f/th+4W+fvz28do2xds22xnbvk9M"
    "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"
)


app.jinja_env.loader = DictLoader(TEMPLATES)
ensure_data()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
