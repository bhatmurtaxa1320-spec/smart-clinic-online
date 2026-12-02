# Smart Clinic Management & Analytics System

A clinic management web app built with **Python, Flask, HTML and CSS**, with data analysis in **Pandas and NumPy** and charts in **Matplotlib and Seaborn**.

**The whole project is one file: `app.py`.** Pages, CSS, charts, logic and the 1,000-record sample dataset are all inside it. (`requirements.txt` and `Procfile` are only for hosting.)

> Sample (fictional) data only. Educational project, not for real clinical records.

## Features

- **Patient records:** search by name, patient ID, contact or condition; filter by doctor or status; patient detail page
- **Add patient:** validated form, auto-generated Patient/Appointment/Bill IDs, standard price if amount is left blank, double-booking blocked
- **Appointments:** filter by doctor, status, treatment and date range
- **Billing:** payment status with billed / collected / pending / failed totals
- **Doctors:** number of patients per doctor, status counts and revenue
- **Analytics:** 6 Matplotlib + Seaborn charts
- Update appointment/payment status, or delete a patient

## Put it online

### Option A: Render (connects to GitHub)

1. Upload this folder to a GitHub repository.
2. On https://render.com choose **New > Web Service** and connect the repository.
3. Settings:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
4. Add an environment variable `SECRET_KEY` with any long random text.
5. Click **Create Web Service**. After the build you get a public link.

If the build fails on the Python version, add the environment variable `PYTHON_VERSION` = `3.12.3`.

On Render's free plan the disk is reset when the app restarts or sleeps, so patients added online can disappear and the original 1,000 records come back. That is fine for a demo.

### Option B: PythonAnywhere (files are kept)

1. Create a free account at https://www.pythonanywhere.com.
2. **Files** tab: upload `app.py` into your home folder (for example `/home/YOURNAME/clinic/app.py`).
3. **Consoles > Bash**: run `pip install --user pandas numpy matplotlib seaborn flask`.
4. **Web** tab: **Add a new web app > Manual configuration** (choose the Python version you installed with).
5. Open the WSGI configuration file and replace its contents with:
   ```python
   import sys
   sys.path.insert(0, "/home/YOURNAME/clinic")
   from app import app as application
   ```
6. Click **Reload**. Your site is at `YOURNAME.pythonanywhere.com`. New patients stay saved.

Note: GitHub Pages, Netlify and Vercel cannot run this app (they do not run Flask).

## Run on your own computer (optional)

```bash
pip install -r requirements.txt
python app.py
```

## How data is stored

The first time the app starts it writes the sample data to `data/clinic_dataset_1000.csv` and uses that file from then on. Set the `DATA_DIR` environment variable to store it somewhere else.

## Limitations

- CSV file instead of a database (not for many people editing at once)
- No login: anyone with the link can add, change or delete patients
- Sample data only

## Author

**Murtaza Bhat**, B.Com, Islamia College (2028) · bhatmurtaxa1320@gmail.com
