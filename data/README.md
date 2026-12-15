# Data

The raw datasets are **not** redistributed here. Download them from their original sources and unpack them
so that `data/raw/` has exactly this layout (the loaders in `code/data.py` expect these paths):

```
data/raw/
  adult/adult.data, adult/adult.test                                   UCI id 2   https://archive.ics.uci.edu/dataset/2/adult
  statloggermancreditdata/german.data                                  UCI id 144 https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
  bankmarketing/bank/bank-full.csv                                     UCI id 222 https://archive.ics.uci.edu/dataset/222/bank+marketing
  defaultofcreditcardclients/default of credit card clients.xls        UCI id 350 https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
  studentperformance/student/student-por.csv                           UCI id 320 https://archive.ics.uci.edu/dataset/320/student+performance
  diabetes130-ushospitalsforyears1999-2008/diabetic_data.csv           UCI id 296 https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
  censusincomekdd/census-income.data, census-income.test               UCI id 117 https://archive.ics.uci.edu/dataset/117/census+income+kdd
  compas.csv                                                           ProPublica
  acsincome/acsincome_ca_2018.csv.gz                                   Folktables ACSIncome, California, 2018 1-Year (see below)
  acsincome/acsincome_ny_2018.csv.gz, acsincome_tx_2018.csv.gz         Folktables ACSIncome, New York and Texas
  acsincome/acsemployment_ca_2018.csv.gz                               Folktables ACSEmployment, California
```

Notes:
- The Bank Marketing and Student Performance downloads contain nested zip files; unzip them in place.
- Census-Income (KDD) is distributed as `census.tar.gz`; extract it into `censusincomekdd/`.
- COMPAS: `curl -o data/raw/compas.csv https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv`

- ACSIncome: generated with folktables 0.0.12 from the ACS PUMS person file (survey_year 2018, 1-Year, state CA):
  ```python
  from folktables import ACSDataSource, ACSIncome
  data = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person').get_data(states=['CA'], download=True)
  X, y, g = ACSIncome.df_to_pandas(data)
  df = X.copy(); df['label'] = y.values.ravel().astype(int)
  df.to_csv('data/raw/acsincome/acsincome_ca_2018.csv.gz', index=False, compression='gzip')   # 195,665 rows, 11 columns
  ```
  The same with states=['NY'] and ['TX'] (ACSIncome) and ACSEmployment for 'CA' gives the other three files
  (103,021, 135,924 and 378,817 rows; ACSEmployment has 17 columns). SHA-256 of the files used (gzip output can differ
  byte-wise between runs; the row counts are what matters):
    acsincome_ca_2018.csv.gz      6306b19323800360e8a9700a6dee4a42bc005da1e77a6fd3812b6e6d18c39563
    acsincome_ny_2018.csv.gz      0b793ec75c0657cacdb7090dabef196bc348918d45e29c03a8f34a1120adfa69
    acsincome_tx_2018.csv.gz      9b932f407a1cb0023fc2ce234d0bbd49432c0bf9f4eed4573519dbddf66761eb
    acsemployment_ca_2018.csv.gz  1b5fba04f0dc6e6285b69fbb3cc355095ffa9cb9695fb8781e4d645ef2af3e49

Check the licence of each source before redistributing any file.
