# Table templates

One file per table, with the column names the tool expects and two or three
example rows. Replace the example rows with your own export and keep the
header line. `README.md` at the root of the repository ("Trying it on a
company's data") says what each file is for and which ones are needed.

- Dates are written `YYYY-MM-DD`.
- A purchase order line that has not arrived yet has an empty `receipt_date`.
- Extra columns are ignored. Leave a column out if you do not have it, unless
  the main README marks it as required.
- No customer or employee data is needed or wanted.
