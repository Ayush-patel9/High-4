# Deploy High-4 on Vercel

[Production dashboard](https://high4-vercel.vercel.app/)

The staging script builds a self-contained Vercel project with dashboard assets, a public report, and the two saved LightGBM models. It packages training summaries rather than raw datasets. The Vercel function checks uploaded sales against the same 14-day cutoff as the local app.

## Prepare the deployment

Run from the repository root with Python 3.12, Node.js and the `ar` archive utility available:

```sh
python -m pip install -r requirements-report.txt
python scripts/build_submission.py --report-only
python scripts/package_vercel.py --output-dir dist/high4-vercel
```

Use a fresh output directory when packaging an update. The official submission at `reports/3_High-4.pdf` includes the team roster and roll numbers. The staged report contains the same analysis and figures with the roster removed for public hosting. Row-level forecast archives stay in GitHub. The packager verifies the published SHA-256 of [Debian's Linux OpenMP runtime](https://packages.debian.org/en/bookworm/amd64/libgomp1/download), which LightGBM needs on Vercel. The deployed dashboard points to the repository for source materials and downloads.

## Publish the staged project

```sh
npx --yes vercel login
npx --yes vercel deploy dist/high4-vercel --prod
```

After Vercel returns the deployment URL, open the dashboard, then select **Live forecast**. Load the example data and click **Get forecast**. The deployed site serves the redacted PDF at `/reports/3_High-4.pdf`, and `/api/health` reports whether the packaged models loaded successfully.

When you rebuild for an existing Vercel project, link the new staging directory to that project before deploying to retain its URL. [Vercel CLI guide](https://vercel.com/docs/projects/deploy-from-cli)
