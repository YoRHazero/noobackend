import arviz as az

trace = az.from_netcdf(
    "./static/temp/fitting_traces/2596c90f-6cf5-4fd9-b4dc-f82b7a2e7d94/double_gaussian.nc"
)
summary = az.summary(trace, kind="stats", hdi_prob=0.68, stat_focus="median")
print(summary)
